#!/usr/bin/env python3
"""Cross-check VoiceBench CSV and summaries against raw PCM16 WAV and chunk JSONL.

playback_audit contains one entry per successful row. first_speech_block_ms
locates the onset retrospectively. speech_confirmed_ms is the earliest arrival
at which the detector can see all three windows. Neither measures device output.
"""
import argparse
import csv
import json
import math
import os
import struct
import sys


def percentile(values, p):
    """Nearest-rank percentile: k-th smallest with k = ceil(p * n), 1-based."""
    if not values:
        return None
    values = sorted(values)
    rank = math.ceil(p * len(values))
    index = max(0, min(len(values) - 1, rank - 1))
    return values[index]


def fnum(s):
    if s is None or s == "":
        return None
    try:
        value = float(s)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def underrun_count(row):
    value = fnum(row.get("underruns"))
    if value is not None and value >= 0 and value.is_integer():
        return int(value)
    return None


def missing_playback_field(row):
    """Explain missing results in a row that should have a playback simulation."""
    if fnum(row.get("buffer_ready_ms")) is None:
        return "missing_buffer_ready_ms"
    if underrun_count(row) is None:
        return "missing_underruns"
    return None


def load_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_key(r):
    return (r.get("phase", ""), r.get("load_condition", ""), int(r.get("round") or 0),
            r.get("lang", ""), r.get("group", ""), r.get("streaming", "") == "true")


def summarize(rows):
    buckets = {}
    for r in rows:
        buckets.setdefault(group_key(r), []).append(r)
    groups = []
    for key, bucket in buckets.items():
        ok = [r for r in bucket if r.get("status") == "ok"]
        totals = [fnum(r.get("total_ms")) for r in ok]
        totals = [v for v in totals if v is not None]
        rtfs = [fnum(r.get("rtf")) for r in ok]
        rtfs = [v for v in rtfs if v is not None]
        fsp = [fnum(r.get("first_speech_block_ms")) for r in ok]
        fsp = [v for v in fsp if v is not None]
        confirmed = [fnum(r.get("speech_confirmed_ms")) for r in ok]
        confirmed = [v for v in confirmed if v is not None]
        measured = [value for value in map(underrun_count, ok) if value is not None]
        underruns = sum(measured) if measured else None
        groups.append({
            "phase": key[0], "load_condition": key[1], "round": key[2], "lang": key[3],
            "group": key[4], "streaming": key[5],
            "total": len(bucket), "ok": len(ok), "failed": len(bucket) - len(ok),
            "p50TotalMs": percentile(totals, 0.50),
            "p95TotalMs": percentile(totals, 0.95),
            "maxTotalMs": max(totals) if totals else None,
            "rtfP50": percentile(rtfs, 0.50), "rtfP95": percentile(rtfs, 0.95),
            "rtfMax": max(rtfs) if rtfs else None,
            "firstSpeechBlockP95Ms": percentile(fsp, 0.95),
            "speechConfirmedP95Ms": percentile(confirmed, 0.95),
            "underrunTotal": underruns,
        })
    return groups


def read_wav_header(path):
    with open(path, "rb") as f:
        header = f.read(44)
    if len(header) < 44:
        raise ValueError("wav too short")
    if (header[:4] != b"RIFF" or header[8:16] != b"WAVEfmt "
            or header[36:40] != b"data"):
        raise ValueError("expected VoiceBench PCM WAV header")
    fmt, channels, rate = struct.unpack_from("<HHI", header, 20)
    bits = struct.unpack_from("<H", header, 34)[0]
    data_bytes = struct.unpack_from("<I", header, 40)[0]
    actual = os.path.getsize(path) - 44
    return {"format": fmt, "channels": channels, "rate": rate, "bits": bits,
            "data_bytes": data_bytes, "actual_data_bytes": actual}


def window_length(rate):
    # Swift rounds positive half samples up, including 220.5 at 22.05 kHz.
    return (rate + 50) // 100


def wav_onset(path, rate):
    """Read only complete 10 ms windows through the first sustained onset."""
    window = window_length(rate)
    if not window:
        raise ValueError("sample rate too low for a 10 ms window")
    frame = struct.Struct(f"<{window}h")
    # WAVWriter scales Float to Int16 with a symmetric peak of 32767.
    threshold = window * (32767 * 10 ** (-50 / 20)) ** 2
    run = 0
    with open(path, "rb") as f:
        f.seek(44)
        while True:
            data = f.read(frame.size)
            if len(data) < frame.size:
                return None
            energy = sum(x * x for x in frame.unpack(data))
            run = run + 1 if energy > threshold else 0
            if run == 3:
                return (f.tell() - 44) // 2 - 3 * window


def playback_metrics(events, rate, onset, streaming):
    """Replay an ordered, validated chunk log. Targets are exclusive sample counts."""
    def arrived(count):
        return next((e["arrivalMs"] for e in events if e["cumulativeSamples"] >= count), None)

    # Round 200 ms to a whole sample once, relative to the onset.
    ready = arrived(onset + (rate + 2) // 5)
    underruns = None
    if streaming and len(events) > 1 and ready is not None:
        # Start with all simultaneous arrivals. Preserve fractional sample time
        # across chunks and restart the playback clock after each gap.
        delivered = max(e["cumulativeSamples"] for e in events if e["arrivalMs"] <= ready + 1e-9)
        empty_at = ready + (delivered - onset) * 1000.0 / rate
        underruns = 0
        for event in events:
            arrival = event["arrivalMs"]
            if arrival <= ready + 1e-9:
                continue
            if arrival > empty_at + 1e-6:
                underruns += 1
            empty_at = max(empty_at, arrival) + event["samples"] * 1000.0 / rate
    return {
        "first_chunk_ms": events[0]["arrivalMs"],
        "first_speech_block_ms": arrived(onset + 1),
        "speech_confirmed_ms": arrived(onset + 3 * window_length(rate)),
        "speech_onset_ms": onset * 1000.0 / rate,
        "leading_silence_ms": onset * 1000.0 / rate,
        "buffer_ready_ms": ready,
        "underruns": underruns,
    }


def read_chunks(path, rate, samples, expected_count):
    """Validate the timeline before using any cumulative offset for playback."""
    events = []
    cumulative = 0
    last = 0
    with open(path, encoding="utf-8") as f:
        lines = (json.loads(line) for line in f if line.strip())
        for i, event in enumerate(lines):
            size = event["samples"]
            if not isinstance(size, int) or size < 0:
                raise ValueError(f"invalid sample count at chunk {i}")
            if size == 0:
                continue  # Swift ignores empty callbacks.
            arrival = event["arrivalMs"]
            if not math.isfinite(arrival) or arrival < last:
                raise ValueError(f"invalid or decreasing arrivalMs at chunk {i}")
            if event.get("sampleRate", rate) != rate or event.get("index", i) != i:
                raise ValueError(f"wrong sample rate or index at chunk {i}")
            cumulative += size
            if event["cumulativeSamples"] != cumulative:
                raise ValueError(f"wrong cumulativeSamples at chunk {i}")
            last = arrival
            events.append(event)
    if not events or len(events) != expected_count:
        raise ValueError(f"chunk_count csv={expected_count} file={len(events)}")
    if cumulative != samples:
        raise ValueError(f"chunk samples sum {cumulative} != {samples}")
    return events


def check_row(row, base_dir, playback=None):
    """Return issues and optionally fill a dict with the independent measurements."""
    problems = []
    if row.get("status") != "ok":
        return problems
    if playback is None:
        playback = {}
    playback["unchecked_reason"] = "invalid_artifacts"
    sample_id = row.get("sample_id")
    if row.get("round") and row.get("attempt"):
        sample_id = f"{sample_id}-r{row['round']}-a{row['attempt']}"
    total_ms = fnum(row.get("total_ms"))
    rtf = fnum(row.get("rtf"))
    try:
        samples = int(row.get("samples") or 0)
        rate = int(row.get("sample_rate") or 0)
    except (TypeError, ValueError):
        return [f"{sample_id}: invalid samples or sample_rate"]
    if samples <= 0 or rate <= 0:
        problems.append(f"{sample_id}: ok row with samples={samples} rate={rate}")
        return problems
    duration_s = samples / rate
    if total_ms is not None and duration_s > 0 and rtf is not None:
        recomputed = total_ms / 1000.0 / duration_s
        if abs(recomputed - rtf) > max(1e-5, abs(recomputed) * 1e-4):
            problems.append(f"{sample_id}: rtf mismatch csv={rtf} recomputed={recomputed}")
    audio = os.path.join(base_dir, row.get("audio_path") or "")
    try:
        h = read_wav_header(audio)
        if (h["format"], h["channels"], h["bits"]) != (1, 1, 16):
            raise ValueError("expected mono PCM16 WAV")
        if h["rate"] != rate:
            raise ValueError(f"wav rate={h['rate']} csv rate={rate}")
        if h["actual_data_bytes"] != samples * 2 or h["data_bytes"] != samples * 2:
            raise ValueError(f"wav length inconsistent with {samples} samples")
        onset = wav_onset(audio, rate)
    except (OSError, ValueError) as e:
        problems.append(f"{sample_id}: bad wav {e}")
        return problems
    chunks = os.path.join(base_dir, row.get("chunks_path") or "")
    try:
        events = read_chunks(chunks, rate, samples, int(row.get("chunk_count") or 0))
        if total_ms is not None and events[-1]["arrivalMs"] > total_ms + 0.000501:
            raise ValueError("last chunk arrives after total_ms")
    except (OSError, ValueError, KeyError, TypeError) as e:
        problems.append(f"{sample_id}: bad chunks {e}")
        return problems
    if onset is None:
        playback["unchecked_reason"] = "no_onset"
        problems.append(f"{sample_id}: no three consecutive 10 ms windows above -50 dBFS in WAV")
        return problems
    streaming = row.get("streaming") == "true"
    measured = playback_metrics(events, rate, onset, streaming)
    playback.update(measured)
    if not streaming:
        reason = "not_streaming"
    elif len(events) == 1:
        reason = "single_chunk"
    elif measured["buffer_ready_ms"] is None:
        reason = "buffer_below_200_ms"
    else:
        reason = missing_playback_field(row)
    for field, expected in measured.items():
        if field not in row:  # speech_confirmed_ms is derived here, older CSVs may omit fields.
            continue
        value = fnum(row[field])
        if value is None and expected is None and not row[field]:
            continue
        if (field == "underruns" and expected is None and value == 0
                and not row.get("delivery_mode") and (not streaming or len(events) == 1)):
            continue  # Historical non-applicable zero, never count it as a native check.
        tolerance = 0 if field == "underruns" else 0.000501
        if value is None or expected is None or not math.isclose(value, expected, rel_tol=0, abs_tol=tolerance):
            problems.append(f"{sample_id}: {field} csv={row[field]!r} recomputed={expected}")
            reason = reason or "playback_mismatch"
    playback["unchecked_reason"] = reason
    return problems


def audit_rows(rows, base_dir):
    """Annotate in-memory rows for pooling. Never rewrite the input CSV."""
    problems = []
    playback_audit = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        record = {
            k: row.get(k) for k in
            ("phase", "round", "attempt", "sample_id", "lang", "group", "delivery_mode")
        }
        problems.extend(check_row(row, base_dir, record))
        row["speech_confirmed_ms"] = record.get("speech_confirmed_ms")
        row["unchecked_reason"] = record["unchecked_reason"]
        playback_audit.append(record)
    return problems, playback_audit


def compare_with_summary(groups, summary_path):
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    declared = summary.get("groups", [])
    def key(g):
        return (g["phase"], g["loadCondition"], g.get("round", 0), g["lang"], g["group"], bool(g["streaming"]))
    declared_map = {key(g): g for g in declared}
    diffs = []
    for g in groups:
        k = (g["phase"], g["load_condition"], g["round"], g["lang"], g["group"], g["streaming"])
        if k not in declared_map:
            diffs.append(f"group missing in summary: {k}")
            continue
        d = declared_map[k]
        for a, b in (("total", "total"), ("ok", "ok"), ("failed", "failed"),
                     ("p50TotalMs", "p50TotalMs"), ("p95TotalMs", "p95TotalMs"),
                     ("maxTotalMs", "maxTotalMs"), ("rtfP50", "rtfP50"),
                     ("rtfP95", "rtfP95"), ("rtfMax", "rtfMax"),
                     ("firstSpeechBlockP95Ms", "firstSpeechBlockP95Ms"),
                     ("underrunTotal", "underrunTotal")):
            av, bv = g.get(a), d.get(b)
            # Older versions recorded a zero even when no playback simulation ran.
            if a == "underrunTotal" and {av, bv} == {None, 0}:
                continue
            if isinstance(av, float) or isinstance(bv, float):
                if av is None and bv is None:
                    continue
                # CSV stores ms with 3 decimals and RTF with 6; the Swift summary is
                # computed from full-precision values, so allow the CSV rounding slack.
                if a.endswith("Ms"):
                    tol = 0.0011
                else:
                    tol = 2e-6
                if av is None or bv is None or abs(av - bv) > tol:
                    diffs.append(f"{k} {a}: recomputed={av} summary={bv}")
            elif av != bv:
                diffs.append(f"{k} {a}: recomputed={av} summary={bv}")
    for k in declared_map:
        if k not in {(g["phase"], g["load_condition"], g["round"], g["lang"], g["group"], g["streaming"]) for g in groups}:
            diffs.append(f"group in summary but absent from CSV: {k}")
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--phase", default=None, help="only recompute rows with this phase")
    ap.add_argument("--round", type=int, default=None, help="only recompute rows with this round")
    args = ap.parse_args()
    rows = load_rows(args.csv)
    if args.phase is not None:
        rows = [r for r in rows if r.get("phase") == args.phase]
    if args.round is not None:
        rows = [r for r in rows if int(r.get("round") or 0) == args.round]
    base = os.path.dirname(os.path.abspath(args.csv))
    problems, playback_audit = audit_rows(rows, base)
    groups = summarize(rows)
    diffs = []
    if args.summary:
        diffs = compare_with_summary(groups, args.summary)
    report = {
        "csv": os.path.abspath(args.csv),
        "rows": len(rows),
        "ok": sum(1 for r in rows if r.get("status") == "ok"),
        "failed": sum(1 for r in rows if r.get("status") != "ok"),
        "groups": groups,
        "playback_audit": playback_audit,
        "row_problems": problems,
        "summary_differences": diffs,
        "consistent": not problems and not diffs,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    sys.exit(0 if report["consistent"] else 1)


if __name__ == "__main__":
    main()

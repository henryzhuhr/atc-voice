#!/usr/bin/env python3
"""Independent recomputation of benchmark summaries from per-sentence CSV rows.

This script intentionally does NOT import or reuse the Swift Summary code. It re-derives
counts, nearest-rank percentiles, and row invariants from the raw CSV / WAV / JSONL files.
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
    s = (s or "").strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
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
        underruns = sum(int(r.get("underruns") or 0) for r in ok)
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
            "underrunTotal": underruns,
        })
    return groups


def read_wav_header(path):
    with open(path, "rb") as f:
        header = f.read(44)
    if len(header) < 44:
        raise ValueError("wav too short")
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError("bad RIFF/WAVE magic")
    fmt, channels, rate = struct.unpack_from("<HHI", header, 20)
    bits = struct.unpack_from("<H", header, 34)[0]
    data_bytes = struct.unpack_from("<I", header, 40)[0]
    actual = os.path.getsize(path) - 44
    return {"format": fmt, "channels": channels, "rate": rate, "bits": bits,
            "data_bytes": data_bytes, "actual_data_bytes": actual}


def check_row(row, base_dir):
    problems = []
    status = row.get("status", "")
    if status != "ok":
        return problems
    total_ms = fnum(row.get("total_ms"))
    rtf = fnum(row.get("rtf"))
    samples = int(row.get("samples") or 0)
    rate = int(row.get("sample_rate") or 0)
    if samples <= 0 or rate <= 0:
        problems.append(f"{row.get('sample_id')}: ok row with samples={samples} rate={rate}")
        return problems
    duration_s = samples / rate
    if total_ms is not None and duration_s > 0 and rtf is not None:
        recomputed = total_ms / 1000.0 / duration_s
        if abs(recomputed - rtf) > max(1e-5, abs(recomputed) * 1e-4):
            problems.append(f"{row.get('sample_id')}: rtf mismatch csv={rtf} recomputed={recomputed}")
    audio = os.path.join(base_dir, row.get("audio_path", ""))
    if not os.path.isfile(audio):
        problems.append(f"{row.get('sample_id')}: missing audio {audio}")
    else:
        try:
            h = read_wav_header(audio)
            if h["channels"] != 1:
                problems.append(f"{row.get('sample_id')}: channels={h['channels']} expected mono")
            if h["rate"] != rate:
                problems.append(f"{row.get('sample_id')}: wav rate={h['rate']} csv rate={rate}")
            if h["bits"] != 16:
                problems.append(f"{row.get('sample_id')}: bits={h['bits']} expected 16")
            if h["actual_data_bytes"] != samples * 2:
                problems.append(f"{row.get('sample_id')}: wav data bytes {h['actual_data_bytes']} != samples*2 {samples*2}")
        except Exception as e:
            problems.append(f"{row.get('sample_id')}: bad wav {e}")
    chunks = os.path.join(base_dir, row.get("chunks_path", ""))
    if not os.path.isfile(chunks):
        problems.append(f"{row.get('sample_id')}: missing chunks {chunks}")
    else:
        events = []
        with open(chunks, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        if len(events) != int(row.get("chunk_count") or 0):
            problems.append(f"{row.get('sample_id')}: chunk_count csv={row.get('chunk_count')} file={len(events)}")
        if events:
            if sum(e["samples"] for e in events) != samples:
                problems.append(f"{row.get('sample_id')}: chunk samples sum {sum(e['samples'] for e in events)} != {samples}")
            if events[-1]["cumulativeSamples"] != samples:
                problems.append(f"{row.get('sample_id')}: last cumulative != samples")
            if any(events[i]["arrivalMs"] > events[i + 1]["arrivalMs"] + 1e-6 for i in range(len(events) - 1)):
                problems.append(f"{row.get('sample_id')}: arrival times not monotonic")
    return problems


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
    ap = argparse.ArgumentParser()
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
    groups = summarize(rows)
    problems = []
    for r in rows:
        problems.extend(check_row(r, base))
    diffs = []
    if args.summary:
        diffs = compare_with_summary(groups, args.summary)
    report = {
        "csv": os.path.abspath(args.csv),
        "rows": len(rows),
        "ok": sum(1 for r in rows if r.get("status") == "ok"),
        "failed": sum(1 for r in rows if r.get("status") != "ok"),
        "groups": groups,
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

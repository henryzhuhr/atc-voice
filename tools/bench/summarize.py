#!/usr/bin/env python3
"""Audit VoiceBench directories and pool individual rows across rounds.

The JSON playback_audit lists independent PCM16 and chunk measurements.
native_underruns requires full playback coverage of successful native multi-chunk
rows. native_underruns_observed covers the checked subset only.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "review"))
import recompute


def metric(rows, key, stat):
    numbers = (recompute.fnum(r.get(key)) for r in rows)
    values = [v for v in numbers if v is not None]
    if not values:
        return None
    if stat == "median":
        value = median(values)
    elif stat == "sum":
        value = sum(values)
    else:
        value = recompute.percentile(values, stat)
    return round(value, 6)


def groups(rows):
    yield "all", rows
    for short in ("short-zh", "short-en", "compound-zh", "compound-en", "switch"):
        subset = [r for r in rows if r["group"] == short]
        if subset:
            yield short, subset


def stats(rows):
    success = [r for r in rows if r["status"] == "ok"]
    counts = [u for u in map(recompute.underrun_count, success) if u is not None]
    native = [
        r for r in success
        if r.get("delivery_mode") == "native" and int(r["chunk_count"]) > 1
    ]
    checked = []
    unchecked = Counter()
    for row in native:
        reason = row.get("unchecked_reason") or recompute.missing_playback_field(row)
        if reason:
            unchecked[reason] += 1
        else:
            checked.append(recompute.underrun_count(row))
    observed = sum(checked) if checked else None
    data = {
        "recorded": len(rows),
        "ok": len(success),
        "failed": len(rows) - len(success),
        "single_chunk": sum(int(r["chunk_count"]) == 1 for r in success),
        "native_multichunk": len(native),
        "native_speech_p95_ms": metric(native, "first_speech_block_ms", 0.95),
        "native_speech_confirmed_p95_ms": metric(native, "speech_confirmed_ms", 0.95),
        "native_buffer_p95_ms": metric(native, "buffer_ready_ms", 0.95),
        "native_playback_checked": len(checked),
        "native_playback_unchecked": len(native) - len(checked),
        "native_playback_unchecked_reasons": dict(unchecked),
        "native_underruns": None if unchecked else observed,
        "native_underruns_observed": observed,
        "underruns": sum(counts) if counts else None,
        "underrun_cases": sum(u > 0 for u in counts),
        "playback_checked": len(counts),
        "buffer_unavailable": sum(
            recompute.fnum(r.get("buffer_ready_ms")) is None for r in success
        ),
        "thermal": dict(Counter(r.get("thermal_state") or "unknown" for r in rows)),
    }
    for key in (
        "total_ms",
        "rtf",
        "first_chunk_ms",
        "first_speech_block_ms",
        "speech_confirmed_ms",
        "leading_silence_ms",
        "buffer_ready_ms",
    ):
        for label, p in [("p50", 0.50), ("p95", 0.95), ("p99", 0.99), ("max", 1)]:
            data[f"{key}_{label}"] = metric(success, key, p)
    for key in ("rss_mb", "peak_rss_mb", "footprint_mb"):
        data[f"{key}_median"] = metric(success, key, "median")
        data[f"{key}_max"] = metric(success, key, 1)
    for key, limit in [
        ("total_ms_p95", 600),
        ("rtf_p95", 0.3),
        ("rss_mb_median", 1536),
    ]:
        value = data[key]
        data[key + "_margin_pct"] = (
            round(100 * (1 - value / limit), 3) if value is not None else None
        )
    return data


def audit(folder):
    config = json.loads((folder / "run.json").read_text())
    proc = json.loads((folder / "process.json").read_text())
    path = folder / "sentences.csv"
    raw = recompute.load_rows(path) if path.exists() else []
    rows = [r for r in raw if r["phase"] != "warmup"]
    issues, playback_audit = recompute.audit_rows(raw, folder)
    samples = config["sampleIDs"]
    expected = proc["expected"]
    for r in raw:
        if r["run_id"] != config["runID"] or r["phase"] not in (
            "warmup",
            config["phase"],
        ):
            issues.append(f"identity mismatch at {r['sample_id']}")
        if r.get("end_uptime_ns") and r.get("start_uptime_ns"):
            ms = (int(r["end_uptime_ns"]) - int(r["start_uptime_ns"])) / 1e6
            if abs(ms - float(r["total_ms"])) > 0.001:
                issues.append(f"uptime mismatch at {r['sample_id']}")
    per_round = defaultdict(list)
    for r in raw:
        per_round[r["phase"], r["round"], r["attempt"]].append(r)
    for (phase, num, attempt), items in per_round.items():
        summary = folder / f"summary-{phase}-r{num}-a{attempt}.json"
        if summary.exists():
            issues.extend(
                recompute.compare_with_summary(recompute.summarize(items), summary)
            )
        elif not proc["exit"]:
            issues.append("Missing " + summary.name)
    warm = [r for r in raw if r["phase"] == "warmup"]
    requested = proc["cmd"]
    warm_ids = (
        requested[requested.index("--warmup-ids") + 1].split(",")
        if "--warmup-ids" in requested
        else []
    )
    warmed = [r["sample_id"] for r in warm] == warm_ids and all(
        r["status"] == "ok" for r in warm
    )
    complete = len(rows) == expected and all(
        r["sample_id"] == samples[i % len(samples)]
        and int(r["round"]) == i // len(samples)
        for i, r in enumerate(rows)
    )
    passed = (
        complete
        and not proc["exit"]
        and warmed
        and all(r["status"] == "ok" for r in rows)
    )
    result = dict(
        name=config["runID"],
        phase=config["phase"],
        load=config["loadCondition"],
        group=config["seedGroup"],
        config=config["backendConfig"],
        mode=sorted(
            set(
                r.get("delivery_mode")
                or ("stream-requested" if config["stream"] else "whole")
                for r in rows
            )
        ),
        warmup_ok=warmed,
        expected=expected,
        complete=complete,
        all_generated=passed,
        cold_pcm_ms=proc.get("cold_pcm_ms"),
        exit=proc["exit"],
        issues=issues,
        playback_audit=playback_audit,
        errors=[
            (r["sample_id"], r["status"], r["error"])
            for r in raw
            if r["status"] != "ok"
        ],
        groups={label: stats(items) for label, items in groups(rows)},
        rounds={
            str(i): stats(items)
            for (p, i, a), items in per_round.items()
            if p != "warmup"
        },
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument(
        "--out", type=Path, help="Write pooled JSON and tabular .csv alongside"
    )
    args = p.parse_args()
    results = []
    table = []
    for folder in args.folders:
        record = audit(folder)
        results.append(record)
        for label, metrics in record["groups"].items():
            metrics = metrics.copy()
            reasons = "native_playback_unchecked_reasons"
            metrics[reasons] = json.dumps(metrics[reasons])
            table.append(
                dict(
                    name=record["name"],
                    phase=record["phase"],
                    load=record["load"],
                    seed_group=record["group"],
                    delivery_mode="|".join(record["mode"]),
                    group=label,
                    expected_total=record["expected"],
                    complete=record["all_generated"],
                    issues=len(record["issues"]),
                    **metrics,
                )
            )
        short = [
            record["groups"][g]
            for g in ("short-zh", "short-en")
            if g in record["groups"]
        ]
        g = record["groups"]["all"]
        print(
            record["name"],
            f"{g['ok']}/{record['expected']}",
            "zh/en P95 ms",
            "/".join(str(x["total_ms_p95"]) for x in short),
            "RTF",
            "/".join(str(x["rtf_p95"]) for x in short),
            "RSS",
            g["rss_mb_median"],
            "native gaps" if g["native_multichunk"] else "gaps",
            g["native_underruns"] if g["native_multichunk"] else g["underruns"],
            "native unchecked",
            g["native_playback_unchecked"],
            "issues",
            len(record["issues"]),
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        with args.out.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return int(any(r["issues"] for r in results))


if __name__ == "__main__":
    sys.exit(main())

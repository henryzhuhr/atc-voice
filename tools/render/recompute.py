#!/usr/bin/env python3
"""Independent re-computation of a render-probe run from frames.csv (stdlib only).

Usage:
    python3 tools/render/recompute.py results/render/baseline
    python3 tools/render/recompute.py results/render/baseline/frames.csv results/render/baseline/summary.json

This script does not import or reuse probe code. It checks that summary.json is
consistent with the per-frame CSV under the documented conventions:
  * GPU percentiles are nearest-rank, no interpolation: sorted[ceil(p*n)-1]
  * interval stats exclude frame 0 (whose interval_ms is written as 0)
  * long_interval_frames = count(interval_ms > 1.5 * 1000/fps)
  * dropped_frames = expected_frames - frames = missed_ticks
  * actual_fps = frames / duration_s, duration_s = wall end - t0
CSV values are rounded to 4 decimals, so ms comparisons use a 2e-3 ms tolerance.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path


def nearest_rank(sorted_values: list[float], p: float) -> float:
    """sorted[ceil(p*n)-1], clamped to [0, n-1]."""
    n = len(sorted_values)
    if n == 0:
        return float("nan")
    idx = max(0, min(n - 1, math.ceil(p * n) - 1))
    return sorted_values[idx]


def stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min_ms": None, "mean_ms": None, "p50_ms": None,
                "p95_ms": None, "p99_ms": None, "max_ms": None}
    s = sorted(values)
    return {
        "count": len(values),
        "min_ms": s[0],
        "mean_ms": sum(values) / len(values),
        "p50_ms": nearest_rank(s, 0.50),
        "p95_ms": nearest_rank(s, 0.95),
        "p99_ms": nearest_rank(s, 0.99),
        "max_ms": s[-1],
    }


def close(a: float, b: float, tol: float = 2e-3) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol


def main(argv: list[str]) -> int:
    if len(argv) == 2:
        run_dir = Path(argv[1])
        csv_path = run_dir / "frames.csv"
        summary_path = run_dir / "summary.json"
    elif len(argv) == 3:
        csv_path = Path(argv[1])
        summary_path = Path(argv[2])
    else:
        print(__doc__)
        return 2

    summary = json.loads(summary_path.read_text())
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    expected_fields = ["frame_index", "wall_ms_since_start", "interval_ms", "gpu_ms"]
    problems: list[str] = []
    extended_fields = expected_fields + [
        "tick_index", "start_ticks", "end_ticks", "memory_ticks", "allocated_bytes",
        "rss_bytes", "footprint_bytes",
    ]
    if fields not in (expected_fields, extended_fields):
        problems.append(f"CSV header {fields} != {expected_fields}")

    frame_index = [int(r["frame_index"]) for r in rows]
    wall = [float(r["wall_ms_since_start"]) for r in rows]
    interval = [float(r["interval_ms"]) for r in rows]
    gpu = [float(r["gpu_ms"]) for r in rows]

    if frame_index != list(range(len(rows))):
        problems.append("frame_index is not contiguous 0..frames-1")
    if rows and abs(interval[0]) > 1e-9:
        problems.append(f"first interval_ms is {interval[0]}, expected 0")
    if rows and abs(wall[0]) > 0.5:
        problems.append(f"first wall_ms_since_start is {wall[0]}, expected ~0")
    if fields == extended_fields:
        stamps = summary["timestamps"]
        t0 = stamps["measurement_start_ticks"]
        period = stamps["tick_period_ticks"]
        tick_ms = (summary["system"]["mach_timebase_numer"]
                   / summary["system"]["mach_timebase_denom"] / 1_000_000)
        next_tick = 0
        last_sample = t0
        for i, row in enumerate(rows):
            tick, start, end, sample = (int(row[k]) for k in
                                        ("tick_index", "start_ticks", "end_ticks", "memory_ticks"))
            if (tick != next_tick or start < t0 + tick * period or not last_sample <= start <= end <= sample
                    or not close(wall[i], (start - t0) * tick_ms, 0.00006)):
                problems.append(f"invalid timing or skipped tick accounting at frame {i}")
                break
            next_tick = max(tick + 1, (end - t0) // period + 1)
            last_sample = sample
        if next_tick < summary["expected_frames"]:
            problems.append("sampling ended before the final scheduled tick")

    gpu_stats = stats(gpu)
    interval_stats = stats(interval[1:])
    fps = float(summary["target_fps"])
    tick_ms = 1000.0 / fps
    long_threshold = 1.5 * tick_ms
    long_count = sum(1 for x in interval[1:] if x > long_threshold)
    gpu_over_tick = sum(1 for x in gpu if x > tick_ms)
    frames = len(rows)
    expected_frames = int(summary["expected_frames"])
    dropped = expected_frames - frames
    actual_fps_from_summary = float(summary["actual_fps"])
    duration_from_summary = float(summary["duration_s"])
    actual_fps_recomputed = frames / duration_from_summary if duration_from_summary > 0 else float("nan")
    span = (wall[-1] - wall[0]) if rows else 0.0

    def check(name: str, recomputed, reported, tol: float = 2e-3) -> None:
        ok = close(recomputed, reported, tol) if isinstance(recomputed, float) or isinstance(reported, float) else recomputed == reported
        status = "ok" if ok else "MISMATCH"
        print(f"  {status:8s} {name}: recomputed={recomputed!r} summary={reported!r}")
        if not ok:
            problems.append(f"{name}: recomputed {recomputed!r} vs summary {reported!r}")

    print(f"frames.csv: {csv_path} ({frames} rows)")
    print(f"summary.json: {summary_path} (label={summary.get('label')!r})")
    print("\nGPU (nearest-rank, from frames.csv 4-decimal values):")
    for key in ("count", "min_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"):
        check(f"gpu_ms.{key}", gpu_stats[key], summary["gpu_ms"][key])
    check("gpu_ms_p50 (top-level)", gpu_stats["p50_ms"], summary["gpu_ms_p50"])
    check("gpu_ms_p95 (top-level)", gpu_stats["p95_ms"], summary["gpu_ms_p95"])
    check("gpu_ms_p99 (top-level)", gpu_stats["p99_ms"], summary["gpu_ms_p99"])
    check("gpu_ms_max (top-level)", gpu_stats["max_ms"], summary["gpu_ms_max"])

    print("\nIntervals (frame 0 excluded):")
    for key in ("count", "min_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"):
        check(f"interval_ms.{key}", interval_stats[key], summary["interval_ms"][key])
    check("wall_span_ms", span, summary["wall_span_ms"], tol=5e-3)

    print("\nPacing / drop accounting:")
    check("frames", frames, summary["frames"])
    check("expected_frames", expected_frames, summary["expected_frames"])
    check("dropped_frames = expected_frames - frames", dropped, summary["dropped_frames"])
    check("drop_detection.missed_ticks", dropped, summary["drop_detection"]["missed_ticks"])
    check("drop_detection.rendered_frames", frames, summary["drop_detection"]["rendered_frames"])
    check("long_interval_frames", long_count, summary["long_interval_frames"])
    check("long_interval_frames (drop_detection)", long_count, summary["drop_detection"]["long_interval_frames"])
    check("frames_with_gpu_over_one_tick", gpu_over_tick, summary["drop_detection"]["frames_with_gpu_over_one_tick"])
    check("long_interval_threshold_ms", long_threshold, summary["long_interval_threshold_ms"], tol=1e-6)
    check("actual_fps = frames / duration_s", actual_fps_recomputed, actual_fps_from_summary, tol=1e-4)
    print(f"  duration_s = {duration_from_summary:.6f} s, requested = {summary.get('requested_duration_s')} s, "
          f"expected_frames = {expected_frames}, target_fps = {fps}")
    print(f"  (dropped = {dropped}, long_interval_frames = {long_count}, "
          f"frames_with_gpu_over_one_tick = {gpu_over_tick})")

    # Drop preview consistency (if any drops were recorded).
    preview = summary["drop_detection"].get("dropped_tick_indices_preview") or []
    if dropped == 0 and preview:
        problems.append("dropped_frames == 0 but dropped_tick_indices_preview is non-empty")

    # Memory sanity: top-level allocated_bytes should equal the recorded after-allocation value.
    if summary["allocated_bytes"] != summary["memory"]["allocated_bytes_after_allocation"]:
        problems.append("allocated_bytes != memory.allocated_bytes_after_allocation")
    else:
        print(f"\nMemory: allocated_bytes={summary['allocated_bytes']} "
              f"({summary['allocated_bytes'] / 1024**3:.3f} GiB), "
              f"recommended_max_working_set_bytes={summary['memory']['recommended_max_working_set_bytes']}")

    if problems:
        print("\nRESULT: MISMATCH")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nRESULT: OK — frames.csv and summary.json are consistent under the documented conventions.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

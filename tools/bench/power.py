#!/usr/bin/env python3
"""Run one separate chip-wide power probe around a compare.py job on macOS."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time

import compare

CHANNELS = ("cpu_power", "gpu_power", "ane_power", "ram_power", "chip_power", "sys_power")


def window(samples, start, end):
    """Weight each previous-to-current reception interval by its overlap."""
    if end <= start:
        raise ValueError("nonpositive observation window")
    spans = []
    for prev, cur in zip(samples, samples[1:]):
        a, b = prev["uptime_ns"], cur["uptime_ns"]
        if b <= a:
            raise ValueError("nonmonotonic power stream")
        dt = min(end, b) - max(start, a)
        if dt > 0:
            spans.append((dt, cur))
    covered = sum(dt for dt, _ in spans)
    means = {}
    for key in CHANNELS:
        if covered == end - start and all(
            isinstance(s.get(key), (int, float)) and math.isfinite(s[key]) for _, s in spans
        ):
            means[key] = sum(dt * s[key] for dt, s in spans) / covered
    return dict(start_ns=start, end_ns=end, seconds=(end - start) / 1e9,
                intervals=len(spans), coverage=covered / (end - start), mean_w=means)


def summarize(samples, timings, rows, valid):
    measured = [r for r in rows if r["phase"] != "warmup"]
    result = {"scope": "whole machine, not per process", "complete_trial": valid,
              "before": window(samples, *timings["before"]),
              "after": window(samples, *timings["after"])}
    if not valid or not measured or any(r["status"] != "ok" for r in measured):
        result["complete_trial"] = False
        return result
    work = window(samples, int(measured[0]["start_uptime_ns"]), int(measured[-1]["end_uptime_ns"]))
    audio_s = sum(int(r["samples"]) / int(r["sample_rate"]) for r in measured)
    result.update(work=work, audio_s=audio_s, count=len(measured))
    # Includes gaps between sentences (such as WAV writes). Do not subtract
    # fluctuating background activity as if it were a per-model energy counter.
    if "chip_power" in work["mean_w"] and audio_s > 0:
        result["chip_j_per_audio_s"] = work["mean_w"]["chip_power"] * work["seconds"] / audio_s
    return result


def capture(macmon, interval_ms, idle, execute):
    """Bracket one serial measurement and tag each machine sample with uptime."""
    cmd = [str(macmon), "pipe", "-i", str(interval_ms)]
    version = subprocess.check_output([str(macmon), "--version"], text=True).strip()
    samples = []
    ready = Event()
    timer = time.monotonic_ns
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)

    def collect():
        for line in proc.stdout:
            stamp = timer()
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(value, dict) or "chip_power" not in value:
                continue
            samples.append({"uptime_ns": stamp, **{k: value.get(k) for k in CHANNELS}})
            if len(samples) >= 2:
                ready.set()

    thread = Thread(target=collect, daemon=True)
    thread.start()
    try:
        if not ready.wait(timeout=10):
            raise SystemExit("No chip power events. Check macmon version and counters.")
        before = timer()
        time.sleep(idle)
        timings = {"before": [before, timer()]}
        code = execute()
        time.sleep(1)
        after = timer()
        time.sleep(idle)
        timings["after"] = [after, timer()]
        time.sleep(2 * interval_ms / 1000)
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        thread.join(timeout=2)
        proc.stdout.close()
    return code, samples, timings, dict(version=version, command=cmd, max_interval_ms=max(
        (b["uptime_ns"] - a["uptime_ns"]) / 1e6 for a, b in zip(samples, samples[1:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macmon", type=Path, required=True)
    parser.add_argument("--interval-ms", type=int, default=250)
    parser.add_argument("--idle", type=float, default=8)
    parser.add_argument("job", nargs=argparse.REMAINDER, help="-- <compare.py arguments>")
    args = parser.parse_args()
    argv = args.job[1:] if args.job[:1] == ["--"] else args.job
    job = compare.parse_args(argv)
    if (not 100 <= args.interval_ms <= 1000 or not 2 <= args.idle <= 120
            or job.baseline or job.phase == "cold"):
        parser.error("use 100–1000 ms samples, 2–120 s idle windows and an unloaded warm job")
    out = job.root / job.name
    if out.exists():
        parser.error(f"existing output {out}")
    code, samples, timings, metadata = capture(
        args.macmon, args.interval_ms, args.idle, lambda: compare.run(job, argv))
    with (out / "power.jsonl").open("x") as f:
        for sample in samples:
            print(json.dumps(sample), file=f)
    rows = []
    if (out / "sentences.csv").is_file():
        with (out / "sentences.csv").open() as f:
            rows = list(csv.DictReader(f))
    summary = summarize(samples, timings, rows, code == 0)
    summary.update(metadata)
    if any(summary[name]["coverage"] < 1 for name in ["before", "after", "work"] if name in summary):
        raise SystemExit("Power events do not cover the whole observation window")
    return code


if __name__ == "__main__":
    sys.exit(main())

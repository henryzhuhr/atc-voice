#!/usr/bin/env python3
r"""Run a render-only baseline, or wrap a VoiceBench command with a fixed Metal load.

python3 tools/render/run.py --config CAL/config.json --out BASE
python3 tools/render/run.py --config CAL/config.json --out LOAD --baseline BASE \
    --sentences VOICE/sentences.csv -- .build/release/voice-bench ... --out VOICE

All paths are relative to the invocation directory. See Sources/RenderProbe/README.md.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right

from recompute import nearest_rank, stats


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


@contextlib.contextmanager
def child(cmd, stdout, stderr=subprocess.STDOUT):
    # Each child owns a new process group. A timed-out wrapper may leave its worker alive.
    proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, start_new_session=True)
    try:
        yield proc
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.05)
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def run_command(args, probe, record):
    frames = args.out / "frames.csv"
    deadline = time.monotonic() + args.startup_timeout
    while True:
        if probe.poll() is not None:
            raise RuntimeError(f"probe exited before sampling ({probe.returncode}), see probe.log")
        if frames.exists():
            with frames.open() as stream:
                header = stream.readline()
                if header.endswith("\n") and "memory_ticks" not in header:
                    raise ValueError("probe lacks timing data; rebuild the render-probe product")
                if header and stream.readline().endswith("\n"):
                    break  # First batch of 30 measured frames has been flushed after warmup.
        if time.monotonic() >= deadline:
            raise TimeoutError("probe did not begin sampling before --startup-timeout")
        time.sleep(0.05)

    with (args.out / "command.stdout.log").open("wb") as stdout, \
            (args.out / "command.stderr.log").open("wb") as stderr:
        record["start_uptime_ns"] = time.monotonic_ns()
        deadline = time.monotonic() + args.timeout
        with child(args.command, stdout, stderr) as cmd:
            try:
                while cmd.poll() is None:
                    if probe.poll() is not None:
                        raise RuntimeError(f"probe exited during command ({probe.returncode})")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("command exceeded --timeout")
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        cmd.wait(timeout=min(remaining, 0.5))
            finally:
                record["end_uptime_ns"] = time.monotonic_ns()
                record["returncode"] = cmd.returncode


def measure(args, record):
    stop = args.out / "stop"
    duration = args.timeout + 30 if args.command else args.duration
    cmd = [str(args.probe), "run", "--config", str(args.config), "--out", str(args.out),
           "--warmup", str(args.warmup), "--duration", str(duration),
           "--stop-file", str(stop), "--label", "loaded" if args.command else "baseline"]
    record["probe_command"] = cmd
    write_json(args.out / "run.json", record)
    with (args.out / "probe.log").open("wb") as log, child(cmd, log) as probe:
        try:
            if args.command:
                try:
                    run_command(args, probe, record)
                finally:
                    if "start_uptime_ns" in record:
                        stop.touch()
                        probe.wait(timeout=30)
            else:
                probe.wait(timeout=args.startup_timeout + duration)
        finally:
            record["probe_returncode"] = probe.returncode
        if probe.returncode:
            raise RuntimeError(f"probe failed ({probe.returncode}), see probe.log")


def distribution(values):
    values = sorted(v for v in values if v > 0)
    return {"count": len(values), "p50": nearest_rank(values, 0.5) if values else None,
            "max": max(values, default=None)}


def intervals(sentences, record):
    start, end = record["start_uptime_ns"], record["end_uptime_ns"]
    if not sentences:
        return [(start, end)], {"scope": "command_including_load_and_exit"}
    with sentences.open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["phase"] != "warmup"]
    if not rows:
        raise ValueError("no non-warmup sentences to measure")
    windows = [(int(r["start_uptime_ns"]), int(r["end_uptime_ns"])) for r in rows]
    previous = start
    for a, b in windows:
        if not previous <= a < b <= end:
            raise ValueError("unordered or overlapping sentences, or timestamps outside command")
        previous = b
    return windows, {
        "scope": "non_warmup_inference_attempts",
        "attempts": len(rows),
        "failed": sum(r["status"] != "ok" for r in rows),
        "voice_peak_rss_mb": distribution(float(r.get("peak_rss_mb") or 0) for r in rows),
    }


def summarize(folder, summary, windows=None):
    """Use the exact Mach tick grid for drops and actual frame boundaries for timing."""
    stamps = summary["timestamps"]
    t0, period = stamps["measurement_start_ticks"], stamps["tick_period_ticks"]
    numer = summary["system"]["mach_timebase_numer"]
    denom = summary["system"]["mach_timebase_denom"]

    def ns(ticks):
        return int(ticks) * numer // denom

    def first_tick(at_ns):
        # First grid deadline >= at_ns. Use integer arithmetic even on 125/3 timebases.
        delta = at_ns * denom - t0 * numer
        return min(summary["expected_frames"], max(0, -(-delta // (period * numer))))

    low, high = ns(t0), ns(stamps["measurement_end_ticks"])
    if windows is None:
        windows = [(low, high)]
    if windows[0][0] < low or windows[-1][1] > high:
        raise ValueError("probe did not cover the full requested measurement")
    starts = [a for a, _ in windows]

    def window(t):
        i = bisect_right(starts, t) - 1
        return i if i >= 0 and t < windows[i][1] else None

    expected = sum(first_tick(b) - first_tick(a) for a, b in windows)
    duration = sum(b - a for a, b in windows) / 1e9
    gpu, spacing, overlapping = [], [], []
    memory = {key: [] for key in ("allocated_bytes", "rss_bytes", "footprint_bytes")}
    previous = previous_start = None
    rendered = actual = count = 0
    last_tick = -1
    with (folder / "frames.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            tick = int(row["tick_index"])
            if not last_tick < tick < summary["expected_frames"] or int(row["frame_index"]) != count:
                raise ValueError("invalid frame sequence")
            last_tick = tick
            count += 1
            if window(ns(t0 + tick * period)) is not None:
                rendered += 1
            start = ns(row["start_ticks"])
            current = window(start)
            if current is not None:
                actual += 1
                if ns(row["end_ticks"]) <= windows[current][1]:
                    gpu.append(float(row["gpu_ms"]))
                if current == previous:
                    spacing.append(float(row["interval_ms"]))
            if previous_start is not None and previous_start < start:
                # The last window starting before this frame also ends latest.
                # Count [previous_start, start) once even if it spans several sentences.
                i = bisect_left(starts, start) - 1
                if i >= 0 and windows[i][1] > previous_start:
                    overlapping.append(float(row["interval_ms"]))
            previous, previous_start = current, start
            if window(ns(row["memory_ticks"])) is not None:
                for key in memory:
                    memory[key].append(int(row[key]))
    if count != summary["frames"]:
        raise ValueError("incomplete frames.csv")
    long_threshold = 1500 / summary["target_fps"]
    return {
        "duration_s": duration, "frames_started": actual,
        "actual_fps": actual / duration if expected else None,
        "expected_ticks": expected, "rendered_ticks": rendered,
        "dropped_frames": expected - rendered,
        "drop_fraction": (expected - rendered) / expected if expected else None,
        "gpu_ms": stats(gpu), "interval_ms": stats(spacing),
        "long_interval_frames": sum(x > long_threshold for x in spacing),
        "overlapping_interval_ms": stats(overlapping),
        "overlapping_long_interval_frames": sum(x > long_threshold for x in overlapping),
        "render_memory": {k: distribution(v) for k, v in memory.items()},
    }


def comparison(folder, summary, measured):
    base = read_json(folder / "summary.json")
    keys = ("target_fps", "requested_warmup_s", "scene_version", "params")
    if (base["label"] != "baseline" or any(base[k] != summary[k] for k in keys)
            or base["config"]["sha256"] != summary["config"]["sha256"]
            or base["device"]["registry_id"] != summary["device"]["registry_id"]
            or base["build"]["build_configuration"] != summary["build"]["build_configuration"]):
        raise ValueError("incompatible render-only baseline")
    baseline = summarize(folder, base)

    def difference(a, b):
        return a - b if a is not None and b is not None else None

    delta = {k: difference(measured[k], baseline[k])
             for k in ("actual_fps", "drop_fraction", "overlapping_long_interval_frames")}
    for key in ("gpu_ms", "interval_ms", "overlapping_interval_ms"):
        delta[key] = {p: difference(measured[key][p], baseline[key][p])
                      for p in ("p50_ms", "p95_ms", "p99_ms")}
    delta["overlapping_interval_ms"]["count"] = (
        measured["overlapping_interval_ms"]["count"] - baseline["overlapping_interval_ms"]["count"])
    return {"baseline": baseline, "loaded_minus_baseline": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="calibrated config.json")
    parser.add_argument("--out", required=True, type=Path, help="new render output directory")
    parser.add_argument("--probe", type=Path, default=Path(".build/release/render-probe"))
    parser.add_argument("--baseline", type=Path, help="independent render-only output to compare")
    parser.add_argument("--sentences", type=Path, help="fresh sentences.csv written by command; "
                        "omit for whole-process timing including loading and teardown")
    parser.add_argument("--duration", type=float, default=60, help="render-only sample seconds")
    parser.add_argument("--warmup", type=float, default=10, help="render warmup seconds")
    parser.add_argument("--timeout", type=float, default=7200, help="total command timeout in seconds")
    parser.add_argument("--startup-timeout", type=float, default=120, help="probe startup incl. warmup")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARG ...]")
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
        if not args.command:
            parser.error("missing command after --")
    if not args.command and (args.baseline or args.sentences):
        parser.error("--baseline and --sentences require a command")
    if not (0 < args.timeout <= 86370 and 0 < args.duration <= 86400
            and 0 <= args.warmup < args.startup_timeout <= 86400):
        parser.error("invalid time budget (seconds); startup timeout must exceed warmup")
    if args.sentences and args.sentences.exists():
        parser.error("--sentences must point to a new file")
    if not args.config.is_file():
        parser.error("--config must be a readable calibration file")
    if args.baseline:
        try:
            base = read_json(args.baseline / "summary.json")
            with (args.baseline / "frames.csv").open() as stream:
                header = stream.readline()
            if (base["label"] != "baseline" or base["requested_warmup_s"] != args.warmup
                    or base["config"]["sha256"] != hashlib.sha256(args.config.read_bytes()).hexdigest()
                    or "measurement_start_ticks" not in base["timestamps"] or "memory_ticks" not in header):
                parser.error("baseline must use the same config and warmup with --stop-file")
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"invalid --baseline: {error}")
    if args.out.exists():
        parser.error("--out already exists; use a new directory")
    args.out.mkdir(parents=True)
    record = {
        "cwd": str(Path.cwd()),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    status = 0
    try:
        try:
            measure(args, record)
        except (TimeoutError, subprocess.TimeoutExpired) as error:
            record["error"] = str(error)
            status = 124
        if not status and record.get("returncode"):
            status = record["returncode"] if record["returncode"] > 0 else 128 - record["returncode"]
        if record.get("probe_returncode") == 0:
            summary = read_json(args.out / "summary.json")
            if args.command:
                windows, info = intervals(args.sentences, record)
                info["command_succeeded"] = status == 0 and not info.get("failed")
            else:
                windows, info = None, {"scope": "render_only"}
            info.update(summarize(args.out, summary, windows))
            if args.baseline:
                info.update(comparison(args.baseline, summary, info))
            write_json(args.out / "overlap.json", info)
            if info.get("failed"):
                status = status or 1
            print(json.dumps(info, ensure_ascii=False, allow_nan=False))
    except KeyboardInterrupt:
        record["error"] = "interrupted"
        status = 130
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, csv.Error) as error:
        record["analysis_or_execution_error"] = str(error)
        status = status or 1
    record["exit_status"] = status
    write_json(args.out / "run.json", record)
    if status:
        print(f"render run failed ({status}), see {args.out / 'run.json'}", file=sys.stderr)
    return status


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())

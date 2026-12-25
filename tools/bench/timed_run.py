#!/usr/bin/env python3
"""Run a command, measure its wall time, and save stdout/stderr/exit info.

Used for cold-start measurements where process startup + model load + first sentence
must be timed from outside the backend. The measured wall time includes process exit,
which is recorded explicitly; raw generate-only time is still in sentences.csv.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("no command given", file=sys.stderr)
        sys.exit(2)
    os.makedirs(args.outdir, exist_ok=True)
    start = time.perf_counter()
    start_wall = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        wall_ms = (time.perf_counter() - start) * 1000.0
        rc = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
        timed_out = False
    except subprocess.TimeoutExpired as e:
        wall_ms = (time.perf_counter() - start) * 1000.0
        rc = None
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        timed_out = True
    with open(os.path.join(args.outdir, f"{args.label}.stdout.txt"), "w", encoding="utf-8") as f:
        f.write(stdout)
    with open(os.path.join(args.outdir, f"{args.label}.stderr.txt"), "w", encoding="utf-8") as f:
        f.write(stderr)
    record = {
        "label": args.label, "start_utc": start_wall, "cmd": cmd,
        "wall_ms": wall_ms, "returncode": rc, "timed_out": timed_out,
        "note": "wall_ms is external process wall time including interpreter/process exit",
    }
    with open(os.path.join(args.outdir, f"{args.label}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(json.dumps(record, ensure_ascii=False))
    sys.exit(0 if rc == 0 and not timed_out else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run a list of compare.py argument lines serially, retaining failed trials."""

import argparse
import json
from pathlib import Path
import shlex
import shutil
import sys

import compare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matrix", type=Path)
    args = ap.parse_args()
    jobs = []
    seen = set()
    for line in args.matrix.read_text().splitlines():
        argv = shlex.split(line, comments=True)
        if not argv:
            continue
        job = compare.parse_args(argv)
        target = (job.root / job.name).resolve()
        if target in seen or target.exists():
            ap.error(f"Target already used: {target}")
        seen.add(target)
        jobs.append((job, argv))
    if not jobs:
        ap.error("No runs requested")
    failed = []
    for job, argv in jobs:
        if shutil.disk_usage(".").free < 8 * 1024**3:
            raise SystemExit("Less than 8 GiB free. Stopping before " + job.name)
        if compare.run(job, argv):
            failed.append(job.name)
    print(json.dumps({"trials": len(jobs), "failed": failed}))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())

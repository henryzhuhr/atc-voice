"""Bound model initialization and inference even if a native backend stops responding."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time

DEFAULT_MAX_FOOTPRINT_MIB = 8192
RUSAGE_INFO_V0 = 0


class RusageInfoV0(ctypes.Structure):
    # Darwin sys/resource.h, struct rusage_info_v0.
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


def footprint_reader():
    if sys.platform != "darwin":
        return lambda pid: None
    try:
        proc_pid_rusage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    except (AttributeError, OSError):
        return lambda pid: None
    # libproc.h takes the address of the caller's buffer and returns 0 on success.
    proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    proc_pid_rusage.restype = ctypes.c_int
    info = RusageInfoV0()

    def footprint(pid):
        if proc_pid_rusage(pid, RUSAGE_INFO_V0, ctypes.byref(info)) == 0:
            return info.ri_phys_footprint / (1024 * 1024)
        return None

    return footprint


def rss_reader():
    if sys.platform != "darwin":
        return lambda pid: None
    # Darwin sys/proc_info.h: PROC_PIDTASKINFO, pti_resident_size in bytes.
    proc_pidinfo = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    proc_pidinfo.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
    )
    info = (ctypes.c_uint64 * 12)()

    def resident(pid):
        if proc_pidinfo(pid, 4, 0, info, ctypes.sizeof(info)) == ctypes.sizeof(info):
            return info[1] / (1024 * 1024)
        return None

    return resident


def run(
    cmd, out, startup, sentence, overall, rss_limit,
    max_footprint_mib=DEFAULT_MAX_FOOTPRINT_MIB, **kw
):
    size = rss_reader()
    footprint = footprint_reader()
    csv_file = out / "sentences.csv"
    seen = None
    peak = None
    peak_footprint = None
    footprint_samples = 0
    cause = None
    started = time.monotonic_ns()
    ready = None
    last = 0
    with subprocess.Popen(cmd, **kw) as proc:
        try:
            while proc.poll() is None:
                elapsed = (time.monotonic_ns() - started) / 1e9
                rss = size(proc.pid)
                if rss is not None:
                    peak = max(peak or 0, rss)
                physical = footprint(proc.pid)
                if physical is not None:
                    peak_footprint = max(peak_footprint or 0, physical)
                    footprint_samples += 1
                if ready is None and any(out.glob("config-*.json")):
                    ready = last = elapsed
                if ready is not None and csv_file.exists():
                    current = csv_file.stat().st_size
                    if current != seen:
                        last, seen = elapsed, current
                if peak and peak > rss_limit:
                    cause = "rss_limit"
                elif peak_footprint is not None and peak_footprint > max_footprint_mib:
                    cause = "footprint_limit"
                elif ready is None and elapsed > startup:
                    cause = "startup_timeout"
                elif ready is not None and elapsed - last > sentence + 5:
                    cause = "native_stall"
                elif elapsed > overall:
                    cause = "overall_timeout"
                if cause:
                    break
                try:
                    proc.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            data = dict(
                start_ns=started,
                end_ns=time.monotonic_ns(),
                exit=proc.returncode,
                startup_budget_s=startup,
                first_config_observed_s=ready,
                rss_limit_mib=rss_limit,
                sampled_peak_mib=peak,
                footprint_limit_mib=max_footprint_mib,
                sampled_peak_footprint_mib=peak_footprint,
                footprint_samples=footprint_samples,
                stopped_by=cause,
            )
            (out / "watch.json").write_text(json.dumps(data, indent=2))
    return 124 if cause else proc.returncode


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-footprint-mib", type=int, default=DEFAULT_MAX_FOOTPRINT_MIB)
    parser.add_argument("out", type=Path)
    parser.add_argument("limits", type=float, nargs=4, metavar="LIMIT")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.max_footprint_mib < 1 or not args.cmd:
        parser.error("Expected a positive physical footprint limit and a command")
    return run(args.cmd, args.out, *args.limits, max_footprint_mib=args.max_footprint_mib)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Bound one local Mac experiment, including all subprocesses in its session."""
import argparse
import ctypes as C
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from watch import footprint_reader, rss_reader


def probe():
    C.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = C.CDLL("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [C.c_char_p]
    objc.objc_getClass.restype = objc.sel_registerName.restype = C.c_void_p
    msg = C.CFUNCTYPE(C.c_long, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
    info = msg(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    if not info:
        raise RuntimeError("Cannot read NSProcessInfo")
    thermal = objc.sel_registerName(b"thermalState")
    low_power = objc.sel_registerName(b"isLowPowerModeEnabled")
    get = C.CDLL(None).sysctlbyname
    get.argtypes = [C.c_char_p, C.c_void_p, C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]

    def sample():
        mem, size = C.c_int(), C.c_size_t(4)
        if get(b"kern.memorystatus_vm_pressure_level", C.byref(mem), C.byref(size), None, 0):
            raise OSError("no pressure measurement")
        battery = psutil.sensors_battery()
        return dict(utc=datetime.now(timezone.utc).isoformat(), thermal=msg(info, thermal),
                    battery=battery.percent if battery else None,
                    plugged=battery.power_plugged if battery else None,
                    low_power=bool(msg(info, low_power)), pressure=mem.value,
                    disk_gib=round(shutil.disk_usage(".").free / 2**30, 2),
                    load1=round(os.getloadavg()[0], 2))

    return sample


def blocked(sample):
    if sample["thermal"] >= 2:
        return "thermal"
    if sample["pressure"] != 1:
        return "pressure"
    if sample["disk_gib"] < 8:
        return "disk"
    if sample["battery"] is not None and sample["battery"] < 20 and not sample["plugged"]:
        return "battery"


def run(args):
    sample = probe()
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rss, physical = rss_reader(), footprint_reader()
    started = time.monotonic()
    with out.open("x") as stream:
        def put(**data):
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")
            stream.flush()
        def power():
            return subprocess.check_output(["pmset", "-g", "batt"], text=True).strip()
        first = sample()
        put(command=args.cmd, power=power(), seconds=args.seconds, mib=args.mib, **first)
        if cause := blocked(first):
            put(stopped=cause)
            return 125
        with subprocess.Popen(args.cmd, start_new_session=True) as proc:
            def interrupt(*_):
                raise KeyboardInterrupt()
            previous = signal.signal(signal.SIGTERM, interrupt)
            try:
                while proc.poll() is None:
                    state = sample()
                    try:
                        children = psutil.Process(proc.pid).children(recursive=True)
                    except psutil.NoSuchProcess:
                        children = []
                    pids = [proc.pid, *(c.pid for c in children)]
                    values = dict(rss=sum(rss(p) or 0 for p in pids),
                                  footprint=sum(physical(p) or 0 for p in pids))
                    duration = time.monotonic() - started
                    put(elapsed=round(duration, 2), processes=len(pids), **state, **values)
                    cause = blocked(state)
                    if duration >= args.seconds:
                        cause = "timeout"
                    if any(v and v > args.mib for v in values.values()):
                        cause = "memory"
                    if cause:
                        put(stopped=cause)
                        print("Guard stopped:", cause, file=sys.stderr)
                        return 124
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                signal.signal(signal.SIGTERM, previous)
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=8)
                    except ProcessLookupError:
                        pass
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                put(exit=proc.returncode, power=power(), **sample())
            return proc.returncode


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seconds", type=int, default=1800)
    cli.add_argument("--mib", type=int, default=8192)
    cli.add_argument("cmd", nargs=argparse.REMAINDER)
    opts = cli.parse_args()
    if not opts.cmd:
        print(probe()())
    elif not opts.out or min(opts.seconds, opts.mib) < 1:
        cli.error("provide a fresh --out and positive budgets")
    else:
        sys.exit(run(opts))

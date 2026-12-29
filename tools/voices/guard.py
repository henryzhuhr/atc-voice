"""Bound one local Mac experiment, including all subprocesses in its session."""
import argparse
import ctypes as C
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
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


def gpu_busy():
    """Read Apple GPU utilization. Never treat missing telemetry as idle."""
    raw = subprocess.check_output(
        ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-w", "0"],
        timeout=2,
    )
    values = re.findall(rb'"Device Utilization %"\s*=\s*(\d+)(?=[,}\s]|$)', raw)
    utilization = max(map(int, values), default=-1)
    if not 0 <= utilization <= 100:
        raise OSError("Missing or invalid Apple GPU utilization")
    return utilization


def power():
    return subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True, timeout=2).strip()


class StrictProbe:
    """Use the same resource checks on admission and throughout a run."""

    def __init__(self, base):
        self.base = base
        self.swap = psutil.swap_memory().sout
        self.high_gpu = 0
        psutil.cpu_percent()  # Discard psutil's first, meaningless measurement.
        self.cpu_time = time.monotonic()
        self.busy = None

    @property
    def delay(self):
        return 0.2 if self.high_gpu else 1.0

    def __call__(self):
        row = self.base()
        if row["plugged"] is None:
            # A desktop Mac has no internal battery.
            row["plugged"] = "AC Power" in power().partition("\n")[0]
        now = time.monotonic()
        if self.busy is None or now - self.cpu_time >= .75:
            self.busy = psutil.cpu_percent()
            self.cpu_time = now
        gpu = gpu_busy()
        self.high_gpu = self.high_gpu + 1 if gpu >= 75 else 0
        row.update(gpu=gpu, gpu_high_samples=self.high_gpu, busy=self.busy,
                   swapout_delta_mib=(psutil.swap_memory().sout - self.swap) / 2**20)
        return row


def strict_blocked(state):
    if reason := blocked(state):
        return reason
    if state["thermal"] != 0:
        return "thermal_limit"
    if not state["plugged"] or state["low_power"]:
        return "ac_power"
    if state["swapout_delta_mib"] >= 2:
        return "new_swap"
    if state["load1"] > 8:
        return "high_system_load"
    if state["busy"] >= 60:
        return "high_cpu"
    if state["gpu_high_samples"] >= 5:  # Initial reading plus four rechecks.
        return "high_gpu"


def preflight(sample, put):
    streak = 0
    for _ in range(20):
        time.sleep(sample.delay)
        state = sample()
        put(phase="preflight", **state)
        if reason := strict_blocked(state):
            return reason
        if state["busy"] < 35 and state["gpu"] < 30 and state["load1"] <= 6:
            streak += 1
            if streak == 3:
                return None
        else:
            streak = 0
    return "launch_load"


SENSOR_ERRORS = (OSError, RuntimeError, psutil.Error, subprocess.SubprocessError)


def run(args):
    strict = getattr(args, "strict", False)
    limit = min(args.mib, 4096) if strict else args.mib
    cmd = (["/usr/sbin/taskpolicy", "-b", "/usr/bin/nice", "-n", "15", *args.cmd]
           if strict else args.cmd)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rss, physical = rss_reader(), footprint_reader()
    with out.open("x") as stream:
        def put(**data):
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")
            stream.flush()
        try:
            base = probe()
            first = base()
            put(command=cmd, power=power(), seconds=args.seconds, mib=limit, strict=strict, **first)
            sample = StrictProbe(base) if strict else base
            cause = blocked(first)
            if strict and not cause:
                cause = preflight(sample, put)
        except SENSOR_ERRORS as exc:
            put(stopped="sensor_error", error=str(exc))
            print("Guard sensor unavailable:", exc, file=sys.stderr)
            return 125
        if cause:
            put(stopped=cause)
            print("Guard deferred:", cause, file=sys.stderr)
            return 125
        started = time.monotonic()
        with subprocess.Popen(cmd, start_new_session=True) as proc:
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
                    readings = [(rss(p), physical(p)) for p in pids]
                    if strict and any(None in pair for pair in readings):
                        if proc.poll() is not None:
                            break
                        for pid, pair in zip(pids, readings):
                            if None in pair and psutil.pid_exists(pid):
                                raise OSError(f"No memory reading for live process {pid}")
                    values = dict(rss=sum(r or 0 for r, _ in readings),
                                  footprint=sum(f or 0 for _, f in readings))
                    duration = time.monotonic() - started
                    put(elapsed=round(duration, 2), processes=len(pids), **state, **values)
                    cause = strict_blocked(state) if strict else blocked(state)
                    if duration >= args.seconds:
                        cause = "timeout"
                    if any(v > limit for v in values.values()):
                        cause = "memory"
                    if cause:
                        put(stopped=cause)
                        print("Guard stopped:", cause, file=sys.stderr)
                        return 124
                    try:
                        proc.wait(timeout=min(sample.delay if strict else 2, args.seconds - duration))
                    except subprocess.TimeoutExpired:
                        pass
            except SENSOR_ERRORS as exc:
                put(stopped="sensor_error", error=str(exc))
                print("Guard sensor unavailable:", exc, file=sys.stderr)
                return 124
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
                try:
                    put(exit=proc.returncode, power=power(), **base())
                except SENSOR_ERRORS as exc:
                    put(exit=proc.returncode, error=str(exc))
            return proc.returncode


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--strict", action="store_true",
                     help="require AC and stable idle readings, monitor CPU/GPU/swap, "
                          "cap RSS and footprint at 4096 MiB and run at low priority")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seconds", type=int, default=1800)
    cli.add_argument("--mib", type=int, default=8192)
    cli.add_argument("cmd", nargs=argparse.REMAINDER)
    opts = cli.parse_args()
    if opts.cmd[:1] == ["--"]:
        opts.cmd = opts.cmd[1:]
    if not opts.cmd and opts.strict:
        try:
            reason = preflight(StrictProbe(probe()), lambda **row: print(json.dumps(row)))
        except SENSOR_ERRORS as exc:
            print("Guard sensor unavailable:", exc, file=sys.stderr)
            sys.exit(125)
        if reason:
            print("Guard deferred:", reason, file=sys.stderr)
            sys.exit(125)
    elif not opts.cmd:
        print(probe()())
    elif not opts.out or min(opts.seconds, opts.mib) < 1:
        cli.error("provide a fresh --out and positive budgets")
    else:
        sys.exit(run(opts))

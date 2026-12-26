"""Synthetic tests, no Metal device, Swift build or model required."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from run import comparison, intervals, summarize


class OverlapTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def write_frames(self):
        # One tick = 10 ms. Tick 2 is missed during a sentence, tick 4 in the gap.
        summary = {"target_fps": 100, "expected_frames": 8, "frames": 6,
                   "timestamps": {"measurement_start_ticks": 0, "measurement_end_ticks": 1920000,
                                  "tick_period_ticks": 240000},
                   "system": {"mach_timebase_numer": 125, "mach_timebase_denom": 3}}
        with (self.out / "frames.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow("frame_index tick_index start_ticks end_ticks memory_ticks "
                            "gpu_ms interval_ms allocated_bytes rss_bytes footprint_bytes".split())
            for index, tick in enumerate([0, 1, 3, 5, 6, 7]):
                start = tick * 240000
                end = start + (300000 if tick in (1, 3) else 120000)
                writer.writerow([index, tick, start, end, end + 1, tick + 1,
                                 20 if tick in (3, 5) else 10, 100, 101 + tick, 102])
        return summary

    def test_partial_frames_and_gaps(self):
        summary = self.write_frames()
        result = summarize(self.out, summary, [(10000000, 35000000), (50000000, 70000000)])
        self.assertEqual(result["expected_ticks"], 5)
        self.assertEqual(result["dropped_frames"], 1)
        self.assertEqual(result["gpu_ms"]["count"], 3)
        self.assertEqual(result["gpu_ms"]["p50_ms"], 6)
        self.assertEqual(result["interval_ms"]["count"], 2)
        self.assertEqual(result["long_interval_frames"], 1)
        self.assertEqual(result["overlapping_interval_ms"]["count"], 4)
        self.assertEqual(result["overlapping_long_interval_frames"], 2)
        self.assertEqual(result["render_memory"]["rss_bytes"], {"count": 3, "p50": 106, "max": 107})
        self.assertEqual(result["frames_started"], 4)
        self.assertAlmostEqual(result["actual_fps"], 4 / 0.045)
        tiny = summarize(self.out, summary, [(1000000, 3000000)])
        self.assertIsNone(tiny["gpu_ms"]["p99_ms"])
        self.assertIsNone(tiny["drop_fraction"])
        self.assertIsNone(tiny["actual_fps"])
        with self.assertRaises(ValueError):
            summarize(self.out, summary, [(1, 81000000)])

    def test_interval_spanning_sentences_counts_once(self):
        summary = self.write_frames()
        # Only [10, 30) ms overlaps. The neighboring intervals just touch a boundary.
        result = summarize(self.out, summary, [(10_000_000, 12_000_000),
                                               (18_000_000, 20_000_000),
                                               (21_000_000, 30_000_000)])
        self.assertEqual(result["interval_ms"]["count"], 0)
        self.assertEqual(result["overlapping_interval_ms"]["count"], 1)
        self.assertEqual(result["overlapping_interval_ms"]["p95_ms"], 20)
        self.assertEqual(result["overlapping_interval_ms"]["p99_ms"], 20)
        self.assertEqual(result["overlapping_long_interval_frames"], 1)
        # No later frame starts after 70 ms. Do not invent a closing interval.
        tail = summarize(self.out, summary, [(70_000_000, 80_000_000)])
        self.assertEqual(tail["overlapping_interval_ms"]["count"], 0)
        self.assertIsNone(tail["overlapping_interval_ms"]["p99_ms"])

    def test_overlapping_interval_comparison(self):
        summary = self.write_frames()
        summary.update(label="baseline", requested_warmup_s=0, scene_version="test", params={},
                       config={"sha256": "test"}, device={"registry_id": 1},
                       build={"build_configuration": "test"})
        (self.out / "summary.json").write_text(json.dumps(summary))
        # No frame starts in this window. The entire 10 ms interval still counts.
        result = summarize(self.out, summary, [(1_000_000, 3_000_000)])
        compared = comparison(self.out, summary, result)
        baseline = compared["baseline"]
        self.assertEqual(baseline["overlapping_interval_ms"], baseline["interval_ms"])
        self.assertEqual(baseline["overlapping_interval_ms"]["count"], 5)
        delta = compared["loaded_minus_baseline"]
        self.assertIsNone(delta["interval_ms"]["p95_ms"])
        self.assertEqual(delta["overlapping_interval_ms"]["count"], -4)
        self.assertEqual(delta["overlapping_interval_ms"]["p95_ms"], -10)
        self.assertEqual(delta["overlapping_interval_ms"]["p99_ms"], -10)
        self.assertEqual(delta["overlapping_long_interval_frames"], -2)

    def test_voice_timing(self):
        csv_path = self.out / "sentences.csv"
        csv_path.write_text("phase,start_uptime_ns,end_uptime_ns,status,peak_rss_mb\n"
                            "warmup,10,20,ok,200\nformal,40,60,ok,100\nformal,70,88,error,\n")
        record = {"start_uptime_ns": 1, "end_uptime_ns": 100}
        windows, info = intervals(csv_path, record)
        self.assertEqual(windows, [(40, 60), (70, 88)])
        self.assertEqual(info["failed"], 1)
        self.assertEqual(info["voice_peak_rss_mb"]["max"], 100)
        record["end_uptime_ns"] = 80
        with self.assertRaises(ValueError):
            intervals(csv_path, record)

    def test_driver(self):
        cfg = self.out / "config.json"
        cfg.write_text("{}")
        probe = self.out / "probe"
        probe.write_text(f"#!{sys.executable}\n" + FAKE_PROBE)
        probe.chmod(0o700)

        def run(name, *args, expected=0):
            out = self.out / name
            result = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).with_name("run.py")), "--config", cfg,
                 "--out", out, "--probe", probe, "--warmup", "0", "--duration", "0.1", *args],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, expected, result.stderr)
            return out

        base = run("base")
        voice = self.out / "sentences.csv"
        loaded = run("loaded", "--baseline", base, "--sentences", voice, "--", sys.executable,
                     "-c", FAKE_VOICE, voice)
        data = json.loads((loaded / "overlap.json").read_text())
        self.assertEqual(data["attempts"], 1)
        self.assertEqual(data["loaded_minus_baseline"]["gpu_ms"]["p95_ms"], 0)
        self.assertGreater(data["baseline"]["duration_s"], data["duration_s"])
        failure = run("failure", "--", sys.executable, "-c", "raise SystemExit(7)", expected=7)
        pid_path = self.out / "worker.pid"
        timeout = run("timeout", "--timeout", "0.3", "--", sys.executable, "-c",
                      "import subprocess, sys, time; from pathlib import Path; "
                      "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']); "
                      "Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(5)",
                      pid_path, expected=124)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid_path.read_text()), 0)
        for folder in (failure, timeout):
            self.assertTrue((folder / "stop").exists())
            self.assertEqual(json.loads((folder / "run.json").read_text())["probe_returncode"], 0)
            self.assertTrue((folder / "frames.csv").is_file())


FAKE_PROBE = r"""
import hashlib, json, sys, time
from pathlib import Path
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
out = Path(args["--out"])
start = time.monotonic_ns()
frames = 0
with (out / "frames.csv").open("w") as stream:
    print("frame_index,tick_index,start_ticks,end_ticks,memory_ticks,gpu_ms,interval_ms,allocated_bytes,rss_bytes,footprint_bytes", file=stream)
    while not Path(args["--stop-file"]).exists() and (time.monotonic_ns()-start)/1e9 < float(args["--duration"]):
        now = time.monotonic_ns()
        print(frames, frames, now, now+1, now+2, 1, 5, 1, 2, 3, sep=",", file=stream, flush=True)
        frames += 1
        time.sleep(0.005)
data = dict(target_fps=200, requested_warmup_s=0, scene_version="test", params={},
            label=args["--label"], frames=frames, expected_frames=frames,
            build=dict(build_configuration="test"), device=dict(registry_id=1),
            system=dict(mach_timebase_numer=1, mach_timebase_denom=1),
            timestamps=dict(measurement_start_ticks=start, tick_period_ticks=5000000,
                            measurement_end_ticks=time.monotonic_ns()),
            config=dict(sha256=hashlib.sha256(Path(args["--config"]).read_bytes()).hexdigest()))
(out / "summary.json").write_text(json.dumps(data))
"""

FAKE_VOICE = r"""
import sys, time
a = time.monotonic_ns()
time.sleep(0.01)
b = time.monotonic_ns()
time.sleep(0.03)
c = time.monotonic_ns()
with open(sys.argv[1], "w") as stream:
    print("phase,status,start_uptime_ns,end_uptime_ns", file=stream)
    print(f"warmup,ok,{a},{b}\nformal,ok,{b},{c}", file=stream)
"""


if __name__ == "__main__":
    unittest.main()

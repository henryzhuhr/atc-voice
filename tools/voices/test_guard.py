"""Exercise the Mac guard with simulated readings and no real hardware load."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch
import json

import guard


def nominal(**overrides):
    row = dict(thermal=0, pressure=1, low_power=False, plugged=True,
               battery=80, disk_gib=32, load1=1)
    return {**row, **overrides}


class AdmissionTests(TestCase):
    def test_strict_thresholds(self):
        state = nominal(busy=12, gpu_high_samples=0, swapout_delta_mib=0)
        self.assertIsNone(guard.strict_blocked(state))
        for field, value, reason in [
            ("thermal", 1, "thermal_limit"), ("pressure", 2, "pressure"),
            ("disk_gib", 7, "disk"), ("plugged", False, "ac_power"),
            ("low_power", True, "ac_power"), ("busy", 60, "high_cpu"),
            ("load1", 8.01, "high_system_load"), ("swapout_delta_mib", 2, "new_swap"),
            ("gpu_high_samples", 5, "high_gpu"),
        ]:
            with self.subTest(field=field):
                self.assertEqual(guard.strict_blocked({**state, field: value}), reason)
        self.assertIsNone(guard.blocked(nominal(thermal=1)))

    @patch.object(guard.subprocess, "check_output")
    def test_gpu_sensor(self, read):
        read.return_value = b'{"Device Utilization %"=0, "Device Utilization %" = 76}'
        self.assertEqual(guard.gpu_busy(), 76)
        for bad in (b'', b'"Device Utilization %"=105', b'"Device Utilization %"=3bad'):
            read.return_value = bad
            with self.assertRaises(OSError):
                guard.gpu_busy()

    def test_three_successive_idle_samples(self):
        steady = nominal(busy=34.9, gpu_high_samples=0, gpu=29, load1=6, swapout_delta_mib=0)
        for field, value in [("busy", 35), ("gpu", 30), ("load1", 6.1)]:
            with self.subTest(field=field), patch.object(guard.time, "sleep"):
                sample = Mock(delay=1, side_effect=[steady, steady, {**steady, field: value},
                                                    steady, steady, steady])
                self.assertIsNone(guard.preflight(sample, Mock()))
                self.assertEqual(sample.call_count, 6)
                sample = Mock(delay=1, return_value={**steady, field: value})
                self.assertEqual(guard.preflight(sample, Mock()), "launch_load")
                self.assertEqual(sample.call_count, 20)

    def test_swap_delta_and_desktop_ac(self):
        with (patch.object(guard.psutil, "swap_memory", side_effect=[Namespace(sout=i << 20)
                                                                   for i in (40, 41, 42)]),
              patch.object(guard.psutil, "cpu_percent", return_value=10),
              patch.object(guard, "gpu_busy", return_value=10),
              patch.object(guard, "power", return_value="Now drawing from 'AC Power'")):
            sample = guard.StrictProbe(lambda: nominal(plugged=None, battery=None))
            self.assertIsNone(guard.strict_blocked(sample()))
            self.assertEqual(guard.strict_blocked(sample()), "new_swap")

    def test_gpu_rechecks_and_spike_reset(self):
        with (patch.object(guard.psutil, "swap_memory", return_value=Namespace(sout=0)),
              patch.object(guard.psutil, "cpu_percent", return_value=10),
              patch.object(guard, "gpu_busy", side_effect=[75] * 4 + [20] + [90] * 5),
              patch.object(guard.time, "sleep") as sleep):
            sample = guard.StrictProbe(nominal)
            self.assertEqual(guard.preflight(sample, Mock()), "high_gpu")
            self.assertEqual(sleep.call_args_list, ([call(1.)] + [call(.2)] * 4) * 2)


class RunTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.opts = Namespace(cmd=["example"], seconds=60, mib=8192, strict=True,
                              out=Path(folder) / "trial.jsonl")

        def mock(obj, name, **kwargs):
            return self.enterContext(patch.object(obj, name, **kwargs))

        mock(guard, "probe", return_value=nominal)
        mock(guard, "power", return_value="AC Power")
        mock(guard, "rss_reader", return_value=lambda pid: 64)
        mock(guard, "footprint_reader", return_value=lambda pid: 128)
        mock(guard.psutil, "cpu_percent", return_value=12)
        mock(guard.psutil, "swap_memory", return_value=Namespace(sout=0))
        mock(guard.psutil, "Process").return_value.children.return_value = []
        mock(guard.time, "sleep")
        mock(guard.signal, "signal")
        self.kill = mock(guard.os, "killpg")
        self.gpu = mock(guard, "gpu_busy", return_value=20)
        self.start = mock(guard.subprocess, "Popen")
        self.proc = self.start.return_value.__enter__.return_value
        self.proc.pid = 42
        self.proc.poll.return_value = None
        self.proc.returncode = -15

    def log(self):
        return [json.loads(line) for line in self.opts.out.read_text().splitlines()]

    def test_gpu_monitor_failure_refuses_launch(self):
        self.gpu.side_effect = OSError("invalid reading")
        self.assertEqual(guard.run(self.opts), 125)
        self.start.assert_not_called()
        self.assertEqual(self.log()[-1]["stopped"], "sensor_error")

    def test_guard_runs_low_priority_and_stops_group(self):
        self.gpu.side_effect = [20] * 3 + [80] * 5
        self.assertEqual(guard.run(self.opts), 124)
        self.start.assert_called_once_with(
            ["/usr/sbin/taskpolicy", "-b", "/usr/bin/nice", "-n", "15", "example"],
            start_new_session=True)
        self.kill.assert_called_once_with(42, guard.signal.SIGTERM)
        self.assertEqual(self.log()[-2]["stopped"], "high_gpu")
        self.assertEqual(self.log()[0]["mib"], 4096)

    def test_memory_counts_children(self):
        guard.psutil.Process.return_value.children.return_value = [Namespace(pid=43)]
        guard.footprint_reader.return_value = lambda pid: 2049
        self.assertEqual(guard.run(self.opts), 124)
        self.assertEqual(self.log()[-2]["stopped"], "memory")
        self.assertEqual(self.log()[-3]["footprint"], 4098)

    def test_monitor_failure_stops_process(self):
        self.gpu.side_effect = [0, 0, 0, OSError("missing GPU counter")]
        self.assertEqual(guard.run(self.opts), 124)
        self.assertEqual(self.log()[-2]["stopped"], "sensor_error")
        self.kill.assert_called_once_with(42, guard.signal.SIGTERM)

    def test_missing_process_memory_fails_closed(self):
        guard.footprint_reader.return_value = lambda pid: None
        with patch.object(guard.psutil, "pid_exists", return_value=True):
            self.assertEqual(guard.run(self.opts), 124)
        self.assertEqual(self.log()[-2]["stopped"], "sensor_error")

    def test_missing_memory_after_normal_exit(self):
        self.proc.poll.side_effect = [None, 0, 0]
        self.proc.returncode = 0
        guard.rss_reader.return_value = lambda pid: None
        self.assertEqual(guard.run(self.opts), 0)
        self.assertEqual(self.log()[-1]["exit"], 0)
        self.kill.assert_not_called()

    def test_legacy_args_unchanged(self):
        del self.opts.strict
        self.proc.poll.return_value = self.proc.returncode = 0
        self.assertEqual(guard.run(self.opts), 0)
        self.start.assert_called_once_with(["example"], start_new_session=True)
        self.assertEqual(self.log()[0]["mib"], 8192)
        self.gpu.assert_not_called()
        self.kill.assert_not_called()

"""Exercise the child memory guards without running a model or a render probe."""

import ctypes
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import compare
import watch


class WatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)

    def test_darwin_layout_and_failed_read_does_not_reuse_sample(self):
        self.assertEqual(ctypes.sizeof(watch.RusageInfoV0), 96)
        self.assertEqual(watch.RusageInfoV0.ri_phys_footprint.offset, 72)

        def sample(pid, flavor, buffer):
            self.assertEqual(flavor, 0)
            if pid != 42:
                return -1
            ctypes.cast(buffer, ctypes.POINTER(ctypes.c_uint64))[9] = 3 * 1024**2 // 2
            return 0

        with patch.object(watch.sys, "platform", "darwin"), patch.object(
            ctypes, "CDLL"
        ) as library:
            library.return_value.proc_pid_rusage.side_effect = sample
            read = watch.footprint_reader()
            self.assertEqual(read(42), 1.5)
            self.assertIsNone(read(43))

    def test_non_darwin_does_not_load_libproc(self):
        with patch.object(watch.sys, "platform", "linux"), patch.object(
            ctypes, "CDLL"
        ) as library:
            self.assertIsNone(watch.footprint_reader()(42))
            library.assert_not_called()

    def monitor(self, readings, rss=10, **kwargs):
        read = Mock(side_effect=readings)
        with (
            patch.object(watch, "footprint_reader", return_value=read),
            patch.object(watch, "rss_reader", return_value=lambda pid: rss),
            patch.object(watch.subprocess, "Popen") as popen,
        ):
            proc = popen.return_value.__enter__.return_value
            proc.pid = 42
            proc.poll.side_effect = lambda: 0 if proc.wait.call_count >= len(readings) else None
            proc.returncode = 0
            code = watch.run(["bench"], self.out, 10, 10, 20, 100, **kwargs)
            self.assertEqual(proc.terminate.called, code == 124)
        self.assertEqual(read.call_args_list, [call(42)] * len(readings))
        info = json.loads((self.out / "watch.json").read_text())
        return code, info

    def test_footprint_limit_is_independent_of_rss(self):
        code, info = self.monitor([50, 50.5], max_footprint_mib=50)
        self.assertEqual(code, 124)
        self.assertEqual(info["stopped_by"], "footprint_limit")
        self.assertEqual(info["sampled_peak_mib"], 10)
        self.assertEqual(info["footprint_limit_mib"], 50)
        self.assertEqual(info["sampled_peak_footprint_mib"], 50.5)

    def test_peak_survives_missing_and_lower_samples(self):
        code, info = self.monitor([8192, None, 40])
        self.assertEqual(code, 0)
        self.assertEqual(info["footprint_limit_mib"], 8192)
        self.assertEqual(info["sampled_peak_footprint_mib"], 8192)
        self.assertEqual(info["footprint_samples"], 2)

    def test_missing_footprint_does_not_disable_rss(self):
        code, info = self.monitor([None], rss=101)
        self.assertEqual(code, 124)
        self.assertEqual(info["stopped_by"], "rss_limit")
        self.assertIsNone(info["sampled_peak_footprint_mib"])
        self.assertEqual(info["footprint_samples"], 0)

    def test_legacy_watch_command(self):
        with patch.object(watch, "run") as run:
            watch.main([str(self.out), "1", "2", "3", "4", "bench", "--config", "cfg"])
            run.assert_called_once_with(
                ["bench", "--config", "cfg"], self.out, 1, 2, 3, 4, max_footprint_mib=8192
            )

    def test_compare_passes_limit_through_render_wrapper(self):
        corpus = self.out / "corpus.json"
        corpus.write_text('{"entries":[{"id":"Z1"}]}')
        argv = ["qwen3", "trial", "--root", str(self.out), "--corpus", str(corpus),
                "--ids", "Z1", "--baseline", "base", "--max-footprint-mib", "1234"]
        with (
            patch.object(compare.subprocess, "run") as render,
            patch.object(Path, "read_bytes", return_value=b"fixture"),
            patch.object(watch, "run") as run,
        ):
            render.return_value.returncode = 124
            self.assertEqual(compare.run(compare.parse_args(argv), argv), 1)
            command = render.call_args.args[0]
            watch.main(command[command.index("tools/bench/watch.py") + 1:])
            self.assertEqual(run.call_args.kwargs["max_footprint_mib"], 1234)
            self.assertEqual(run.call_args.args[0][0], ".build/release/voice-bench-coreai")
        with self.assertRaises(SystemExit):
            compare.parse_args(["qwen3", "invalid", "--max-footprint-mib", "0"])


if __name__ == "__main__":
    unittest.main()

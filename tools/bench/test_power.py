import unittest

from power import summarize, window


class PowerTests(unittest.TestCase):
    samples = [{"uptime_ns": i * 1000000000, "chip_power": watts, "ane_power": 0.0}
               for i, watts in enumerate((100, 1.5, 3, 6, 2))]

    def test_weighted_clipped_and_missing(self):
        result = window(self.samples, 1500000000, 3000000000)
        self.assertEqual(result["mean_w"], {"chip_power": 5, "ane_power": 0})
        self.assertEqual(result["intervals"], 2)
        self.assertEqual(window(self.samples, -1, 3000000000)["mean_w"], {})
        partial = self.samples.copy()
        partial[2] = dict(partial[2], chip_power=None)
        self.assertNotIn("chip_power", window(partial, 1000000000, 3000000000)["mean_w"])
        with self.assertRaises(ValueError):
            window(self.samples[::-1], 0, 100)

    def test_exclude_startup_and_failure(self):
        timings = dict(before=(0, 1000000000), after=(3000000000, 4000000000))
        rows = [dict(phase="warmup"), dict(phase="screen", status="ok", samples="48000",
                sample_rate="24000", start_uptime_ns=1000000000, end_uptime_ns=3000000000)]
        self.assertEqual(summarize(self.samples, timings, rows, True)["chip_j_per_audio_s"], 4.5)
        self.assertNotIn("work", summarize(self.samples, timings, rows, False))
        rows[-1]["status"] = "timeout"
        self.assertNotIn("work", summarize(self.samples, timings, rows, True))


if __name__ == "__main__":
    unittest.main()

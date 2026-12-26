"""Check gap cuts on synthetic PCM. No donated audio is needed for tests."""
from array import array
from pathlib import Path
import tempfile
import unittest

from prepare_reference import RATE, WINDOWS, prepare, shorten


class ReferenceTests(unittest.TestCase):
    def test_cuts_and_joins(self):
        samples = array("h", [0]) * (RATE * 4860 // 1000)
        for value, (start, end) in zip((4000, -4000, 1234), WINDOWS):
            samples[start * 24 : end * 24] = array("h", [value]) * ((end - start) * 24)
        short = shorten(samples)
        self.assertEqual(len(short), 3060 * 24)
        self.assertEqual(short[0], 4000)
        self.assertEqual(short[-1], 1234)
        self.assertEqual(short[930 * 24], 4000)
        self.assertEqual(short[940 * 24 - 1], -4000)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(short, short[1:])), 34)

    def test_no_other_input(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source.wav"
            out = Path(root) / "out.wav"
            source.write_bytes(b"unverified")
            with self.assertRaisesRegex(ValueError, "documented"):
                prepare(source, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()

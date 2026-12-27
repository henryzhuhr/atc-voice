"""Small offline checks for voice mixing and lookup. No model files required."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from assets import read_table, save_table
from blend import interpolate
from native import expand, sha


class VoiceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.a, self.b = rng.standard_normal((2, 510, 256), dtype=np.float32)

    def test_both_ends(self):
        for width in (128, 256):
            np.testing.assert_array_equal(interpolate(self.a, self.b, 0, width), self.a)
            endpoint = interpolate(self.a, self.b, 1, width)
            np.testing.assert_array_equal(endpoint[:, :width], self.b[:, :width])
            np.testing.assert_array_equal(endpoint[:, width:], self.a[:, width:])
            middle = interpolate(self.a, self.b, .5, width)
            np.testing.assert_array_equal(middle[:, :width], ((self.a + self.b) / 2)[:, :width])

    def test_reject_bad_input(self):
        for alpha, width in ((.3, 128), (-1, 256), (1, 64)):
            with self.assertRaises(ValueError):
                interpolate(self.a, self.b, alpha, width)
        for invalid in (self.b[1:], self.b.astype(np.float64), self.b * np.nan):
            with self.assertRaises(ValueError):
                interpolate(self.a, invalid, .5, 256)
        for invalid in (self.b[0, :-1], np.full(256, np.inf, np.float32)):
            with self.assertRaises(ValueError):
                expand(self.a, "delta", invalid)

    def test_vector_types(self):
        before = sha(self.a)
        np.testing.assert_array_equal(expand(self.a, "shared", self.b[0]), np.tile(self.b[0], (510, 1)))
        np.testing.assert_array_equal(expand(self.a, "delta", self.b[1]), self.a + self.b[1])
        out = expand(self.a, "acoustic", self.b[2, :128])
        np.testing.assert_array_equal(out[:, 128:], self.a[:, 128:])
        np.testing.assert_array_equal(out[:, :128], self.a[:, :128] + self.b[2, :128])
        self.assertEqual(sha(self.a), before)

    def test_round_trip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "voices").mkdir()
            info = save_table(root, "test", self.a)
            self.assertEqual(info["sha256"], hashlib.sha256(self.a.tobytes()).hexdigest())
            self.assertEqual(len(list(root.rglob("*.*"))), 1)
            self.assertFalse((root / "kokoro_voices").exists())
            with self.assertRaises(ValueError):
                save_table(root, "test", self.b)
            with self.assertRaises(ValueError):
                save_table(root, "../test", self.b)
            np.testing.assert_array_equal(read_table(root, "test"), self.a)


if __name__ == "__main__":
    unittest.main()

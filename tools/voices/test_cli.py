"""Check CLI routing without launching Swift, model downloads or inference."""
from contextlib import redirect_stderr
import io
import unittest
from unittest.mock import patch

from atc_voice import main


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.run = self.enterContext(patch("atc_voice.subprocess.run"))
        self.run.return_value.returncode = 0

    def invoke(self, args):
        code = main(args.split())
        self.assertEqual(code, self.run.return_value.returncode)
        return self.run.call_args.args[0]

    def test_protected_tasks(self):
        self.run.return_value.returncode = 125
        for task in ("models download", "models convert", "demo", "benchmark", "build",
                     "corpus", "controls", "train --controls base", "coreai"):
            with self.subTest(task=task):
                cmd = self.invoke(task)
                self.assertIn("--strict", cmd)
                self.assertIn("4096", cmd)
                self.assertEqual(self.run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")

    def test_verify(self):
        cmd = self.invoke("models verify --model qwen")
        self.assertNotIn("--strict", cmd)
        self.assertEqual(cmd[-3:], ("verify", "--model", "qwen"))

    def test_train(self):
        cmd = self.invoke("train --device mps --controls base --run new --resume old "
                          "--check-replay checkpoint --steps 100")
        self.assertEqual(cmd[-13:], ("new", "zf_099", "acoustic", "--device", "mps",
                                     "--controls", "base", "--steps", "100", "--resume",
                                     "old", "--check-replay", "checkpoint"))

    def test_invalid_args(self):
        for args in ("train", "train --controls base --check-replay old", "models verify --model other"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(args.split())
        self.run.assert_not_called()

    def test_setup_failure_stops_resolution(self):
        self.run.return_value.returncode = 1
        self.invoke("setup")
        self.run.assert_called_once()

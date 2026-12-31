"""CPU-only replay tests using a four-value loss. Never read or load model assets."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import adapt
from fit_state import FIELDS, arrays, check_replay


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "adapt"
        (self.runs / "baseline").mkdir(parents=True)
        (self.runs / "baseline/controls.json").write_text('{"order": ["base"]}')
        self.table = np.zeros((510, 256), dtype=np.float32)
        self.rng = np.random.default_rng(3)
        self.table[:, :4] = self.rng.uniform(size=(510, 4))

    def run_fit(self, label, steps, resume=None, replay=None, interrupt=None, mode="acoustic",
                seed=20261227):
        out = self.runs / label
        out.mkdir()
        exp = object.__new__(adapt.Experiment)
        exp.device, exp.manifest = "cpu", {}
        exp.dev_tokens, exp.val = [[0]], [torch.zeros(1)]
        exp.audit = dict
        exp.spec = lambda x: x
        exp.score = lambda _: {"zh": 1., "en": 1., "mean": 1.}
        data = {str(i): ([i], torch.arange(i, i+4, dtype=torch.float32),
                         torch.ones(1), torch.zeros(1)) for i in range(3)}
        exp.training_set = lambda *args: (data, {"Z": 6., "E": 5.})
        calls = 0

        def fake_net(tokens, style, alignment):
            nonlocal calls
            calls += 1
            if calls == interrupt:
                raise InterruptedError
            return style[:4].sin(), None, style[:1]

        def resolve(root, voice, manifest):
            if voice == "base":
                return self.table
            return adapt.expand(self.table, mode, np.load(out / "vector.npy", allow_pickle=False))

        exp.net = fake_net
        with (patch.object(adapt, "RESULTS", self.root), patch.object(adapt, "resolve", resolve),
              contextlib.redirect_stdout(io.StringIO())):
            exp.train(out, "baseline", mode, 10, "ZE", seed, steps, resume, replay)
        return out

    def test_resume_all_modes_and_seeds(self):
        for mode in ("acoustic", "shared", "delta"):
            for seed in adapt.SEEDS:
                with self.subTest(mode=mode, seed=seed):
                    name = f"{mode}_{seed}"
                    first = self.run_fit(name, 50, mode=mode, seed=seed)
                    full = self.run_fit(name+"_full", 100, mode=mode, seed=seed)
                    resumed = self.run_fit(name+"_resume", 100, first.name, full.name,
                                           mode=mode, seed=seed)
                    self.assertEqual((full / "training.jsonl").read_bytes(),
                                     (resumed / "training.jsonl").read_bytes())
                    with (np.load(full / "progress_100.npz") as a,
                          np.load(resumed / "progress_100.npz") as b):
                        for key in (*FIELDS, "best_vector"):
                            np.testing.assert_array_equal(a[key], b[key])

    def test_exact_mid_epoch_resume_and_early_stop(self):
        full = self.run_fit("full", 200)
        with self.assertRaises(InterruptedError):
            self.run_fit("interrupted", 200, interrupt=64)
        old = self.runs / "interrupted"
        self.assertEqual(json.loads((old / "progress.json").read_bytes())["step"], 60)
        # A partial log record after the snapshot is ignored.
        with (old / "training.jsonl").open("ab") as log:
            log.write(b'{"step":64')
        resumed = self.run_fit("resumed", 200, "interrupted", "full")
        self.assertEqual((full / "training.jsonl").read_bytes(), (resumed / "training.jsonl").read_bytes())
        self.assertEqual(json.loads((resumed / "result.json").read_bytes())["steps"], 150)
        self.assertEqual(json.loads((resumed / "replay.json").read_bytes())["max_diff"],
                         dict.fromkeys(FIELDS, 0.))
        for k in (*FIELDS, "best_vector"):
            with (np.load(full / "progress_150.npz") as a, np.load(resumed / "progress_150.npz") as b):
                np.testing.assert_array_equal(a[k], b[k])
        with self.assertRaisesRegex(ValueError, "early stopping"):
            self.run_fit("past_stop", 200, "resumed")

    def test_mismatching_inputs_or_corrupted_progress_are_rejected(self):
        dest = self.run_fit("fit", 50)
        with self.assertRaisesRegex(ValueError, "current experiment"):
            self.run_fit("wrong_mode", 100, "fit", mode="shared")
        with self.assertRaisesRegex(ValueError, "budget"):
            self.run_fit("wrong_budget", 50, "fit")
        with (dest / "training.jsonl").open("r+b") as stream:
            stream.write(b"X")
        with self.assertRaisesRegex(ValueError, "log mismatch"):
            self.run_fit("badlog", 100, "fit")
        with (dest / "progress_050.npz").open("ab") as stream:
            stream.write(b"X")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.run_fit("badfile", 100, "fit")

    def test_legacy_snapshot_requires_audited_pair(self):
        dest = self.run_fit("original", 50)
        check = self.run_fit("next", 100)
        (dest / "progress.json").unlink()
        with self.assertRaisesRegex(ValueError, "require --check-replay"):
            self.run_fit("missing", 100, "original")
        summary = {}
        for key, run, step in (("last_validated", dest, 50), ("unvalidated_snapshot", check, 60)):
            file = run / f"progress_{step:03d}.npz"
            state = arrays(file, step, 128)
            np.savez(file, step=step, **state)
            summary[key] = dict(step=step, path=str(file.relative_to(self.root)), sha256=adapt.digest(file))
        (self.root / "quality").mkdir()
        (self.root / "quality/resume_guard_summary.json").write_text(json.dumps(summary))
        resumed = self.run_fit("replay", 100, "original", "next")
        self.assertEqual((check / "training.jsonl").read_bytes(), (resumed / "training.jsonl").read_bytes())

    def test_replay_failure(self):
        values = {k: np.zeros(128, dtype=np.float32) for k in FIELDS}
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            check_replay(values, dict(values, exp_avg=values["exp_avg"] + 1))

    def test_mps_limit_without_device(self):
        with (patch.object(torch.backends.mps, "is_available", return_value=True),
              patch.object(torch.mps, "recommended_max_memory", return_value=6300 * 2**20),
              patch.object(torch.mps, "set_per_process_memory_fraction") as cap):
            adapt.configure_mps(3150)
            cap.assert_called_once_with(.5)
            for limit in (0, 3151):
                with self.assertRaises(ValueError):
                    adapt.configure_mps(limit)

    def test_activation_recompute(self):
        class Tiny(torch.nn.Module):
            def forward(self, x, style, mask):
                return torch.sin(style * x) * mask
        layer = Tiny()
        style = torch.tensor([.3, -.7], requires_grad=True)
        x, mask = torch.tensor([.8, .6]), torch.ones(2)
        ref = torch.autograd.grad(layer(x, style, mask).sum(), style)[0]
        graph = SimpleNamespace(generator=SimpleNamespace(noise_res=[], resblocks=[layer]))
        adapt.enable_recompute(graph)
        result = torch.autograd.grad(layer(x, style, mask).sum(), style)[0]
        torch.testing.assert_close(ref, result, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

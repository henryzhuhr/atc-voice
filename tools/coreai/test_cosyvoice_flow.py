"""Lightweight checks, no model checkpoint or Core AI inference required.

Run from the repository root with .local/coreai/.venv/bin/python tools/coreai/test_cosyvoice_flow.py.
"""

import argparse
import asyncio
import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import torch
from torch import nn
from coreai_torch import TorchConverter, get_decomp_table
from hyperpyyaml import resolve_references

from export_cosyvoice import add_optional_chunk_mask, export_chunk_mask
from cosyvoice_flow import (
    FlowEstimatorWrapper, HalfProjection, add_flow_options, apply_precision, check_asset, check_saved_directory,
    asset_info, measure, perturb_future, probe_inputs, read_probe_mel, run_variant, tile_probe_mel,
    variant_config, verify_prior_report,
)


class FlowChecks(unittest.TestCase):
    def test_export_mask(self):
        class Mask(nn.Module):
            def forward(self, x, mask):
                return export_chunk_mask(x, mask, False, False, 0, 25, -1)

        x = torch.zeros(1, 64, 1)
        mask = (torch.arange(64) < 57).view(1, 1, -1)
        expected = add_optional_chunk_mask(x, mask, False, False, 0, 25, -1)
        graph = torch.export.export(Mask(), (x, mask)).module()
        self.assertTrue(torch.equal(graph(x, mask), expected))
        self.assertFalse(expected[0, 24, 25])
        self.assertTrue(expected[0, 25, 49])
        self.assertFalse(expected[0, 62, 57])
        shorter = (torch.arange(64) < 20).view(1, 1, -1)
        self.assertEqual(int(graph(x, shorter).sum()), 64 * 20)

    def test_coreai_lowering(self):
        class Probe(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = HalfProjection(nn.Linear(4, 8))

            def forward(self, x, mask):
                chunk = export_chunk_mask(x, mask, False, False, 0, 25, -1)
                return self.linear(x), chunk.float()

        inputs = (torch.zeros(1, 64, 4), torch.ones(1, 1, 64, dtype=torch.bool))
        graph = torch.export.export(Probe().eval(), inputs).run_decompositions(get_decomp_table())
        ir = TorchConverter().add_exported_program(
            graph, input_names=["x", "mask"], output_names=["projection", "attention"], entrypoint_name="probe"
        ).to_coreai()
        self.assertIsNotNone(ir)

    def test_half_weights_are_confined_to_requested_projections(self):
        for mode, half_count in (("fp32", 0), ("ffn-in-fp16", 40), ("ffn-out-fp16", 36), ("ffn-fp16", 76)):
            block = nn.Module()
            block.ff = nn.Module()
            block.ff.ff = nn.Sequential(nn.Sequential(nn.Linear(4, 8), nn.GELU()), nn.Dropout(), nn.Linear(8, 4))
            block.attn = nn.Linear(4, 4)
            block.norm = nn.LayerNorm(4)
            estimator = nn.Module()
            estimator.transformer_blocks = nn.ModuleList([block])
            model = FlowEstimatorWrapper(estimator)
            self.assertEqual(apply_precision(model, mode), half_count)
            self.assertFalse(model.use_fp16)
            self.assertEqual(block.norm.weight.dtype, torch.float32)
            self.assertEqual(block.attn.weight.dtype, torch.float32)

    def test_masks_and_lookahead(self):
        for stage, key, prefix in (("flow_enc", "tokens", 28), ("flow_est", "x", 50)):
            inputs = probe_inputs(stage, 128)
            changed = perturb_future(inputs)
            self.assertTrue(torch.equal(inputs[key][..., :prefix], changed[key][..., :prefix]))
            self.assertFalse(torch.equal(inputs[key][..., prefix:], changed[key][..., prefix:]))

    def test_error_and_nonfinite(self):
        report = {"checks": {}, "out_dir": ".", "fallback": "baseline"}
        reference = torch.tensor([0., 0., 8.])
        measure(report, "candidate", torch.tensor([0., 2., 3.]), reference, {}, 2)
        self.assertEqual(report["checks"]["candidate"]["mae"], 1.)
        with patch("cosyvoice_flow.np.savez") as save:
            for actual, key in ((torch.tensor([0., 0., float("nan")]), "padded"),
                                (torch.tensor([0., 0.1, 8.]), "leak/prefix")):
                with self.assertRaises(FloatingPointError):
                    measure(report, key, actual, reference, {}, 2)
            self.assertEqual(save.call_count, 2)

    def test_compare_with_both_runtimes(self):
        probes = [("est_64", {}, {"dphi_dt": torch.tensor([0.])}, {"dphi_dt": torch.tensor([1.])}, 1)]
        report = {"checks": {}}
        with patch("coreai.runtime.AIModel.load", new=AsyncMock(return_value=MagicMock())), \
             patch("cosyvoice_flow.coreai_outputs", new=AsyncMock(side_effect=[
                 {"dphi_dt": torch.tensor([0.25])}, {"dphi_dt": torch.tensor([1.25])},
             ])):
            baseline = asyncio.run(check_asset(Path("."), probes, report, False, "coreai-fp32"))
            asyncio.run(check_asset(Path("."), probes, report, False, "coreai", baseline))
        errors = {key.split("/")[-1]: value["mae"] for key, value in report["checks"].items()}
        self.assertEqual(errors, {"coreai-fp32-vs-torch-fp32": 0.25, "coreai-vs-torch-fp32": 1.25,
                                  "coreai-vs-torch-candidate": 0.25, "coreai-vs-coreai-fp32": 1.})

    def test_variant_guards(self):
        parser = argparse.ArgumentParser()
        add_flow_options(parser)
        args = parser.parse_args(["--causal-flow", "--flow-token-buckets", "128", "256"])
        args.version = 2
        args.only = "flow"
        base = Path(".local/coreai/cosyvoice2")
        cfg = variant_config(args, base)
        self.assertEqual(cfg["flow_chunk_tokens"], 25)
        self.assertEqual(cfg["flow_lookahead_tokens"], 3)
        args.only = "flow_est"
        with self.assertRaises(ValueError):
            variant_config(args, base)
        args.only = "flow"
        args.out_dir = base
        with self.assertRaises(ValueError):
            run_variant(args, None, base, "")

    def test_long_buckets(self):
        parser = argparse.ArgumentParser()
        add_flow_options(parser)
        for ver, prefill in ((2, 160), (3, 167)):
            base = Path(f".local/coreai/cosyvoice{ver}")
            for maximum in (768, 1024):
                args = parser.parse_args(["--flow-token-buckets", "256", "384", "512",
                                          "--hift-mel-buckets", "256", "512", str(maximum)])
                args.only = "flow"
                args.version = ver
                cfg = variant_config(args, base)
                self.assertEqual(cfg["flow_token_buckets"], [256, 384, 512])
                self.assertEqual(cfg["hift_mel_buckets"], [256, 512, maximum])
                self.assertEqual(cfg["max_seq_len"], 512)
                self.assertEqual(cfg["flow_est_precision"], "fp16" if ver == 2 else "fp32")
                token_limit = min(cfg["max_seq_len"] - prefill, cfg["flow_token_buckets"][-1] - 121,
                                  cfg["hift_mel_buckets"][-1] // cfg["token_mel_ratio"])
                self.assertEqual(token_limit, 352 if ver == 2 else 345)
                self.assertEqual(next(b for b in cfg["hift_mel_buckets"] if b >= 2 * token_limit), maximum)
                self.assertEqual(next(b * 2 for b in cfg["flow_token_buckets"] if b >= 121 + token_limit), 1024)

    def test_long_bucket_guards(self):
        parser = argparse.ArgumentParser()
        add_flow_options(parser)
        args = parser.parse_args([])
        args.only = "flow"
        args.version = 2
        base = Path(".local/coreai/cosyvoice2")
        for flow, hift in (([256, 384], [256, 512, 768]), ([256, 384, 512], [512, 768]),
                           ([256, 384, 512], [256, 512, 1025]), ([256, 384, 513], [256, 512, 768]),
                           ([256, 384, 512], [256, 768, 512]), ([256, 384, 512], [256, 512, 512])):
            args.flow_token_buckets = flow
            args.hift_mel_buckets = hift
            with self.assertRaises(ValueError):
                variant_config(args, base)
        args.causal_flow = True
        args.flow_token_buckets = [128, 192, 256, 384, 512]
        args.hift_mel_buckets = [256, 512, 768, 1024]
        self.assertEqual(variant_config(args, base)["flow_chunk_tokens"], 25)

    def test_resume_guard(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            out = Path(tmp)
            asset = out / "flow_est.aimodel"
            asset.mkdir()
            (asset / "main.mlirb").touch()
            cfg = {"version": 3, "flow_est_precision": "ffn-fp16"}
            (out / "flow-export.json").write_text(json.dumps({"status": "in-progress", "config": cfg}))
            check_saved_directory(out, "flow_est", cfg)
            with self.assertRaises(ValueError):
                check_saved_directory(out, "flow_est", {**cfg, "flow_est_precision": "fp32"})
            with self.assertRaises(ValueError):
                check_saved_directory(out, "flow", cfg)
            (out / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                check_saved_directory(out, "flow_est", cfg)

    def test_saved_long_graph_identity(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            out = Path(tmp) / "variant"
            out.mkdir()
            cfg = {"version": 2, "hift_mel_buckets": [256, 512, 768, 1024]}
            prior = {"config": cfg, "out_dir": str(out), "status": "failed", "assets": {}}
            for stage in ("flow_enc", "flow_est", "hift"):
                asset = out / f"{stage}.aimodel"
                asset.mkdir()
                (asset / "main.mlirb").write_bytes(b"payload")
                (asset / "main.hash").write_bytes(hashlib.sha256(b"payload").digest())
                prior["assets"][stage] = asset_info(asset)
            report = Path(tmp) / "old-report.json"
            report.write_text(json.dumps(prior))
            check_saved_directory(out, "flow", cfg)
            self.assertEqual(verify_prior_report(report, out, cfg), prior)
            with self.assertRaises(ValueError):
                verify_prior_report(report, out, {**cfg, "version": 3})
            (out / "hift.aimodel" / "main.mlirb").write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "graph content"):
                verify_prior_report(report, out, cfg)
            (out / "hift.aimodel" / "main.hash").write_bytes(b"different")
            with self.assertRaises(ValueError):
                verify_prior_report(report, out, cfg)

    def test_hift_probe_layout(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "probe.mel.bin"
            rows = np.arange(242 * 80, dtype="<f4").reshape(242, 80)
            path.write_bytes(rows.tobytes())
            mel, digest = read_probe_mel(path)
            self.assertEqual(len(digest), 64)
            for frames in (256, 512, 768, 1024):
                packed = tile_probe_mel(mel, frames)
                self.assertEqual(packed.shape, (1, 80, frames))
                self.assertTrue(packed.flags.c_contiguous)
                np.testing.assert_array_equal(packed[0, :, :242], rows.T)
                np.testing.assert_array_equal(packed[0, :, -1], rows[(frames - 1) % 242])
            for raw in (b"", b"x", bytes(320), np.full(80, np.nan, dtype="<f4").tobytes()):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_probe_mel(path)

    def test_flow_only_yaml_disables_other_models(self):
        for ver in (2, 3):
            source = Path(f".local/demo-models/cosyvoice{ver}-0.5b/cosyvoice{ver}.yaml").read_text()
            stream = io.StringIO(source.split("# gan related module")[0])
            yaml = resolve_references(stream, {"llm": None, "hift": None}, overrides_must_match=True).getvalue()
            self.assertIn("flow: !new:cosyvoice.flow.flow.", yaml)
            self.assertNotIn("!new:cosyvoice.llm.", yaml)
            self.assertNotIn("!new:cosyvoice.hifigan.", yaml)

    def test_hift_only_yaml_disables_other_models(self):
        for ver in (2, 3):
            source = Path(f".local/demo-models/cosyvoice{ver}-0.5b/cosyvoice{ver}.yaml").read_text()
            stream = io.StringIO(source.split("# gan related module")[0])
            yaml = resolve_references(stream, {"llm": None, "flow": None}, overrides_must_match=True).getvalue()
            self.assertIn("hift: !new:cosyvoice.hifigan.generator.", yaml)
            self.assertNotIn("!new:cosyvoice.llm.", yaml)
            self.assertNotIn("!new:cosyvoice.flow.", yaml)


if __name__ == "__main__":
    unittest.main()

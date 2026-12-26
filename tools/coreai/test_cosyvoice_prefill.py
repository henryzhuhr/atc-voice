"""Run from the repo root with .local/coreai/.venv/bin/python tools/coreai/test_cosyvoice_prefill.py.

Uses a two-layer synthetic LLM. No checkpoints or Core AI runtime are needed.
"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from cosyvoice_flow import save_graph
from cosyvoice_prefill import check_tensor, llm_inputs, prefill_probe, variant_config, verify_prefill
from export_cosyvoice import CosyVoiceLLMCoreAI, fuse_llm_projections, quantized_llm


class PrefillChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1986)
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                                      num_attention_heads=4, num_key_value_heads=2,
                                      rms_norm_eps=1e-6, rope_theta=1e6)

    def model(self, bias=True, *, grouped=False, attention_precision="default"):
        return CosyVoiceLLMCoreAI(self.config, 96, decoder_bias=bias, max_len=80,
                                  grouped_attention=grouped, attention_precision=attention_precision).half().eval()

    def test_invalid_head_layouts(self):
        for hidden, heads, kv in ((64, 4, 3), (64, 4, 0), (60, 4, 2), (65, 4, 2)):
            self.config.hidden_size = hidden
            self.config.num_attention_heads = heads
            self.config.num_key_value_heads = kv
            with self.assertRaises(ValueError):
                self.model(grouped=True)

    def test_absolute_positions_and_causal_rows(self):
        args = llm_inputs(torch.zeros(1, 3, 8), 2, 6)
        self.assertEqual(args["pos"].dtype, torch.int32)
        self.assertEqual(args["pos"].tolist(), [2, 3, 4])
        self.assertEqual(args["attn_mask"].shape, (1, 1, 3, 6))
        self.assertEqual(args["attn_mask"][0, 0].tolist(), [
            [0, 0, 0, -1e4, -1e4, -1e4], [0, 0, 0, 0, -1e4, -1e4], [0, 0, 0, 0, 0, -1e4],
        ])
        for start, count in [(-1, 1), (0, 0), (4, 3)]:
            with self.assertRaises(ValueError):
                llm_inputs(torch.zeros(1, count, 8), start, 6)

    def test_both_widths_match_two_blocks_and_resume_step(self):
        for width, bias in ((16, True), (32, False)):
            model = self.model(bias)
            report = {}
            verify_prefill(model, torch.randn(1, 2 * width + 1, 64), width, report)
            expected = {f"logits_at_{i}" for i in (width - 1, 2 * width - 1, 2 * width)}
            self.assertEqual(set(report["checks"]), expected | {"k_cache", "v_cache"})
            self.assertLess(max(value["relative_l2"] for value in report["checks"].values()), 0.01)
            self.assertEqual(model.k_cache.count_nonzero().item(), 0)
            self.assertEqual(model.v_cache.count_nonzero().item(), 0)

    def test_variants_match_original_steps(self):
        # CosyVoice uses seven adjacent Q heads per KV head. Keep the head dimension tiny.
        self.config.hidden_size = 112
        self.config.num_attention_heads = 14
        original = self.model(bias=False)
        x = torch.randn(1, 33, 112)
        baseline = prefill_probe(original, x, 16, 1)
        for grouped, fused, precision in ((True, False, "default"), (False, True, "default"),
                                          (True, True, "default"), (True, False, "prescale"),
                                          (True, False, "fp32")):
            with self.subTest(grouped=grouped, fused=fused, precision=precision):
                model = self.model(bias=False, grouped=grouped, attention_precision=precision)
                model.load_state_dict(original.state_dict())
                if fused:
                    fuse_llm_projections(model)
                report = {}
                verify_prefill(model, x, 16, report, baseline_step=baseline)
                for path in ("step_vs_baseline_step", "block_vs_baseline_step"):
                    checks = report[path]["checks"]
                    self.assertEqual(set(checks), set(baseline))
                    self.assertLess(max(stats["relative_l2"] for stats in checks.values()), 0.01)
        baseline["logits_at_32"].zero_()
        with self.assertRaisesRegex(FloatingPointError, "baseline_step"):
            verify_prefill(original, x, 16, {}, baseline_step=baseline)

    @torch.no_grad()
    def test_attention_score_overflow_and_mask_precision(self):
        # At position zero RoPE is identity. With 16 channels, Q=K=80 overflows
        # only before scaling. At 160 even the scaled score exceeds FP16 range.
        args = llm_inputs(torch.randn(1, 1, 64), 0, 80)
        args["attn_mask"][..., 1] = -9999.0  # rounds to -10000 in FP16
        inf = float("inf")
        for precision, expected in (("default", (inf, inf)), ("prescale", (25600, inf)),
                                    ("fp32", (25600, 102400))):
            model = self.model(grouped=True, attention_precision=precision)
            for magnitude, score in zip((80, 160), expected):
                with self.subTest(precision=precision, magnitude=magnitude):
                    for proj in (model.layers[0].q_proj, model.layers[0].k_proj):
                        proj.weight.zero_()
                        proj.bias.fill_(magnitude)
                    with patch.object(torch, "softmax", wraps=torch.softmax) as softmax:
                        logits = model(**args)
                    scores = softmax.call_args_list[0].args[0]
                    self.assertEqual(scores.dtype, torch.float32)
                    self.assertEqual(scores[0, 0, 0, 0].item(), score)
                    self.assertEqual(scores[0, 0, 0, 1].item(), -9999 if precision == "fp32" else -10000)
                    if score != inf:
                        self.assertTrue(torch.isfinite(logits).all())

    @torch.no_grad()
    def test_grouped_matmuls_use_only_kv_heads(self):
        model = self.model(grouped=True)
        for start, width in ((0, 16), (16, 1)):
            with patch.object(torch, "matmul", wraps=torch.matmul) as matmul:
                model(**llm_inputs(torch.randn(1, width, 64), start, 80))
            shapes = [(a.shape, b.shape) for (a, b), _ in matmul.call_args_list]
            self.assertEqual(shapes, [
                ((1, 2, 2 * width, 16), (1, 2, 16, 80)),
                ((1, 2, 2 * width, 80), (1, 2, 80, 16)),
            ] * self.config.num_hidden_layers)

    @torch.no_grad()
    def test_future_rows_cannot_affect_earlier_keys_or_values(self):
        for grouped in (False, True):
            model = self.model(grouped=grouped)
            x = torch.randn(1, 16, 64)
            logits = model(**llm_inputs(x, 0, 80))
            self.assertEqual(logits.shape, (1, 96))
            keys, values = model.k_cache.clone(), model.v_cache.clone()
            model.k_cache.zero_()
            model.v_cache.zero_()
            x[:, 9:] *= -1
            different = model(**llm_inputs(x, 0, 80))
            self.assertFalse(torch.equal(logits, different))
            self.assertTrue(torch.equal(model.k_cache[:, :, :9], keys[:, :, :9]))
            self.assertTrue(torch.equal(model.v_cache[:, :, :9], values[:, :, :9]))

    def test_bad_comparison_fails(self):
        report = {"checks": {}, "max_relative_l2": 0.05}
        for actual in [torch.tensor([float("nan")]), torch.tensor([2.])]:
            with self.assertRaises(FloatingPointError):
                check_tensor("k_cache", actual, torch.ones(1), report)

    def test_failed_first_step_does_not_leave_state(self):
        model = self.model()
        with model.register_forward_hook(lambda module, args, out: out * float("nan")):
            with self.assertRaisesRegex(FloatingPointError, "position 0"):
                verify_prefill(model, torch.randn(1, 33, 64), 16, {})
        self.assertEqual(model.k_cache.count_nonzero().item(), 0)
        self.assertEqual(model.v_cache.count_nonzero().item(), 0)

    def test_quantized_dual_entry_conversion(self):
        state = {("llm.model.model." + k if not k.startswith("llm_decoder.") else k): v.detach()
                 for k, v in self.model().named_parameters()}
        original = quantized_llm(self.config, state, 2)
        optimized = quantized_llm(self.config, state, 2, grouped_attention=True, fuse_projections=True)
        for old, new in zip(original.layers, optimized.layers):
            for parts, packed in (((old.q_proj, old.k_proj, old.v_proj), new.qkv_proj),
                                  ((old.gate_proj, old.up_proj), new.gate_up_proj)):
                self.assertTrue(torch.nn.utils.parametrize.is_parametrized(packed, "weight"))
                torch.testing.assert_close(packed.weight, torch.cat([p.weight for p in parts]), atol=0, rtol=0)
            torch.testing.assert_close(new.qkv_proj.bias, torch.cat([old.q_proj.bias, old.k_proj.bias, old.v_proj.bias]),
                                       atol=0, rtol=0)
            self.assertIsNone(new.gate_up_proj.bias)
            self.assertEqual(sum(isinstance(m, torch.nn.Linear) for m in new.modules()), 4)
        torch.testing.assert_close(original.llm_decoder.bias, optimized.llm_decoder.bias, atol=0, rtol=0)
        probe = torch.randn(1, 33, 64)
        with torch.nn.utils.parametrize.cached():
            baseline = prefill_probe(original, probe, 16, 1)
        entries = {"decode_step": llm_inputs(probe[:, :1], 0, 512),
                   "prefill_16": llm_inputs(probe[:, :16], 0, 512)}
        for model in (original, optimized):
            verify_prefill(model, probe, 16, {}, baseline_step=baseline)
            with TemporaryDirectory() as directory:
                dest = Path(directory) / "llm.aimodel"
                save_graph(model, entries, ["logits"], dest)
                self.assertTrue((dest / "main.mlirb").is_file())

    def test_only_fresh_compatible_directories(self):
        with TemporaryDirectory() as directory:
            base = Path(directory) / "baseline"
            base.mkdir()
            cfg = dict(version=3, max_seq_len=512, speech_token_size=6561, vocab_out_size=6761,
                       flow_est_precision="ffn-fp16", hift_mel_buckets=[256, 512, 1024])
            (base / "config.json").write_text(json.dumps(cfg))
            fresh = Path(directory) / "candidate"
            result = variant_config(3, base, fresh, 32)
            self.assertEqual(result, dict(cfg, llm_prefill_block=32))
            self.assertFalse(fresh.exists())
            self.assertEqual(json.loads((base / "config.json").read_text()), cfg)
            for version, path, width in [(2, fresh, 16), (3, base / "child", 16), (3, fresh, 64)]:
                with self.assertRaises(ValueError):
                    variant_config(version, base, path, width)
            dangling = Path(directory) / "link"
            dangling.symlink_to(fresh)
            for path in (base, dangling):
                with self.assertRaises(FileExistsError):
                    variant_config(3, base, path, 16)


if __name__ == "__main__":
    unittest.main()

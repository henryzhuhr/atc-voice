"""Run with .local/coreai/.venv/bin/python tools/coreai/test_qwen3_predictor.py.

Only synthetic CPU tensors are used. No checkpoint, export or Core AI runtime.
"""

import copy
import unittest

import torch
from torch import nn

from export_qwen3 import Qwen3CodePredictorCoreAI, fuse_predictor


def synthetic_pair(mixed):
    torch.manual_seed(123)
    cfg = dict(num_hidden_layers=5, num_code_groups=16, hidden_size=64, intermediate_size=128,
               num_attention_heads=8, num_key_value_heads=4, head_dim=8, rms_norm_eps=1e-6,
               vocab_size=32, rope_theta=10000)
    reference = Qwen3CodePredictorCoreAI(cfg, 64, mixed=mixed).eval()
    if mixed:
        reference.half()
    packed = copy.deepcopy(reference)
    fuse_predictor(packed)
    return reference, packed


class PredictorChecks(unittest.TestCase):
    def test_weight_rows_and_linear_counts(self):
        reference, packed = synthetic_pair(True)
        for old, new in zip(reference.layers, packed.layers):
            for projections, combined in (
                ((old.q_proj, old.k_proj, old.v_proj), new.qkv_proj),
                ((old.mlp.gate_proj, old.mlp.up_proj), new.mlp.gate_up_proj),
            ):
                rows = torch.cat([proj.weight for proj in projections])
                torch.testing.assert_close(combined.weight, rows, rtol=0, atol=0)
                self.assertFalse(combined.training)
                self.assertIsNone(combined.bias)
            self.assertEqual(sum(isinstance(m, nn.Linear) for m in old.modules()), 7)
            self.assertEqual(sum(isinstance(m, nn.Linear) for m in new.modules()), 4)
        self.assertEqual([layer.mlp.down_scale for layer in packed.layers], [1, 1, 16, 1, 1])

    @torch.no_grad()
    def test_causal_pair_then_grouped_queries_with_kv(self):
        for mixed in (False, True):
            reference, packed = synthetic_pair(mixed)
            kv = [(None, None), (None, None)]
            for start in (0, *range(2, 16)):
                count = 2 if start == 0 else 1
                x = torch.randn(1, count, 64)
                output = []
                for i, cp in enumerate((reference, packed)):
                    cos = cp.cos_table[:, start:start + count]
                    sin = cp.sin_table[:, start:start + count]
                    y, k, v = cp.layers[2].forward_func(x, cos, sin, *kv[i], causal=count == 2)
                    self.assertEqual(tuple(k.shape), (1, 4, start + count, 8))
                    self.assertEqual(y.dtype, torch.float32)
                    kv[i] = k, v
                    output.append((y, k, v))
                with self.subTest(mixed=mixed, end=start + count):
                    torch.testing.assert_close(output[0], output[1])

    @torch.no_grad()
    def test_packed_swiglu_scales_before_half_conversion(self):
        reference, packed = synthetic_pair(True)
        x = torch.ones(1, 1, 64, dtype=torch.float16)
        for cp in (reference, packed):
            mlp = cp.layers[2].mlp
            for proj in (mlp.gate_up_proj,) if mlp.gate_up_proj is not None else (mlp.gate_proj, mlp.up_proj):
                proj.weight.fill_(400 / 64)
            mlp.down_proj.weight.fill_(1 / 512)
            # 400 * 400 exceeds FP16. The protected result is 160000 * 128 / 512.
            torch.testing.assert_close(mlp(x), torch.full((1, 1, 64), 40000.0))


if __name__ == "__main__":
    unittest.main()

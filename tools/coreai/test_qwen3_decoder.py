"""Run with .local/coreai/.venv/bin/python tools/coreai/test_qwen3_decoder.py.

Check speech decoder weight mapping using only small synthetic tensors.
"""

import unittest

import torch

from export_qwen3 import decoder_state_dict


class DecoderWeights(unittest.TestCase):
    def test_codebook_pairs_and_transformer_weights(self):
        vq = "decoder.quantizer.rvq_first.vq.layers.0._codebook."
        layer = "decoder.pre_transformer.layers.0."
        source = {
            vq + "embedding_sum": torch.tensor([[2., 4.], [9., 3.]]),
            vq + "cluster_usage": torch.tensor([2., 3.]),
            "decoder.quantizer.rvq_first.input_proj.weight": torch.zeros(1),
            "decoder.quantizer.rvq_first.output_proj.weight": torch.ones(1),
            layer + "self_attn.q_proj.weight": torch.tensor([7.]),
            layer + "self_attn_layer_scale.scale": torch.tensor([8.]),
            layer + "mlp_layer_scale.scale": torch.tensor([9.]),
        }
        mapped = decoder_state_dict(source)
        self.assertEqual(len(mapped), 5)
        torch.testing.assert_close(mapped["rvq_first_embs.0.weight"], torch.tensor([[1., 2.], [3., 1.]]))
        self.assertIs(mapped["rvq_first_proj.weight"], source["decoder.quantizer.rvq_first.output_proj.weight"])
        self.assertEqual(mapped["tf_layers.0.q_proj.weight"].item(), 7)
        self.assertEqual(mapped["tf_layers.0.attn_scale"].item(), 8)
        self.assertEqual(mapped["tf_layers.0.mlp_scale"].item(), 9)

    def test_unmapped_duplicate_and_orphan_rows_fail(self):
        row = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "Unmapped"):
            decoder_state_dict({"decoder.unexpected.weight": row})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            decoder_state_dict({"decoder.pre_conv.conv.bias": row, "pre_conv.conv.bias": row})
        with self.assertRaisesRegex(ValueError, "Orphan"):
            decoder_state_dict({"decoder.quantizer.rvq_rest.vq.layers.0._codebook.cluster_usage": row})


if __name__ == "__main__":
    unittest.main()

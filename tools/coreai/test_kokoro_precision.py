"""Run .local/coreai/.venv/bin/python tools/coreai/test_kokoro_precision.py.

Uses a small synthetic decoder without a checkpoint or the Core AI runtime.
"""
import io
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from export_kokoro import KokoroDecoderCoreAI, MaskedBiLSTM, parse_export_args, prepare_decoder


class KokoroPrecisionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        assets = patch("export_kokoro.COREAI_DIR", self.root)
        assets.start()
        self.addCleanup(assets.stop)

    def test_mixed_exports_are_isolated(self):
        mixed = ["--decoder-precision", "mixed"]
        for flags in ([], ["--masked-encoder"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_export_args(flags + mixed)
        for mode in ("--masked-decoder", "--compact-decoder"):
            fp32 = parse_export_args([mode])
            self.assertEqual(fp32.decoder_precision, "fp32")
            args = parse_export_args([mode] + mixed)
            self.assertEqual(args.out_dir, self.root / (fp32.out_dir.name + "-mixed"))
            args.out_dir.mkdir()
            (args.out_dir / "existing.aimodel").touch()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_export_args([mode] + mixed)

    @torch.no_grad()
    def test_mixed_decoder_matches_masked_fp32_with_and_without_padding(self):
        torch.manual_seed(42)
        cfg = dict(hidden_dim=16, style_dim=128, asr_res_dim=4, istftnet=dict(
            upsample_initial_channel=16, upsample_rates=[2, 2], upsample_kernel_sizes=[4, 4],
            gen_istft_n_fft=20, gen_istft_hop_size=5,
            resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3, 5]]))
        decoder = KokoroDecoderCoreAI(cfg).eval()
        decoder.F0_proj.bias.fill_(120.0)  # Exercise the voiced source and its phase sum.
        mask = (torch.arange(8) < torch.tensor([[5], [8]])).float()
        inputs = (torch.randn(2, 144, 8) * mask[:, None], torch.randn(2, 16, 8) * mask[:, None],
                  mask, torch.randn(2, 256) * 0.1)

        original = decoder(*inputs)
        prepare_decoder(decoder, parse_export_args([]))
        self.assertIsInstance(decoder.shared, torch.nn.LSTM)
        torch.testing.assert_close(decoder(*inputs), original, rtol=0, atol=0)
        mixed = deepcopy(decoder)
        prepare_decoder(decoder, parse_export_args(["--masked-decoder"]))
        prepare_decoder(mixed, parse_export_args(["--masked-decoder", "--decoder-precision", "mixed"]))
        self.assertIsInstance(mixed.shared, MaskedBiLSTM)
        self.assertTrue(all(p.dtype == torch.float32 for p in decoder.parameters()))
        for name, value in mixed.state_dict().items():
            residual_conv = name.startswith(("generator.noise_res.", "generator.resblocks.")) and (
                ".convs1." in name or ".convs2." in name)
            self.assertEqual(value.dtype, torch.float16 if residual_conv else torch.float32, name)

        reference = decoder(*inputs)
        actual = mixed(*inputs)
        self.assertEqual(actual.shape, (2, 8 * 2 * 2 * 2 * 5))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.isfinite(reference).all() and torch.isfinite(actual).all())
        for ref, audio in zip(reference, actual):
            self.assertGreater(ref.norm().item(), 0)
            self.assertLess((audio - ref).norm().item(), 0.02 * ref.norm().item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

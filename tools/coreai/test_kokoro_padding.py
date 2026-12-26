"""Run .local/coreai/.venv/bin/python tools/coreai/test_kokoro_padding.py.

Only small synthetic tensors are used. No checkpoint, export or Core AI runtime.
"""
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn

from export_kokoro import KokoroEncoderCoreAI, MaskedBiLSTM, parse_export_args
from kokoro_padding import encode, summarize


class KokoroPaddingTests(unittest.TestCase):
    def test_partial_exports_require_separate_empty_destinations(self):
        with TemporaryDirectory() as directory, patch("export_kokoro.COREAI_DIR", Path(directory)):
            root = Path(directory)
            self.assertEqual(parse_export_args([]).out_dir, root)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_export_args(["--masked-encoder", "--compact-decoder"])
            for flag, name in [
                ("--masked-encoder", "kokoro-masked"),
                ("--masked-decoder", "kokoro-masked-decoder"),
                ("--compact-decoder", "kokoro-compact"),
            ]:
                self.assertEqual(parse_export_args([flag]).out_dir, root / name)
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_export_args([flag, "--out-dir", directory])
                (root / name).mkdir()
                self.assertEqual(parse_export_args([flag]).out_dir, root / name)
                (root / name / "existing.aimodel").touch()
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_export_args([flag])

    @torch.no_grad()
    def test_recurrence_starts_at_each_rows_last_valid_token(self):
        torch.manual_seed(123)
        layer = nn.LSTM(4, 3, batch_first=True, bidirectional=True).eval()
        layer.bias_ih_l0_reverse.fill_(0.35)
        lengths = torch.tensor([2, 5, 8])
        mask = (torch.arange(8) < lengths[:, None]).float()
        x = torch.randn(3, 8, 4) * mask[..., None]
        old = layer(x)[0]
        new = MaskedBiLSTM(layer)(x, mask)
        for i, length in enumerate(lengths.tolist()):
            with self.subTest(length=length):
                exact = layer(x[i:i + 1, :length])[0][0]
                torch.testing.assert_close(new[i, :length], exact)
                torch.testing.assert_close(old[i, :length, :3], exact[:, :3])
                if length < x.shape[1]:
                    self.assertFalse(torch.allclose(old[i, :length, 3:], exact[:, 3:]))

    @torch.no_grad()
    def test_encoder_outputs_match_without_padding_across_bucket_boundaries(self):
        torch.manual_seed(456)
        cfg = dict(n_token=12, hidden_dim=16, n_layer=3, max_dur=6, style_dim=128,
                   text_encoder_kernel_size=3, plbert=dict(
                       embedding_size=8, hidden_size=12, num_attention_heads=3,
                       intermediate_size=16, num_hidden_layers=1, max_position_embeddings=256))
        encoder = KokoroEncoderCoreAI(cfg).eval()
        style = torch.randn(1, 256)
        cases = [(1, 64), (62, 64), (63, 128), (126, 128), (127, 256), (254, 256)]
        tokens = torch.randint(1, cfg["n_token"], (254,)).tolist()
        exact = {n: encode(encoder, tokens[:n], style, n + 2) for n, _ in cases}
        encoder.mask_padding()
        for n, size in cases:
            with self.subTest(tokens=n, size=size):
                # encode also checks every padded slot is zero.
                masked = encode(encoder, tokens[:n], style, size)
                for key in ("d", "t_en", "pred_dur"):
                    torch.testing.assert_close(masked[key], exact[n][key])

    def test_swift_rounding_and_per_token_changes(self):
        original = {"pred_dur": torch.tensor([0.0, 5.0, 7.0])}
        exact = {"pred_dur": torch.tensor([0.0, 7.0, 5.0])}
        result = summarize(original, exact, 2.0)
        self.assertEqual(result["durations"], [1, 3, 4])
        self.assertEqual(result["frames"], 8)
        self.assertEqual(result["changed_tokens"], 2)
        self.assertEqual(result["max_abs"]["pred_dur"], 2.0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

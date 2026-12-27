"""Differentiable Kokoro path using the installed weights without bucket padding."""
import json
from pathlib import Path
import sys

import torch

from assets import WEIGHTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coreai"))
from export_kokoro import KokoroEncoderCoreAI, KokoroDecoderCoreAI, load_kokoro_weights


class Exact(torch.nn.Module):
    """Same weights as the exports, without bucket padding or a straight-through duration estimator."""
    def __init__(self, root, version):
        super().__init__()
        cfg = json.loads((root / "config.json").read_bytes())
        self.vocab = cfg["vocab"]
        self.enc = KokoroEncoderCoreAI(cfg)
        self.dec = KokoroDecoderCoreAI(cfg)
        load_kokoro_weights(self.enc, self.dec, root / WEIGHTS[version])
        self.eval().requires_grad_(False)

    def tokens(self, phones):
        return [self.vocab[t] for t in phones]

    def forward(self, tokens, style, speed=1., alignment=None):
        if not 0 < len(tokens) <= 254:
            raise ValueError(f"Out of native encoder bounds: {len(tokens)}")
        x = torch.tensor([[0, *tokens, 0]], device=style.device, dtype=torch.int32)
        valid = torch.ones_like(x, dtype=torch.float32)
        d, t, continuous = self.enc(x, valid, style.reshape(1, 256))
        # Only the discrete length allocation is detached. Both halves of
        # the style and the predictor outputs remain in the gradient graph.
        dur = (continuous[0].detach() / speed + .5).floor().clamp_min(1).to("cpu", torch.long)
        if alignment is not None:
            dur = torch.as_tensor(alignment, dtype=torch.long, device="cpu")
        if dur.numel() != x.shape[1] or dur.min() < 1 or dur.sum() > 384:
            raise ValueError(f"Bad alignment or out of native decoder bounds: {int(dur.sum())}")
        idx = torch.repeat_interleave(torch.arange(x.shape[1]), dur).to(style.device)
        output = self.dec(d.transpose(1, 2).index_select(2, idx), t.index_select(2, idx),
                          style.new_ones(1, idx.numel()), style.reshape(1, 256))
        if output.numel() != 600 * idx.numel():
            raise ValueError("Incorrect sample count")
        return output.flatten(), dur, continuous[0]

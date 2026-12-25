#!/usr/bin/env python3
"""Export a PyTorch audio DSP / harmonic synthesizer module to Apple Core AI (.aimodel)."""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from coreai_torch import TorchConverter, get_decomp_table


class AudioSmokeSynth(nn.Module):
    """Synthesizes a 0.1s 24 kHz mono waveform from a [1, 2400] phase ramp."""

    def __init__(self):
        super().__init__()
        self.register_buffer("two_pi", torch.tensor(6.283185307179586, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fundamental + 2nd + 3rd harmonic with soft tanh limiting
        f1 = torch.sin(x * (self.two_pi * 44.0))
        f2 = 0.4 * torch.sin(x * (self.two_pi * 88.0))
        f3 = 0.15 * torch.sin(x * (self.two_pi * 132.0))
        return torch.tanh(0.6 * (f1 + f2 + f3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".local/coreai/smoke_audio.aimodel")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = AudioSmokeSynth().eval()
    example = (torch.linspace(0.0, 1.0, 2400, dtype=torch.float32).unsqueeze(0),)
    ep = torch.export.export(model, example)
    ep = ep.run_decompositions(get_decomp_table())

    prog = TorchConverter().add_exported_program(ep).to_coreai()
    prog.save_asset(out_path)
    print(f"Exported CoreAI model -> {out_path} ({out_path.stat().st_size if out_path.is_file() else 'dir'})")


if __name__ == "__main__":
    main()

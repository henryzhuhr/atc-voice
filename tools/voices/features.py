"""Offline spectral proxy and bounded differentiability check for synthetic controls."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from assets import LOCAL, RESULTS, WEIGHTS, digest, read_table
from corpus import save
from reference import Exact

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def fingerprint(net):
    result = {}
    for name, data in net.state_dict().items():
        a = data.detach().to(device="cpu").contiguous().numpy()
        result[name] = [list(a.shape), str(a.dtype), hashlib.sha256(a.tobytes()).hexdigest()]
    return result


def active(pcm):
    # Same leading/trailing rule for both source and reconstruction. Bounds are
    # measured as indices, gradients are taken through the selected samples.
    with torch.no_grad():
        indices = torch.where(pcm.abs() >= .008)[0]
        if indices.numel() == 0:
            raise ValueError("Silent audio")
        start = max(0, int(indices[0]) - 1200)
        end = min(pcm.numel(), int(indices[-1]) + 1201)
        if end - start < 2400:
            raise ValueError("Too little speech")
    return start, end


class Spectrum(torch.nn.Module):
    """Log energies from 80 Mel bands. No separate speech or speaker model."""
    def __init__(self):
        super().__init__()
        # Real-valued Fourier projection supports CPU and MPS autograd.
        edges = 700 * (torch.logspace(np.log10(1+50/700), np.log10(1+8000/700), 82) - 1)
        hz = torch.arange(1, 201) * 40.
        rising = (hz - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
        falling = (edges[2:, None] - hz) / (edges[2:] - edges[1:-1])[:, None]
        filters = torch.minimum(rising, falling).clamp_min(0)
        if not (filters.sum(1) > 0).all():
            raise ValueError("Empty band")
        self.register_buffer("bands", filters / filters.sum(1, keepdim=True))
        phase = (2 * torch.pi / 24000) * hz[:, None] * torch.arange(600)
        self.register_buffer("analysis", torch.cat((phase.cos(), phase.sin())) * torch.hann_window(600))

    def forward(self, pcm):
        start, end = active(pcm)
        frames = pcm[start:end].unfold(0, 600, 240).contiguous()
        real, imag = F.linear(frames, self.analysis).chunk(2, dim=-1)
        power = F.linear(real.square() + imag.square(), self.bands)
        feat = (power / power.mean().clamp_min(1e-8) + 1e-4).log()
        pooled = torch.cat((feat.mean(0), feat.std(0, unbiased=False)))
        return F.normalize(pooled, dim=0)


def g2p(version, dataset, key):
    path = RESULTS / "voice" / f"{version}-{dataset}-phones" / f"{key}.json"
    row = json.loads(path.read_bytes())
    if row["unknownWords"] or row["unknownPhonemes"] or not row["phonemes"]:
        raise ValueError(f"Unsupported {dataset}/{key}")
    return row["phonemes"]


def trial(version, voice, device, name, key="fitZ0000", spectrum=True):
    torch.set_num_threads(2)
    torch.manual_seed(20261227)
    root = LOCAL / version
    net = Exact(root, version)
    hashes = fingerprint(net)
    net.to(device)
    features = Spectrum().to(device) if spectrum else None
    phones = g2p(version, "fit", key)
    tokens = net.tokens(phones)
    base = read_table(root, voice)[len(tokens) - 1].copy()
    row = torch.tensor(base, device=device).requires_grad_()
    record = dict(version=version, voice=voice, key=key, device=device, n=len(tokens),
                  torch=torch.__version__, weights=digest(root / WEIGHTS[version]), spectrum=spectrum,
                  backward=[], forward=[], gradients=[])
    for i in range(3):
        row.grad = None
        start = time.monotonic()
        audio, dur, _ = net(tokens, row)
        if features is not None:
            y = features(audio)
            target = torch.arange(1, y.numel()+1, dtype=y.dtype, device=device)
            loss = 1 - (y * F.normalize(target, dim=0)).sum()
        else:
            loss = audio.square().mean()
        record["loss"] = loss.item()
        end = time.monotonic()
        loss.backward()
        grad = row.grad.detach().cpu().numpy()
        if not np.isfinite(grad).all() or not min(np.linalg.norm(grad[:128]), np.linalg.norm(grad[128:])) > 0:
            raise FloatingPointError(f"Invalid gradient {grad}")
        record["gradients"].append([float(np.linalg.norm(grad[:128])), float(np.linalg.norm(grad[128:]))])
        record["forward"].append(end - start)
        record["backward"].append(time.monotonic() - end)
        record["durations"] = dur.tolist()
        record["seconds"] = audio.numel() / 24000
        print(key, record["forward"][-1], record["backward"][-1], record["gradients"][-1], flush=True)
        if device == "mps":
            record["mps_allocated_mib"] = torch.mps.driver_allocated_memory()/2**20
        if i == 2:
            with (RESULTS / "voice" / f"{name}.npz").open("xb") as f:
                np.savez(f, grad=grad, audio=audio.detach().cpu().numpy())
    assert hashes == fingerprint(net)
    record["verified_main_tensors"] = len(hashes)
    save(RESULTS / "voice" / f"{name}.json", record)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("version", choices=WEIGHTS)
    ap.add_argument("voice")
    ap.add_argument("device", choices=["cpu", "mps"])
    ap.add_argument("name")
    ap.add_argument("--key", default="fitZ0000")
    ap.add_argument("--energy-only", dest="spectrum", action="store_false")
    trial(**vars(ap.parse_args()))

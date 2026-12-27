"""Synthetic Kokoro controls. Fits a small style vector only, never a checkpoint."""
import argparse
import hashlib
import json
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from assets import LOCAL, RESULTS, check, digest, read_table
from blend import interpolate
from corpus import save
from features import Spectrum, fingerprint, g2p
from native import expand, resolve, sha
from reference import Exact
from scan import prompts, verify

ROOT = LOCAL / "v11"
DEV = tuple(f"{lang}{i}" for lang in "ZE" for i in range(1, 6))
CANDIDATES = ("zf_001", "zf_008", "zm_010", "zm_014")
SEEDS = (20261227, 1931, 7149)


class Experiment:
    """Choose and evaluate against independent synthetic verification prompts."""

    def __init__(self, target, device):
        self.device = device
        self.manifest = verify(ROOT)
        self.target = target
        self.teacher = resolve(ROOT, target, self.manifest)
        self.net = Exact(ROOT, "v11").to(device)
        self.spec = Spectrum().to(device)
        self.initial = fingerprint(self.net)
        self.fit = prompts("fit")
        self.dev = prompts("dev")
        if digest(RESULTS / "inputs/fit.json") != json.loads(
                (RESULTS / "inputs/fit-groups.json").read_bytes())["sha256"]:
            raise ValueError("Stale training set")
        self.val = [torch.stack([self.example(f"val{lang}{i:04}")[1] for i in range(4)])
                    for lang in "ZE"]
        self.dev_tokens = [self.tokens(key, "dev") for key in DEV]

    def tokens(self, key, split="fit"):
        src = self.dev if split == "dev" else self.fit
        text = json.loads((RESULTS/"voice"/f"v11-{split}-phones"/(key+".json")).read_bytes())["text"]
        if src[key]["text"] != text:
            raise ValueError(f"Changed prompt {key}")
        return self.net.tokens(g2p("v11", split, key))

    @torch.no_grad()
    def example(self, key):
        tokens = self.tokens(key)
        style = torch.as_tensor(self.teacher[len(tokens)-1], device=self.device)
        pcm, durations, cont = self.net(tokens, style)
        return tokens, self.spec(pcm), durations, cont

    @torch.no_grad()
    def score(self, table):
        scores = []
        for refs, lang in zip(self.val, ("Z", "E")):
            items = []
            for key, tokens in zip(DEV, self.dev_tokens):
                if key.startswith(lang):
                    style = torch.as_tensor(table[len(tokens)-1], device=self.device)
                    items.append(self.spec(self.net(tokens, style)[0]))
            # Free duration prediction; every dev utterance paired with every
            # same-language reference, then equal weight for the two languages.
            scores.append(float(1 - (torch.stack(items) @ refs.T).mean()))
        if not np.isfinite(scores).all():
            raise FloatingPointError("Bad validation loss")
        return dict(zh=scores[0], en=scores[1], mean=sum(scores)/2)

    def audit(self):
        if any(p.requires_grad or p.grad is not None for p in self.net.parameters()):
            raise RuntimeError("Unexpected trainable model parameters")
        if self.initial != fingerprint(self.net):
            raise RuntimeError("Main parameters or buffers changed")
        body = json.dumps(self.initial, sort_keys=True).encode()
        return dict(target=self.target, device=self.device, weights=self.manifest["weights"],
                    tensors=len(self.initial), state_sha=hashlib.sha256(body).hexdigest(),
                    torch=torch.__version__, metric="log-mel-80-moments-proxy", synthetic=True,
                    dev=DEV, validation_each=4, teacher_sha=sha(self.teacher))

    def controls(self, out):
        scores = {}
        for candidate in CANDIDATES:
            scores[candidate] = self.score(resolve(ROOT, candidate, self.manifest))
            print(candidate, scores[candidate], flush=True)
        a, b = sorted(scores, key=lambda s: (scores[s]["mean"], s))[:2]
        tables = [read_table(ROOT, v) for v in (a, b)]
        blends = []
        for width in (256, 128):
            for step in range(1, 4 + (width == 128)):
                table = interpolate(*tables, step/4, width)
                row = dict(width=width, step=step, table_sha=sha(table), **self.score(table))
                blends.append(row)
                print(width, step, row["mean"], flush=True)
        save(out / "controls.json", dict(**self.audit(), order=[a, b], candidates=scores,
                                         blends=blends, oracle=self.score(self.teacher)))

    def training_set(self, seconds, languages):
        # Whole utterances, nested chronological prefixes. Report realized
        # duration instead of repeating or cutting speech to hit a nominal budget.
        data, elapsed = {}, {}
        for code in languages:
            elapsed[code] = 0.
            for i in range(650):
                key = f"fit{code}{i:04}"
                data[key] = self.example(key)
                elapsed[code] += int(data[key][2].sum()) * 600 / 24000
                if elapsed[code] >= seconds/len(languages):
                    break
        return data, elapsed

    def train(self, out, controls, mode, seconds, languages, seed, steps):
        ref = json.loads((RESULTS / "adapt" / controls / "controls.json").read_bytes())
        if any(ref[k] != v for k, v in self.audit().items() if k != "dev") or ref["dev"] != list(DEV):
            raise ValueError("Control run has different settings")
        base = ref["order"][0]
        table = resolve(ROOT, base, self.manifest)
        data, elapsed = self.training_set(seconds, languages)
        count = 128 if mode == "acoustic" else 256
        if mode == "shared":
            shortest, _ = self.training_set(10, "ZE") if (seconds, languages) != (10, "ZE") else (data, elapsed)
            initial = np.mean([table[len(row[0])-1] for row in shortest.values()], axis=0)
        else:
            initial = np.zeros(count, np.float32)
        x0 = torch.tensor(initial, device=self.device)
        x = torch.nn.Parameter(x0.clone())
        opt = torch.optim.Adam([x], lr=.0002)
        if sum(p.numel() for g in opt.param_groups for p in g["params"]) != count:
            raise ValueError("Parameter count changed")
        rng = random.Random(seed)
        order = []
        best_vector, best_step = initial.copy(), 0
        best = self.score(expand(table, mode, initial))
        history = [dict(step=0, **best)]
        stale, start = 0, time.monotonic()
        print(base, "seconds", elapsed, "initial", best, flush=True)
        with (out / "training.jsonl").open("x") as log:
            for step in range(1, steps+1):
                if not order:
                    order = list(data)
                    rng.shuffle(order)
                key = order.pop()
                tokens, target, dur, target_cont = data[key]
                row = torch.as_tensor(table[len(tokens)-1], device=self.device)
                style = x if mode == "shared" else row + F.pad(x, (0, 256-count))
                opt.zero_grad(set_to_none=True)
                wav, _, cont = self.net(tokens, style, alignment=dur)
                distance = 1 - torch.dot(self.spec(wav), target)
                timing = F.smooth_l1_loss(cont, target_cont)
                loss = distance + .01 * (x-x0).square().mean() + .001 * timing
                loss.backward()
                grad = float(x.grad.norm())
                if not np.isfinite([float(loss.detach()), grad]).all() or grad <= 0:
                    raise FloatingPointError(f"Nonfinite or zero gradient at {step}")
                opt.step()
                record = dict(step=step, item=key, grad=grad, loss=loss.item(),
                              fit=distance.item(), duration=timing.item())
                if step % 50 == 0 or step == steps:
                    vector = x.detach().cpu().numpy().copy()
                    metric = self.score(expand(table, mode, vector))
                    history.append(dict(step=step, **metric))
                    record["validation"] = metric
                    print(step, "validation", metric, "elapsed", round(time.monotonic()-start, 1), flush=True)
                    if metric["mean"] < best["mean"] - 1.e-7:
                        best_vector, best, best_step, stale = vector, metric, step, 0
                    else:
                        stale += 1
                    self.audit()
                log.write(json.dumps(record) + "\n")
                log.flush()
                if stale == 3:
                    break
        trained = expand(table, mode, best_vector)
        if mode == "acoustic" and not np.array_equal(trained[:, 128:], table[:, 128:]):
            raise ValueError("Unexpected prosody update")
        audit = self.audit()
        np.save(out / "vector.npy", best_vector, allow_pickle=False)
        save(out / "result.json", dict(**audit, mode=mode, seed=seed, lr=.0002, penalty=.01, duration_weight=.001,
                                       base=base, parameters=count, fit=list(data), seconds=elapsed,
                                       requested=seconds, languages=languages, steps=step, budget=steps,
                                       history=history, best_step=best_step, best=best, table_sha=sha(trained),
                                       change_l2=float(np.linalg.norm(best_vector-initial)),
                                       wall_s=time.monotonic()-start))
        if not np.array_equal(trained, resolve(ROOT, out.name, self.manifest)):
            raise ValueError("Vector reload mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("target", choices=["zf_099", "zm_100"])
    p.add_argument("mode", choices=["controls", "acoustic", "shared", "delta"])
    p.add_argument("--controls")
    p.add_argument("--seconds", type=int, choices=[10, 60, 300], default=10)
    p.add_argument("--languages", choices=["ZE", "Z", "E"], default="ZE")
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--steps", type=int, choices=range(50, 501, 50), default=500)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = p.parse_args()
    check(args.name)
    if args.mode != "controls":
        if not args.controls:
            p.error("Supply a matching --controls name first")
        check(args.controls)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    out = RESULTS / "adapt" / args.name
    out.mkdir(parents=True)
    exp = Experiment(args.target, args.device)
    if args.mode == "controls":
        exp.controls(out)
    else:
        exp.train(out, args.controls, args.mode, args.seconds, args.languages, args.seed, args.steps)


if __name__ == "__main__":
    main()

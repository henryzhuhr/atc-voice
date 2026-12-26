"""Standalone Core AI Flow and HiFT exports with deterministic numerical checks."""

import asyncio
import gc
import hashlib
import io
import json
import os
import resource
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch import TorchConverter, get_decomp_table
from hyperpyyaml import load_hyperpyyaml


DEFAULT_BUCKETS = (256, 384)
DEFAULT_HIFT_BUCKETS = (256, 512)
PRECISIONS = ("fp32", "fp16", "ffn-in-fp16", "ffn-out-fp16", "ffn-fp16")
SEED = 1986


class MaskedInput(nn.Module):
    """Remove the linear projection bias on padded tokens before the lookahead convolution."""

    def __init__(self, embed):
        super().__init__()
        self.embed = embed

    def forward(self, x, mask, offset=0):
        x, pos, mask = self.embed(x, mask, offset)
        return x * mask.transpose(1, 2), pos, mask


class FlowEncoderWrapper(nn.Module):
    def __init__(self, flow, ver: int, causal=False):
        super().__init__()
        self.ver = ver
        self.causal = causal
        self.input_embedding = flow.input_embedding
        self.spk_embed_affine_layer = flow.spk_embed_affine_layer
        self.token_mel_ratio = flow.token_mel_ratio
        if ver == 2:
            self.encoder = flow.encoder
            if causal:
                self.encoder.embed = MaskedInput(self.encoder.embed)
            self.encoder_proj = flow.encoder_proj
        else:
            self.pre_lookahead_layer = flow.pre_lookahead_layer

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor, spk_emb: torch.Tensor):
        # tokens: [1, T_tok] int32, token_mask: [1, T_tok] fp32, spk_emb: [1, 192] fp32
        spk_norm = F.normalize(spk_emb, dim=1)
        spk_proj = self.spk_embed_affine_layer(spk_norm)  # [1, 80]
        tok_emb = self.input_embedding(tokens.long()) * token_mask.unsqueeze(-1)
        if self.ver == 2:
            tok_len = token_mask.sum(dim=1).to(torch.int32)
            h, _ = self.encoder(tok_emb, tok_len, streaming=self.causal)
            h = self.encoder_proj(h)
        else:
            h = self.pre_lookahead_layer(tok_emb)
            h = h.repeat_interleave(self.token_mel_ratio, dim=1)
        return h.transpose(1, 2).contiguous().float(), spk_proj.float()


class FlowEstimatorWrapper(nn.Module):
    def __init__(self, estimator: nn.Module, causal=False):
        super().__init__()
        self.estimator = estimator
        self.causal = causal
        self.use_fp16 = False

    def forward(self, x: torch.Tensor, mask: torch.Tensor, mu: torch.Tensor,
                t: torch.Tensor, spks: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if self.use_fp16:
            return self.estimator(
                x.half(), mask.half(), mu.half(), t.half(), spks.half(), cond.half(), streaming=self.causal
            ).float()
        return self.estimator(x, mask, mu, t, spks, cond, streaming=self.causal).float()


class HalfProjection(nn.Module):
    """Only the selected linear's matmul and bias use FP16. Even GELU stays FP32."""

    def __init__(self, layer):
        super().__init__()
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"Expected a DiT FFN linear, found {type(layer)}")
        self.linear = layer.half()

    def forward(self, x):
        return self.linear(x.half()).float()


def apply_precision(model, precision):
    """Change precision only after the original model has produced its FP32 references."""
    if precision == "fp16":
        model.use_fp16 = True
        model.half()
    elif precision != "fp32":
        if precision not in PRECISIONS:
            raise ValueError(precision)
        for block in model.estimator.transformer_blocks:
            ff = block.ff.ff
            if precision in ("ffn-in-fp16", "ffn-fp16"):
                ff[0][0] = HalfProjection(ff[0][0])
            if precision in ("ffn-out-fp16", "ffn-fp16"):
                ff[2] = HalfProjection(ff[2])
    model.eval()
    return sum(p.numel() for p in model.parameters() if p.dtype == torch.float16)


def load_flow(mdir, yaml_text):
    # HyperPyYAML applies overrides before constructing the objects.
    config = load_hyperpyyaml(io.StringIO(yaml_text), overrides={"llm": None, "hift": None})
    flow = config["flow"].eval()
    state = torch.load(mdir / "flow.pt", map_location="cpu", weights_only=True, mmap=True)
    flow.load_state_dict(state, strict=True)
    return flow


def load_hift_weights(hift, path):
    from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

    state = torch.load(path, map_location="cpu", weights_only=True)
    hift.load_state_dict({k: v for k, v in state.items() if "disc" not in k}, strict=True)
    for module in hift.modules():
        if is_parametrized(module, "weight"):
            remove_parametrizations(module, "weight")


def add_flow_options(ap):
    group = ap.add_argument_group("independent Flow and HiFT variants (reuse other assets via relative symlinks)")
    group.add_argument("--out-dir", type=Path, help="new model directory; refuses existing paths")
    group.add_argument("--report", type=Path, help="new numerical report (default OUT_DIR/flow-export.json)")
    group.add_argument("--verify-saved", action="store_true",
                       help="verify an interrupted export's saved graphs without rewriting them; use the same graph options")
    group.add_argument("--saved-report", type=Path,
                       help="check the saved asset hashes, options and source weights against an interrupted report")
    group.add_argument("--verification-device", choices=("auto", "cpu"), default="auto",
                       help="verification only; CPU needs USE_OS_COREAI=1; does not change the exported model")
    group.add_argument("--hift-verification-device", choices=("auto", "cpu"),
                       help="override verification device for both original and new HiFT graphs")
    group.add_argument("--hift-probe-mel", type=Path,
                       help="also test real or synthetic T x 80 little-endian FP32 features from a reference pack")
    group.add_argument("--flow-est-precision", choices=PRECISIONS,
                       help="v2 defaults to fp16; v3 defaults to fp32 and supports ffn-*")
    group.add_argument("--flow-token-buckets", type=int, nargs="+", metavar="T",
                       help="export enc_T and est_{2T} together with --only flow (default 256 384)")
    group.add_argument("--hift-mel-buckets", type=int, nargs="+", metavar="M",
                       help="also rebuild hift_M with --only flow; for long speech pair 256 512 768 or "
                            "256 512 1024 with --flow-token-buckets 256 384 512")
    group.add_argument("--causal-flow", action="store_true",
                       help="v2 --only flow: 25-token block attention, 3 extra tokens of lookahead")


def variant_config(args, base):
    cfg = json.loads((base / "config.json").read_text())
    if cfg["version"] != args.version or cfg["token_mel_ratio"] != 2:
        raise ValueError("Incompatible baseline version or token/Mel ratio")
    if args.causal_flow and (args.version != 2 or args.only != "flow"):
        raise ValueError("--causal-flow requires --version 2 --only flow")
    if args.flow_token_buckets and args.only != "flow":
        raise ValueError("Changing buckets requires --only flow to rebuild both graphs")
    if args.flow_est_precision and args.only == "flow_enc":
        raise ValueError("Changing precision requires --only flow or --only flow_est")
    buckets = list(args.flow_token_buckets or DEFAULT_BUCKETS)
    if buckets != sorted(set(buckets)) or buckets[0] < 32 or buckets[-1] > 512:
        raise ValueError("Token buckets must increase strictly within 32..512 (1024 noise frames)")
    hift = list(args.hift_mel_buckets or DEFAULT_HIFT_BUCKETS)
    if (args.hift_verification_device or args.hift_probe_mel) and tuple(hift) == DEFAULT_HIFT_BUCKETS:
        raise ValueError("Additional HiFT checks require a new --hift-mel-buckets configuration")
    if args.saved_report and not args.verify_saved:
        raise ValueError("--saved-report requires --verify-saved")
    if args.hift_mel_buckets:
        if args.only != "flow":
            raise ValueError("Exporting new HiFT buckets requires --only flow")
        if (hift != sorted(set(hift)) or hift[0] < 64 or hift[-1] > 1024
                or not set(DEFAULT_HIFT_BUCKETS).issubset(hift)):
            raise ValueError("HiFT buckets must increase strictly within 64..1024 and retain 256 and 512")
        if hift[-1] > 512 and not {256, 384, 512}.issubset(buckets):
            raise ValueError("Long HiFT exports require Flow token buckets 256, 384 and 512")
        if cfg["max_seq_len"] != 512 or (base / "flow_rand_noise.fp32.bin").stat().st_size != 80 * 1024 * 4:
            raise ValueError("Expected a 512-position KV cache and 80 x 1024 FP32 noise")
    precision = args.flow_est_precision or ("fp16" if args.version == 2 else "fp32")
    if (args.version == 2 and precision.startswith("ffn-")) or (args.version == 3 and precision == "fp16"):
        raise ValueError(f"Unsupported v{args.version} precision: {precision}")
    cfg.update(flow_chunk_tokens=25 if args.causal_flow else 0,
               flow_lookahead_tokens=3 if args.causal_flow else 0,
               flow_token_buckets=buckets, flow_est_precision=precision, hift_mel_buckets=hift)
    return cfg


def probe_inputs(stage, bucket):
    """Seeded synthetic data. The two estimator rows follow Swift's conditional/empty CFG layout."""
    gen = torch.Generator().manual_seed(SEED + bucket)
    valid = bucket - 2
    if stage == "flow_enc":
        mask = (torch.arange(bucket) < valid).float().unsqueeze(0)
        return dict(tokens=torch.randint(0, 6561, (1, bucket), generator=gen, dtype=torch.int32),
                    token_mask=mask, spk_emb=torch.randn(1, 192, generator=gen))
    frames = bucket * 2
    mask = (torch.arange(frames) < 2 * valid).float().view(1, 1, -1).repeat(2, 1, 1)
    x = torch.randn(1, 80, frames, generator=gen).repeat(2, 1, 1) * mask
    mu = torch.zeros_like(x)
    mu[0] = torch.randn(80, frames, generator=gen) * mask[0]
    spks = torch.zeros(2, 80)
    spks[0] = torch.randn(80, generator=gen)
    cond = torch.zeros_like(x)
    cond[0, :, :bucket] = torch.randn(80, bucket, generator=gen) - 5
    return dict(x=x, mask=mask, mu=mu, t=torch.full((2,), 0.5), spks=spks, cond=cond)


def perturb_future(inputs):
    """Preserve one complete chunk including the encoder's three right-context tokens."""
    changed = {k: v.clone() for k, v in inputs.items()}
    if "tokens" in changed:
        changed["tokens"][:, 28:] = (changed["tokens"][:, 28:] + 1) % 6561
    else:
        for key in ("x", "mu", "cond"):
            changed[key][..., 50:] *= -1
    return changed


def measure(report, name, actual, expected, inputs, frames=None):
    """Check the entire output for non-finite values; measure error on valid frames."""
    if actual.shape != expected.shape or actual.dtype != torch.float32:
        raise ValueError(f"{name}: {actual.shape}/{actual.dtype}, expected {expected.shape}/float32")
    stats = {"reference_nonfinite": int((~torch.isfinite(expected)).sum()),
             "nonfinite": int((~torch.isfinite(actual)).sum()), "frames": frames}
    report["checks"][name] = stats
    if not stats["reference_nonfinite"] and not stats["nonfinite"]:
        diff = (actual[..., :frames].double() - expected[..., :frames].double()).abs()
        stats.update(mae=diff.mean().item(), max_abs=diff.max().item(), rmse=diff.square().mean().sqrt().item())
        if not name.endswith("/prefix") or stats["max_abs"] <= 1e-4:
            return
    saved = Path(report["out_dir"]) / "failed-probe.npz"
    np.savez(saved, actual=actual.numpy(), reference=expected.numpy(), **{k: v.numpy() for k, v in inputs.items()})
    report["failed_probe"] = str(saved)
    raise FloatingPointError(f"{name}: {stats}. Use baseline {report['fallback']}")


@torch.no_grad()
def torch_outputs(model, inputs, outputs):
    values = model(**inputs)
    return dict(zip(outputs, values if isinstance(values, tuple) else (values,), strict=True))


async def coreai_outputs(fn, inputs):
    from coreai.runtime import NDArray
    outputs = await fn({key: NDArray(value.contiguous().numpy()) for key, value in inputs.items()})
    return {key: torch.from_numpy(value.numpy().copy()) for key, value in outputs.items()}


def checkpoint(report, stage):
    # A native runtime abort bypasses Python exception handlers. Preserve the
    # graph hashes and completed numerical checks before each specialization.
    print(f"[verify] {stage}", flush=True)
    if "report_path" in report:
        report["last_stage"] = stage
        Path(report["report_path"]).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


async def check_asset(asset, probes, report, causal, label, baseline=None):
    from coreai.runtime import AIModel, SpecializationOptions

    report["runtime"] = "os" if SpecializationOptions.is_supported() else "wheel"
    options = None
    device = report.get("verification_device")
    if asset.name == "hift.aimodel":
        device = report.get("hift_verification_device") or device
    if device == "cpu":
        if not SpecializationOptions.is_supported():
            raise ValueError("CPU-only verification requires USE_OS_COREAI=1")
        options = SpecializationOptions.cpu_only()
    checkpoint(report, f"load {label} {asset} ({device})")
    model = await AIModel.load(asset.resolve(), specialization_options=options)
    results = {}
    for entry, inputs, expected, candidate, frames in probes:
        checkpoint(report, f"run {label} {entry}")
        fn = model.load_function(entry)
        actual = await coreai_outputs(fn, inputs)
        results[entry] = actual
        for key, ref in expected.items():
            n = None if key == "spk_proj" else frames
            comparison = f"{entry}/{key}/{label}-vs-torch-fp32"
            measure(report, comparison, actual[key], ref, inputs, n)
            if key == "audio":
                peak = actual[key].abs().max().item()
                report["checks"][comparison].update(samples=actual[key].numel(), peak_abs=peak,
                                                    reference_peak_abs=ref.abs().max().item(), device=device)
                if peak == 0:
                    # Collect the other buckets and the original graph before failing the entire export.
                    report.setdefault("silent_outputs", []).append(comparison)
            if candidate is not None and label == "coreai":
                measure(report, f"{entry}/{key}/coreai-vs-torch-candidate", actual[key], candidate[key], inputs, n)
            if baseline is not None and entry in baseline:
                comparison = f"{label}-vs-original" if key == "audio" else "coreai-vs-coreai-fp32"
                measure(report, f"{entry}/{key}/{comparison}", actual[key], baseline[entry][key], inputs, n)
        if causal:
            changed = perturb_future(inputs)
            after = await coreai_outputs(fn, changed)
            key = "mu" if "mu" in actual else "dphi_dt"
            measure(report, f"{entry}/{key}/coreai/prefix", after[key], actual[key], changed, 50)
        del fn
    return results


def save_graph(model, entries, outputs, asset):
    converter = TorchConverter()
    decomp = get_decomp_table()
    for entry, inputs in entries.items():
        print(f"[export] {entry}", flush=True)
        program = torch.export.export(model, tuple(inputs.values())).run_decompositions(decomp)
        converter.add_exported_program(program, input_names=list(inputs), output_names=outputs, entrypoint_name=entry)
    converter.to_coreai().save_asset(asset)


def export_flow(flow, ver, only, out_dir, *, report=None, base=None):
    cfg = report["config"] if report is not None else {}
    causal = bool(cfg.get("flow_chunk_tokens"))
    if causal and (flow.encoder.static_chunk_size, flow.decoder.estimator.static_chunk_size,
                   flow.pre_lookahead_len) != (25, 50, 3):
        raise ValueError("Unexpected chunk size or lookahead in the source checkpoint")
    buckets = cfg.get("flow_token_buckets", DEFAULT_BUCKETS)
    precision = cfg.get("flow_est_precision", "fp16" if ver == 2 else "fp32")
    for stage in ("flow_enc", "flow_est"):
        if only not in ("flow", stage):
            continue
        start = time.perf_counter()
        asset = out_dir / f"{stage}.aimodel"
        if stage == "flow_enc":
            model = FlowEncoderWrapper(flow, ver, causal).eval()
            outputs = ["mu", "spk_proj"]
            entries = {f"enc_{b}": probe_inputs(stage, b) for b in buckets}
        else:
            model = FlowEstimatorWrapper(flow.decoder.estimator, causal).eval()
            outputs = ["dphi_dt"]
            entries = {f"est_{2 * b}": probe_inputs(stage, b) for b in buckets}
        references = {}
        if report is not None:
            references = {k: torch_outputs(model, v, outputs) for k, v in entries.items()}
        if stage == "flow_est":
            count = apply_precision(model, precision)
            if report is not None:
                report["fp16_parameters"] = count
                report["total_parameters"] = sum(p.numel() for p in model.parameters())
        probes = []
        for entry, expected in references.items():
            inputs = entries[entry]
            frames = int(inputs["mask"][0].sum()) if stage == "flow_est" else int(inputs["token_mask"].sum()) * 2
            candidate = None
            if stage == "flow_est" and precision != "fp32":
                candidate = torch_outputs(model, inputs, outputs)
                measure(report, f"{entry}/dphi_dt/torch-candidate-vs-torch-fp32",
                        candidate["dphi_dt"], expected["dphi_dt"], inputs, frames)
            if causal:
                changed = perturb_future(inputs)
                after = torch_outputs(model, changed, outputs)
                key = outputs[0]
                measure(report, f"{entry}/{key}/torch/prefix", after[key], (candidate or expected)[key], changed, 50)
            probes.append((entry, inputs, expected, candidate, frames))
        if report is None or not report["verify_saved"]:
            save_graph(model, entries, outputs, asset)
        gc.collect()
        if report is not None:
            report["assets"][stage] = asset_info(asset)
            baseline = None
            if ver == 3 and stage == "flow_est" and precision != "fp32" and tuple(buckets) == DEFAULT_BUCKETS:
                baseline = asyncio.run(check_asset(base / asset.name, probes, report, False, "coreai-fp32"))
            asyncio.run(check_asset(asset, probes, report, causal, "coreai", baseline))
        print(f"[OK] v{ver}: {asset} in {time.perf_counter() - start:.1f}s", flush=True)


def read_probe_mel(path):
    raw = path.read_bytes()
    if not raw or len(raw) % (80 * 4):
        raise ValueError(f"Expected full 80-channel FP32 Mel frames in {path}")
    mel = np.frombuffer(raw, dtype="<f4").reshape(-1, 80)
    if not np.isfinite(mel).all() or not np.any(mel):
        raise ValueError(f"Invalid Mel values in {path}")
    return mel, hashlib.sha256(raw).hexdigest()


def tile_probe_mel(mel, frames):
    """Reference packs use time-major rows. Tile without interpolation, then transpose for HiFT."""
    return np.ascontiguousarray(mel[np.arange(frames) % len(mel)].T[None])


def export_hift(model, out, *, report=None, base=None, probe_mel=None):
    """Keep all entry points in a single asset, with exactly 480 samples per Mel frame."""
    asset = out / "hift.aimodel"
    buckets = report["config"]["hift_mel_buckets"] if report else DEFAULT_HIFT_BUCKETS
    entries = {}
    cases = {"synthetic": []}
    if probe_mel is not None:
        cases["reference"] = []
    for frames in buckets:
        entry = f"hift_{frames}"
        gen = torch.Generator().manual_seed(SEED + frames)
        inputs = {"mel": torch.randn(1, 80, frames, generator=gen) - 5.0}
        entries[entry] = inputs
        if report is not None:
            for case, probes in cases.items():
                data = inputs if case == "synthetic" else {"mel": torch.from_numpy(tile_probe_mel(probe_mel, frames))}
                expected = torch_outputs(model, data, ["audio"])
                audio = expected["audio"]
                if audio.shape != (1, frames * 480) or not torch.isfinite(audio).all() or not audio.abs().max():
                    raise ValueError(f"{entry}/{case}: invalid PyTorch HiFT reference, shape={audio.shape}")
                probes.append((entry, data, expected, None, None))
    if report is None or not report["verify_saved"]:
        save_graph(model, entries, ["audio"], asset)
    if report is not None:
        gc.collect()
        report["assets"]["hift"] = asset_info(asset)
        for case, probes in cases.items():
            shared = [probe for probe in probes if probe[0] in ("hift_256", "hift_512")]
            baseline = asyncio.run(check_asset(base / asset.name, shared, report, False, f"{case}-original"))
            asyncio.run(check_asset(asset, probes, report, False, f"{case}-coreai", baseline))
        if report.get("silent_outputs"):
            raise FloatingPointError(f"Silent HiFT outputs: {report['silent_outputs']}")


def asset_info(path):
    return {"bytes": sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
            "main_hash": (path / "main.hash").read_bytes().hex()}


def verify_prior_report(path, out, cfg):
    prior = json.loads(path.read_text())
    if (prior.get("status") not in ("failed", "in-progress")
            or Path(prior["out_dir"]).resolve() != out.resolve() or cfg != prior["config"]):
        raise ValueError("Saved graph directory or settings differ from the prior report")
    saved = {item.stem: asset_info(item) for item in out.glob("*.aimodel")}
    if saved != prior["assets"]:
        raise ValueError("Saved graph hashes or sizes differ from the prior report")
    for stage, info in saved.items():
        with (out / f"{stage}.aimodel" / "main.mlirb").open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != info["main_hash"]:
                raise ValueError(f"Saved {stage} graph content does not match its hash")
    return prior


def check_saved_directory(out, only, cfg):
    """Permit a native-runtime retry without replacing a published model or a failed report."""
    if out.is_symlink() or not out.is_dir():
        raise ValueError("Missing or linked export directory")
    stages = ("flow_enc", "flow_est") if only == "flow" else (only,)
    expected = {f"{s}.aimodel" for s in stages}
    if tuple(cfg.get("hift_mel_buckets", DEFAULT_HIFT_BUCKETS)) != DEFAULT_HIFT_BUCKETS:
        expected.add("hift.aimodel")
    for item in out.iterdir():
        if item.name.startswith("."):
            continue
        if item.is_symlink() or item.name == "config.json":
            raise ValueError("Cannot reuse a published or linked model")
        if item.suffix == ".json":
            prior = json.loads(item.read_text())
            if prior.get("config") != cfg or prior.get("status") not in ("in-progress", "failed"):
                raise ValueError(f"Export options do not match {item}")
        elif item.name in expected and (item / "main.mlirb").is_file():
            expected.remove(item.name)
        else:
            raise ValueError(f"Unexpected file in saved export: {item}")
    if expected:
        raise ValueError(f"Missing saved graphs: {sorted(expected)}")


def run_variant(args, mdir, base, yaml_text, *, hift_wrapper=None):
    out = args.out_dir
    report_path = args.report or out / "flow-export.json"
    cfg = variant_config(args, base)
    prior = None
    for path in (out, report_path):
        if any(path.resolve().is_relative_to(base.with_name(f"cosyvoice{v}").resolve()) for v in (2, 3)):
            raise ValueError("Variant output must stay outside both baseline directories")
        if path == out and args.verify_saved:
            check_saved_directory(out, args.only, cfg)
            if args.saved_report:
                prior = verify_prior_report(args.saved_report, out, cfg)
        elif path.exists() or path.is_symlink():
            raise FileExistsError(f"Use a fresh output path: {path}")
    if report_path.resolve().is_relative_to(out.resolve()) and (
        report_path.resolve().parent != out.resolve() or report_path.name == "config.json"
        or report_path.suffix != ".json"
    ):
        raise ValueError("A report inside the model directory must be a separate top-level JSON file")
    out.mkdir(parents=True, exist_ok=args.verify_saved)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.touch(exist_ok=False)
    report = {"out_dir": str(out), "fallback": str(base), "config": cfg, "argv": sys.argv,
              "report_path": str(report_path), "status": "in-progress", "verify_saved": args.verify_saved,
              "verification_device": args.verification_device,
              "hift_verification_device": args.hift_verification_device or args.verification_device,
              "versions": {p: version(p) for p in ("coreai-core", "coreai-torch", "torch")},
              "seed": SEED, "probe": "synthetic CFG, t=0.5, two padded tokens", "checks": {}, "assets": {}}
    start = time.perf_counter()
    try:
        checkpoint(report, "read source weights")
        with (mdir / "flow.pt").open("rb") as src:
            report["source_sha256"] = hashlib.file_digest(src, "sha256").hexdigest()
        if prior and prior["source_sha256"] != report["source_sha256"]:
            raise ValueError("Flow weights changed since export")
        report["baseline"] = {s: asset_info(base / f"{s}.aimodel") for s in ("flow_enc", "flow_est")}
        flow = load_flow(mdir, yaml_text)
        export_flow(flow, args.version, args.only, out, report=report, base=base)
        if tuple(cfg["hift_mel_buckets"]) != DEFAULT_HIFT_BUCKETS:
            del flow
            gc.collect()
            report["baseline"]["hift"] = asset_info(base / "hift.aimodel")
            report["hift_probe"] = "synthetic FP32 Mel, N(-5,1), seed=1986+frames, full waveform"
            checkpoint(report, "prepare HiFT")
            with (mdir / "hift.pt").open("rb") as src:
                report["hift_source_sha256"] = hashlib.file_digest(src, "sha256").hexdigest()
            if prior and prior["hift_source_sha256"] != report["hift_source_sha256"]:
                raise ValueError("HiFT weights changed since export")
            probe_mel = None
            if args.hift_probe_mel:
                probe_mel, digest = read_probe_mel(args.hift_probe_mel)
                report["hift_reference"] = {"sha256": digest, "frames": len(probe_mel), "mode": "tiled"}
            hift = load_hyperpyyaml(io.StringIO(yaml_text), overrides={"llm": None, "flow": None})["hift"].eval()
            load_hift_weights(hift, mdir / "hift.pt")
            export_hift(hift_wrapper(hift, is_causal=(args.version == 3)).eval(), out,
                        report=report, base=base, probe_mel=probe_mel)
        # Publish the independent config only once every requested graph has passed.
        for filename in ("llm.aimodel", "hift.aimodel", "flow_est.aimodel", "flow_enc.aimodel",
                         "llm_text_embed.fp16.bin", "llm_speech_embed.fp32.bin", "llm_special_embed.fp32.bin",
                         "flow_rand_noise.fp32.bin", "tokenizer"):
            if not (out / filename).exists():
                source = (base / filename).resolve(strict=True)
                (out / filename).symlink_to(os.path.relpath(source, out), target_is_directory=source.is_dir())
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        report["status"] = "passed-numerical-checks"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        report["peak_rss_bytes_macos"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with report_path.open("w") as dest:
            json.dump(report, dest, indent=2, allow_nan=False)
            dest.write("\n")
        print(f"[report] {report_path}", flush=True)

"""Build a separate CosyVoice LLM with a static prefill entry point and shared weights."""

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from cosyvoice_flow import asset_info, checkpoint, save_graph


SHARED_ASSETS = (
    "flow_enc.aimodel", "flow_est.aimodel", "hift.aimodel", "flow_rand_noise.fp32.bin",
    "tokenizer", "llm_text_embed.fp16.bin", "llm_speech_embed.fp32.bin", "llm_special_embed.fp32.bin",
)


def llm_inputs(x, start, capacity):
    """Absolute RoPE and KV indices, with one additive mask row per query."""
    steps = x.shape[1]
    if start < 0 or steps < 1 or start + steps > capacity:
        raise ValueError("LLM input exceeds KV capacity")
    pos = torch.arange(start, start + steps, dtype=torch.int32)
    future = torch.arange(capacity) > pos[:, None]
    return dict(x=x, pos=pos, attn_mask=future.view(1, 1, steps, capacity).float() * -1e4)


def check_tensor(name, actual, reference, report, *, labels=("step", "block")):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError(f"{name}: unexpected shape or dtype")
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise FloatingPointError(f"{name}: non-finite LLM output")
    delta = actual.float() - reference.float()
    relative = delta.norm() / reference.float().norm().clamp_min(1e-8)
    stats = dict(max_abs=delta.abs().max().item(), mae=delta.abs().mean().item(), relative_l2=relative.item())
    if name.startswith("logits"):
        stats[f"{labels[0]}_argmax"] = reference.argmax().item()
        stats[f"{labels[1]}_argmax"] = actual.argmax().item()
    report["checks"][name] = stats
    if stats["relative_l2"] > report["max_relative_l2"]:
        raise FloatingPointError(f"{name}: {labels[1]} differs from {labels[0]}: {stats}")


@torch.no_grad()
def prefill_probe(model, x, block, width):
    """Capture final-position logits and both caches, releasing all state even on failure."""
    capacity = model.k_cache.shape[2]
    endpoints = (block, 2 * block, 2 * block + 1)
    if width not in (1, block) or x.shape[1] != endpoints[-1] or endpoints[-1] > capacity:
        raise ValueError("Expected two complete prefill blocks and one decode step")

    def reset():
        model.k_cache.zero_()
        model.v_cache.zero_()

    try:
        reset()
        result = {}
        for start in range(0, x.shape[1], width):
            part = x[:, start:start + width]
            end = start + part.shape[1]
            logits = model(**llm_inputs(part, start, capacity))
            if logits.shape != (1, model.llm_decoder.out_features) or logits.dtype != torch.float32:
                raise ValueError(f"Expected FP32 final-position logits, got {logits.shape}/{logits.dtype}")
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"Non-finite logits at position {end - 1}, width {part.shape[1]}")
            if end in endpoints:
                result[f"logits_at_{end - 1}"] = logits.clone()
        for name in ("k_cache", "v_cache"):
            cache = getattr(model, name)
            if cache.dtype != torch.float16 or cache[:, :, x.shape[1]:].count_nonzero():
                raise ValueError(f"Invalid {name} dtype or writes beyond the probe")
            result[name] = cache[:, :, :x.shape[1]].clone()
        return result
    finally:
        reset()


@torch.no_grad()
def verify_prefill(model, x, block, report, *, baseline_step=None):
    """Compare decode and prefill at two offsets and after resumption, optionally against the original graph."""
    # FP16 GEMM may accumulate differently for a single row and a block. Record
    # actual differences, including top-1 changes, and reject large discrepancies.
    report.update(checks={}, max_relative_l2=0.05)
    # Eager execution would otherwise dequantize every weight on every single step.
    with torch.nn.utils.parametrize.cached():
        reference = prefill_probe(model, x, block, 1)
        actual = prefill_probe(model, x, block, block)
    for name, expected in reference.items():
        check_tensor(name, actual[name], expected, report)
    if baseline_step is not None:
        for label, result in (("step", reference), ("block", actual)):
            comparison = dict(checks={}, max_relative_l2=report["max_relative_l2"])
            report[f"{label}_vs_baseline_step"] = comparison
            for name, value in result.items():
                check_tensor(name, value, baseline_step[name], comparison, labels=("baseline_step", label))


def embedding_probe(base, state, cfg, block):
    """Check the linked Swift embeddings against the checkpoint, then use fixed rows for the probe."""
    speech = state["speech_embedding.weight"]
    text = state["llm.model.model.embed_tokens.weight"]
    v3 = cfg["version"] == 3
    special = speech[[6561, 6563]] if v3 else state["llm_embedding.weight"]
    for filename, weight, dtype in (
        ("llm_text_embed.fp16.bin", text, torch.float16),
        ("llm_speech_embed.fp32.bin", speech, torch.float32),
        ("llm_special_embed.fp32.bin", special, torch.float32),
    ):
        path = base / filename
        if path.stat().st_size != weight.numel() * dtype.itemsize:
            raise ValueError(f"Wrong embedding size: {path}")
        data = torch.from_file(str(path), size=weight.numel(), dtype=dtype).view_as(weight)
        for start in range(0, weight.shape[0], 4096):
            if not torch.equal(data[start:start + 4096], weight[start:start + 4096].to(dtype)):
                raise ValueError(f"Baseline embedding differs from checkpoint: {path}")
    ids = [785, 151646, 198, 560, 2321, 311] if v3 else [785, 198, 560, 2321, 311]
    codes = (torch.arange(2 * block + 1 - len(ids) - 2) * 997 + 53) % cfg["speech_token_size"]
    rows = [special[:1].float(), text[ids].half().float(), special[1:2].float(), speech[codes].float()]
    return torch.cat(rows).unsqueeze(0)


def variant_config(ver, base, out, block):
    if block not in (16, 32):
        raise ValueError("Expected a prefill block of 16 or 32")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Use a fresh output directory: {out}")
    protected = [base, *(Path(f".local/coreai/cosyvoice{v}") for v in (2, 3))]
    if any(out.resolve().is_relative_to(path.resolve()) for path in protected):
        raise ValueError("The prefill variant must be outside the baseline directory")
    cfg = json.loads((base / "config.json").read_text())
    if (cfg["version"] != ver or cfg["max_seq_len"] != 512 or cfg["speech_token_size"] != 6561
            or cfg["vocab_out_size"] != (6564 if ver == 2 else 6761)):
        raise ValueError("Incompatible CosyVoice baseline")
    cfg["llm_prefill_block"] = block
    return cfg


def run_prefill_variant(ver, mdir, llm_pt, base, out, block, quantized_llm, *,
                        grouped_attention=False, fuse_projections=False, attention_precision="default"):
    from transformers import Qwen2Config

    cfg = variant_config(ver, base, out, block)
    sources = {name: (base / name).resolve(strict=True) for name in SHARED_ASSETS}
    qcfg = Qwen2Config.from_pretrained(mdir / "CosyVoice-BlankEN", local_files_only=True)
    if (cfg["hidden_size"] != qcfg.hidden_size or cfg["num_layers"] != qcfg.num_hidden_layers
            or cfg["num_kv_heads"] != qcfg.num_key_value_heads
            or cfg["head_dim"] * qcfg.num_attention_heads != qcfg.hidden_size):
        raise ValueError("Baseline config does not match Qwen2 dimensions")
    report_path = out / "llm-export.json"
    report = dict(out_dir=str(out), fallback=str(base), config=cfg, argv=sys.argv, report_path=str(report_path),
                  grouped_attention=grouped_attention, fuse_projections=fuse_projections,
                  attention_precision=attention_precision,
                  baseline=asset_info((base / "llm.aimodel").resolve(strict=True)), status="in-progress",
                  probe="two blocks of fixed checkpoint embeddings plus a decode step, PyTorch INT8 weights / FP16 KV")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    try:
        checkpoint(report, "check source weights and baseline embeddings")
        with llm_pt.open("rb") as src:
            report["source_sha256"] = hashlib.file_digest(src, "sha256").hexdigest()
        state = torch.load(llm_pt, map_location="cpu", weights_only=True, mmap=True)
        if state["llm_decoder.weight"].shape[0] != cfg["vocab_out_size"]:
            raise ValueError("Incompatible LLM vocabulary")
        x = embedding_probe(base, state, cfg, block)
        baseline_step = None
        if grouped_attention or fuse_projections or attention_precision != "default":
            checkpoint(report, "capture original quantized decode_step logits and KV")
            original = quantized_llm(qcfg, state, ver)
            with torch.nn.utils.parametrize.cached():
                baseline_step = prefill_probe(original, x, block, 1)
            del original
            gc.collect()
        checkpoint(report, "quantize LLM")
        llm_q = quantized_llm(qcfg, state, ver, grouped_attention=grouped_attention,
                              fuse_projections=fuse_projections, attention_precision=attention_precision)
        del state
        checkpoint(report, "compare PyTorch single-step and block logits and KV")
        verify_prefill(llm_q, x, block, report, baseline_step=baseline_step)
        checkpoint(report, "convert decode_step and prefill")
        entries = {"decode_step": llm_inputs(x[:, :1], 0, cfg["max_seq_len"]),
                   f"prefill_{block}": llm_inputs(x[:, :block], 0, cfg["max_seq_len"])}
        save_graph(llm_q, entries, ["logits"], out / "llm.aimodel")
        report["asset"] = asset_info(out / "llm.aimodel")
        for name, source in sources.items():
            (out / name).symlink_to(os.path.relpath(source, out), target_is_directory=source.is_dir())
        with (out / "config.json").open("x") as dest:
            json.dump(cfg, dest, indent=2)
            dest.write("\n")
        report["status"] = "passed-pytorch-checks-and-exported"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"[report] {report_path}", flush=True)

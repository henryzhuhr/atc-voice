#!/usr/bin/env python3
"""Export CosyVoice 2 (0.5B) and Fun-CosyVoice 3 (0.5B) to Apple Core AI (.aimodel)."""
import argparse
import io
import json
import logging
import math
import shutil
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from hyperpyyaml import load_hyperpyyaml

_mu = types.ModuleType("matcha.utils")
_mu.__path__ = [str(Path(".local/coreai/CosyVoice/third_party/Matcha-TTS/matcha/utils").resolve())]
_mpy = types.ModuleType("matcha.utils.pylogger")
_mpy.get_pylogger = lambda name=__name__: logging.getLogger(name)
_mu.pylogger = _mpy
sys.modules.update({"matcha.utils": _mu, "matcha.utils.pylogger": _mpy})

sys.path.insert(0, str(Path(".local/coreai/CosyVoice").resolve()))
sys.path.insert(0, str(Path(".local/coreai/CosyVoice/third_party/Matcha-TTS").resolve()))
import cosyvoice.transformer.upsample_encoder as _ue
import cosyvoice.flow.decoder as _fd
import cosyvoice.flow.DiT.dit as _dit
from cosyvoice.utils.mask import add_optional_chunk_mask, subsequent_chunk_mask

from cosyvoice_flow import add_flow_options, export_flow, export_hift, load_flow, load_hift_weights, run_variant, save_graph
from cosyvoice_prefill import llm_inputs, run_prefill_variant


def export_chunk_mask(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk, decoding_chunk_size,
                      static_chunk_size, num_decoding_left_chunks):
    # The upstream eager implementation ends with a data-dependent .item() check.
    # Swift supplies a non-empty valid prefix, hence every row sees at least key 0.
    if not torch.compiler.is_compiling():
        return add_optional_chunk_mask(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk,
                                       decoding_chunk_size, static_chunk_size, num_decoding_left_chunks)
    if use_dynamic_chunk or use_dynamic_left_chunk or decoding_chunk_size or num_decoding_left_chunks != -1:
        raise ValueError("Only static chunks with full left context are supported")
    if static_chunk_size <= 0:
        return masks.bool()
    chunks = subsequent_chunk_mask(xs.shape[1], static_chunk_size, -1, xs.device)
    return masks.bool() & chunks.unsqueeze(0)


_ue.add_optional_chunk_mask = export_chunk_mask
_fd.add_optional_chunk_mask = export_chunk_mask
_dit.add_optional_chunk_mask = export_chunk_mask


# ---------------------------------------------------------------------------
# Helpers: RoPE, RMSNorm, SwiGLU, RealSTFT
# ---------------------------------------------------------------------------

def build_rope_table(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    freqs = pos * inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    return torch.cos(emb), torch.sin(emb)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RealSTFT(nn.Module):
    """Exact real-valued STFT & ISTFT (n_fft=16, hop_length=4, hann) for HiFT."""

    def __init__(self, n_fft: int = 16, hop_length: int = 4):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop_length
        self.n_freqs = n_fft // 2 + 1
        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
        n = torch.arange(n_fft, dtype=torch.float32).unsqueeze(0)
        k = torch.arange(self.n_freqs, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * n / n_fft

        self.register_buffer("fwd_cos", (torch.cos(angles) * win.unsqueeze(0)).unsqueeze(1))
        self.register_buffer("fwd_sin", (-torch.sin(angles) * win.unsqueeze(0)).unsqueeze(1))

        scale = torch.full((self.n_freqs, 1), 2.0 / n_fft, dtype=torch.float32)
        scale[0, 0] = 1.0 / n_fft
        if n_fft % 2 == 0:
            scale[-1, 0] = 1.0 / n_fft
        inv_cos = (torch.cos(angles) * scale * win.unsqueeze(0)).unsqueeze(1)
        inv_sin = (-torch.sin(angles) * scale * win.unsqueeze(0)).unsqueeze(1)
        self.register_buffer("inv_kernel", torch.cat([inv_cos, inv_sin], dim=0))
        self.register_buffer("win_sq", (win * win).view(1, 1, n_fft))

    def transform(self, x: torch.Tensor):
        pad = self.n_fft // 2
        x_pad = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect")
        real = F.conv1d(x_pad, self.fwd_cos, stride=self.hop)
        imag = F.conv1d(x_pad, self.fwd_sin, stride=self.hop)
        return real, imag

    def inverse(self, mag: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        mag = torch.clamp(mag, max=1e2)
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        spec = torch.cat([real, imag], dim=1)
        y = F.conv_transpose1d(spec, self.inv_kernel, stride=self.hop)
        ones = torch.ones((1, 1, mag.shape[-1]), dtype=mag.dtype, device=mag.device)
        w_sum = F.conv_transpose1d(ones, self.win_sq, stride=self.hop).clamp(min=1e-8)
        pad = self.n_fft // 2
        return (y / w_sum)[:, :, pad:-pad].squeeze(1)


# ---------------------------------------------------------------------------
# Component A: Stateful Qwen2.5-0.5B LM
# ---------------------------------------------------------------------------

ATTENTION_PRECISIONS = ("default", "prescale", "fp32")


class Qwen2LayerCoreAI(nn.Module):
    def __init__(self, hidden: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float,
                 *, grouped_attention: bool = False, attention_precision: str = "default"):
        super().__init__()
        if attention_precision not in ATTENTION_PRECISIONS:
            raise ValueError(f"Unknown attention precision: {attention_precision}")
        self.grouped_attention = grouped_attention
        self.attention_precision = attention_precision
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.rep = n_heads // n_kv
        self.scale = 1.0 / math.sqrt(head_dim)
        self.qkv_proj = None
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=True)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=True)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.inter = inter
        self.gate_up_proj = None
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward_step(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     k_slice: torch.Tensor, v_slice: torch.Tensor, idx: torch.Tensor,
                     attn_mask: torch.Tensor):
        steps = x.shape[1]
        h = self.input_layernorm(x)
        if self.qkv_proj is None:
            q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        else:
            kv_width = self.n_kv * self.head_dim
            q, k, v = self.qkv_proj(h).split([self.n_heads * self.head_dim, kv_width, kv_width], dim=-1)
        q = q.view(1, steps, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(1, steps, self.n_kv, self.head_dim).transpose(1, 2)
        v = v.view(1, steps, self.n_kv, self.head_dim).transpose(1, 2)

        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        k_new = k_slice.index_copy(2, idx, k)
        v_new = v_slice.index_copy(2, idx, v)

        if self.grouped_attention:
            # Adjacent Q heads share one KV head. Fold those heads into the
            # matrix rows, restoring the time axis for the per-query causal mask.
            q = q.reshape(1, self.n_kv, self.rep * steps, self.head_dim)
        else:
            k_new = k_new.repeat_interleave(self.rep, dim=1)
            v_new = v_new.repeat_interleave(self.rep, dim=1)
        # An unscaled QK product may overflow FP16 even when its scaled value fits.
        if self.attention_precision == "prescale":
            scores = torch.matmul(q * self.scale, k_new.transpose(-1, -2))
        elif self.attention_precision == "fp32":
            scores = torch.matmul(q.float(), k_new.float().transpose(-1, -2)) * self.scale
        else:
            scores = torch.matmul(q, k_new.transpose(-1, -2)) * self.scale
        if self.grouped_attention:
            scores = scores.reshape(1, self.n_heads, steps, k_new.shape[2])
        probs = torch.softmax((scores + attn_mask).float(), dim=-1).to(x.dtype)
        if self.grouped_attention:
            probs = probs.reshape(1, self.n_kv, self.rep * steps, k_new.shape[2])
        out = torch.matmul(probs, v_new)
        if self.grouped_attention:
            out = out.reshape(1, self.n_heads, steps, self.head_dim)
        attn_out = out.transpose(1, 2).contiguous().view(1, steps, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn_out)
        hn = self.post_attention_layernorm(x)
        if self.gate_up_proj is None:
            gate, up = self.gate_proj(hn), self.up_proj(hn)
        else:
            gate, up = self.gate_up_proj(hn).split([self.inter, self.inter], dim=-1)
        x = x + self.down_proj(F.silu(gate) * up)
        return x, k, v


class CosyVoiceLLMCoreAI(nn.Module):
    def __init__(self, qcfg, vocab_out: int, decoder_bias: bool, max_len: int = 512,
                 *, grouped_attention: bool = False, attention_precision: str = "default"):
        super().__init__()
        self.attention_precision = attention_precision
        self.num_layers = qcfg.num_hidden_layers
        h = qcfg.hidden_size
        nq = qcfg.num_attention_heads
        nkv = qcfg.num_key_value_heads
        if min(h, nq, nkv) <= 0 or nq % nkv or h % (2 * nq):
            raise ValueError("Expected whole groups of Q heads per KV head and an even RoPE head dimension")
        hd = h // nq
        self.layers = nn.ModuleList([
            Qwen2LayerCoreAI(h, qcfg.intermediate_size, nq, nkv, hd, qcfg.rms_norm_eps,
                             grouped_attention=grouped_attention, attention_precision=attention_precision)
            for _ in range(self.num_layers)
        ])
        self.norm = RMSNorm(h, qcfg.rms_norm_eps)
        self.llm_decoder = nn.Linear(h, vocab_out, bias=decoder_bias)

        cos_t, sin_t = build_rope_table(hd, max_len, qcfg.rope_theta)
        self.register_buffer("cos_table", cos_t.half())
        self.register_buffer("sin_table", sin_t.half())
        self.register_buffer("k_cache", torch.zeros(self.num_layers, nkv, max_len, hd, dtype=torch.float16))
        self.register_buffer("v_cache", torch.zeros(self.num_layers, nkv, max_len, hd, dtype=torch.float16))

    def forward(self, x: torch.Tensor, pos: torch.Tensor, attn_mask: torch.Tensor):
        steps = x.shape[1]
        idx = pos.long()
        h = x.half()
        mask = attn_mask.float() if self.attention_precision == "fp32" else attn_mask.half()
        cos = self.cos_table.index_select(0, idx).view(1, 1, steps, -1)
        sin = self.sin_table.index_select(0, idx).view(1, 1, steps, -1)
        ks, vs = [], []
        for i in range(self.num_layers):
            h, k_i, v_i = self.layers[i].forward_step(
                h, cos, sin, self.k_cache[i:i + 1], self.v_cache[i:i + 1], idx, mask
            )
            ks.append(k_i)
            vs.append(v_i)
        self.k_cache.index_copy_(2, idx, torch.cat(ks, dim=0))
        self.v_cache.index_copy_(2, idx, torch.cat(vs, dim=0))
        if steps > 1:
            h = h[:, -1:, :]
        return self.llm_decoder(self.norm(h)).squeeze(1).float()


@torch.no_grad()
def fuse_llm_projections(model):
    """Pack output rows after strict loading. Each [1, 64] INT8 block stays within its original row."""
    def pack(*projections):
        first = projections[0]
        bias = first.bias is not None
        if any((proj.bias is not None) != bias or proj.in_features != first.in_features for proj in projections):
            raise ValueError("Incompatible projection inputs or biases")
        rows = sum(proj.out_features for proj in projections)
        packed = nn.Linear(first.in_features, rows, bias=bias, device="meta")
        packed.weight = nn.Parameter(torch.cat([proj.weight for proj in projections]))
        if bias:
            packed.bias = nn.Parameter(torch.cat([proj.bias for proj in projections]))
        return packed.eval()

    for layer in model.layers:
        layer.qkv_proj = pack(layer.q_proj, layer.k_proj, layer.v_proj)
        layer.gate_up_proj = pack(layer.gate_proj, layer.up_proj)
        del layer.q_proj, layer.k_proj, layer.v_proj, layer.gate_proj, layer.up_proj


def quantized_llm(qcfg, state, ver, *, grouped_attention=False, fuse_projections=False,
                  attention_precision="default"):
    """Use one INT8 per-block-64 model for all static sequence lengths."""
    import coreai_opt.quantization as cq

    vocab_out = state["llm_decoder.weight"].shape[0]
    model = CosyVoiceLLMCoreAI(qcfg, vocab_out, decoder_bias=(ver == 2), max_len=512,
                               grouped_attention=grouped_attention, attention_precision=attention_precision).eval()
    weights = {}
    for k, v in state.items():
        if k.startswith("llm.model.model.layers."):
            name = k[len("llm.model.model."):].replace("self_attn.", "").replace("mlp.", "")
            weights[name] = v
        elif k == "llm.model.model.norm.weight":
            weights["norm.weight"] = v
        elif k.startswith("llm_decoder."):
            weights[k] = v
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if set(missing) != {"cos_table", "sin_table", "k_cache", "v_cache"} or unexpected:
        raise ValueError(f"Unexpected LLM checkpoint keys: missing={missing}, extra={unexpected}")
    model.half()
    if fuse_projections:
        fuse_llm_projections(model)
    w_spec = cq.QuantizationSpec(dtype=torch.int8, granularity={"type": "per_block", "block_size": [1, 64]})
    q_cfg = cq.QuantizerConfig(
        global_config=cq.ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None, op_state_spec={"weight": w_spec}),
        execution_mode=cq.ExecutionMode.EAGER,
    )
    quantizer = cq.Quantizer(model, q_cfg)
    example = llm_inputs(torch.randn(1, 1, qcfg.hidden_size), 0, 512)
    quantizer.prepare(tuple(example.values()))
    llm_q = quantizer.finalize()
    # prepare() ran an eager forward pass. Start each comparison and export with clean states.
    llm_q.k_cache.zero_()
    llm_q.v_cache.zero_()
    return llm_q


# ---------------------------------------------------------------------------
# Component C: HiFT Vocoder Wrapper (RealSTFT + Deterministic SineGen)
# ---------------------------------------------------------------------------

class CoreAIELU(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x > 0, x, self.alpha * (torch.exp(torch.clamp(x, max=0.0)) - 1.0))


def _replace_elu(module: nn.Module):
    for name, child in module.named_children():
        if isinstance(child, nn.ELU):
            setattr(module, name, CoreAIELU(child.alpha))
        else:
            _replace_elu(child)


class HiFTCoreAIWrapper(nn.Module):
    def __init__(self, hift, is_causal: bool):
        super().__init__()
        _replace_elu(hift)
        self.hift = hift
        self.is_causal = is_causal
        self.stft = RealSTFT(n_fft=16, hop_length=4)
        self.hift._stft = self.stft.transform
        self.hift._istft = self.stft.inverse

        gen = torch.Generator().manual_seed(42)
        rand_ini = torch.rand(1, 1, 9, generator=gen)
        rand_ini[:, :, 0] = 0.0
        self.register_buffer("det_rand_ini", rand_ini)
        self.register_buffer("det_noise_tile", torch.randn(1, 4800, 9, generator=gen))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        sg = self.hift.m_source.l_sin_gen
        f0 = self.hift.f0_predictor(mel, finalize=True) if self.is_causal else self.hift.f0_predictor(mel)
        f0_up = self.hift.f0_upsamp(f0.unsqueeze(1)).transpose(1, 2)  # [B, L, 1]
        L = f0_up.shape[1]

        harmonics = torch.arange(1, sg.harmonic_num + 2, dtype=f0_up.dtype, device=f0_up.device).view(1, 1, -1)
        rad_raw = (f0_up * harmonics) / float(sg.sampling_rate)
        rad_values = rad_raw - torch.floor(rad_raw)
        rad_values = torch.cat([rad_values[:, :1, :] + self.det_rand_ini, rad_values[:, 1:, :]], dim=1)

        up_scale = int(getattr(sg, "upsample_scale", 1))
        if up_scale > 1:
            down_size = max(1, L // up_scale)
            rad_down = F.interpolate(rad_values.transpose(1, 2), size=down_size, mode="linear", align_corners=False).transpose(1, 2)
            phase_down = torch.cumsum(rad_down, dim=1) * (2.0 * math.pi)
            if self.is_causal:
                phase = F.interpolate(phase_down.transpose(1, 2) * float(up_scale), size=L, mode="nearest").transpose(1, 2)
            else:
                phase = F.interpolate(phase_down.transpose(1, 2) * float(up_scale), size=L, mode="linear", align_corners=False).transpose(1, 2)
        else:
            phase = torch.cumsum(rad_values, dim=1) * (2.0 * math.pi)

        sine_waves = torch.sin(phase) * sg.sine_amp
        uv = (f0_up > sg.voiced_threshold).float()
        noise_amp = uv * sg.noise_std + (1.0 - uv) * (sg.sine_amp / 3.0)
        reps = (L + 4799) // 4800
        tiled_noise = self.det_noise_tile.repeat(1, reps, 1)[:, :L, :]
        sine_src = sine_waves * uv + noise_amp * tiled_noise

        s = self.hift.m_source.l_tanh(self.hift.m_source.l_linear(sine_src)).transpose(1, 2)
        if self.is_causal:
            return self.hift.decode(x=mel, s=s, finalize=True)
        return self.hift.decode(x=mel, s=s)


# ---------------------------------------------------------------------------
# Main Export
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, choices=[2, 3], required=True)
    ap.add_argument("--only", choices=["all", "meta", "llm", "flow", "flow_enc", "flow_est", "hift"], default="all")
    ap.add_argument("--prefill-block", type=int, choices=[16, 32],
                    help="--only llm --out-dir NEW: add one static prefill graph alongside decode_step")
    ap.add_argument("--grouped-attention", action="store_true",
                    help="with --prefill-block: group query heads for both entry points without expanding KV")
    ap.add_argument("--attention-precision", choices=ATTENTION_PRECISIONS, default="default",
                    help="with --prefill-block: scale Q before the FP16 product (prescale) or use FP32 "
                         "for QK, mask addition and softmax (fp32). KV and value aggregation stay FP16")
    ap.add_argument("--fuse-projections", action="store_true",
                    help="with --prefill-block: pack QKV and gate/up output rows before INT8 quantization")
    ap.add_argument("--base-dir", type=Path, help="reuse non-LLM assets from this compatible CosyVoice export")
    add_flow_options(ap)
    args = ap.parse_args()
    ver = args.version
    only = args.only

    if ver == 2:
        mdir = Path(".local/demo-models/cosyvoice2-0.5b")
        out_dir = Path(".local/coreai/cosyvoice2")
        yaml_path = mdir / "cosyvoice2.yaml"
        llm_pt = mdir / "llm.pt"
    else:
        mdir = Path(".local/demo-models/cosyvoice3-0.5b")
        out_dir = Path(".local/coreai/cosyvoice3")
        yaml_path = mdir / "cosyvoice3.yaml"
        llm_pt = mdir / "llm.rl.pt"

    flow_options = (args.report or args.causal_flow or args.flow_token_buckets or args.flow_est_precision
                    or args.hift_mel_buckets or args.verify_saved or args.saved_report or args.hift_probe_mel
                    or args.hift_verification_device or args.verification_device != "auto")
    if (args.prefill_block or args.base_dir or args.grouped_attention or args.fuse_projections
            or args.attention_precision != "default" or (only == "llm" and args.out_dir)):
        if only != "llm" or not args.out_dir or not args.prefill_block or flow_options:
            ap.error("Use --only llm --prefill-block 16|32 --out-dir NEW [--base-dir BASE] without Flow options")
        return run_prefill_variant(ver, mdir, llm_pt, args.base_dir or out_dir, args.out_dir,
                                   args.prefill_block, quantized_llm, grouped_attention=args.grouped_attention,
                                   fuse_projections=args.fuse_projections, attention_precision=args.attention_precision)

    yaml_text = yaml_path.read_text().split("# gan related module")[0]
    flow_only = only in ("flow", "flow_enc", "flow_est")
    if args.out_dir:
        if not flow_only:
            ap.error("--out-dir is for a standalone Flow variant (--only flow, flow_enc or flow_est)")
        return run_variant(args, mdir, out_dir, yaml_text, hift_wrapper=HiFTCoreAIWrapper)
    if flow_options:
        ap.error("Flow experiments require a fresh --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {"flow_enc", "flow_est"} if only == "flow" else {only}
    if only == "all":
        targets = {"meta", "llm", "flow_enc", "flow_est", "hift"}
    for target in targets:
        path = out_dir / ("config.json" if target == "meta" else f"{target}.aimodel")
        if path.exists() or path.is_symlink():
            ap.error(f"Refusing to overwrite {path}. For a Flow variant use --out-dir.")
    if flow_only:
        flow = load_flow(mdir, yaml_text)
        return export_flow(flow, ver, only, out_dir)

    from transformers import Qwen2Config, Qwen2ForCausalLM
    Qwen2ForCausalLM.from_pretrained = classmethod(lambda cls, p, **kw: cls(Qwen2Config.from_pretrained(p)))
    configs = load_hyperpyyaml(io.StringIO(yaml_text), overrides={"qwen_pretrain_path": str(mdir / "CosyVoice-BlankEN")})

    llm = configs["llm"].eval()
    flow = configs["flow"].eval()
    hift = configs["hift"].eval()

    llm.load_state_dict(torch.load(llm_pt, map_location="cpu", weights_only=True), strict=True)
    flow.load_state_dict(torch.load(mdir / "flow.pt", map_location="cpu", weights_only=True), strict=True)
    load_hift_weights(hift, mdir / "hift.pt")

    # 1. Config, Tokenizer & Binary Embeddings
    qcfg = llm.llm.model.config
    speech_token_size = llm.speech_token_size
    vocab_out = llm.llm_decoder.out_features
    if only in ("all", "meta"):
        (out_dir / "config.json").write_text(json.dumps({
            "version": ver,
            "hidden_size": qcfg.hidden_size,
            "num_layers": int(qcfg.num_hidden_layers),
            "num_kv_heads": int(qcfg.num_key_value_heads),
            "head_dim": int(qcfg.hidden_size // qcfg.num_attention_heads),
            "max_seq_len": 512,
            "speech_token_size": speech_token_size,
            "vocab_out_size": vocab_out,
            "eos_token": int(llm.eos_token),
            "token_mel_ratio": int(flow.token_mel_ratio),
            "sample_rate": 24000,
            "cfg_rate": float(flow.decoder.inference_cfg_rate),
        }, indent=2))
        tok_dir = out_dir / "tokenizer"
        tok_dir.mkdir(exist_ok=True)
        for fn in ("vocab.json", "merges.txt"):
            shutil.copy2(mdir / "CosyVoice-BlankEN" / fn, tok_dir / fn)

        with torch.no_grad():
            te_fp16 = llm.llm.model.model.embed_tokens.weight.half().numpy().astype("<f2")
            (out_dir / "llm_text_embed.fp16.bin").write_bytes(te_fp16.tobytes())
            se_fp32 = llm.speech_embedding.weight.float().numpy().astype("<f4")
            (out_dir / "llm_speech_embed.fp32.bin").write_bytes(se_fp32.tobytes())
            if ver == 2:
                sos_emb = llm.llm_embedding.weight[llm.sos].float()
                task_emb = llm.llm_embedding.weight[llm.task_id].float()
            else:
                sos_emb = llm.speech_embedding.weight[llm.sos].float()
                task_emb = llm.speech_embedding.weight[llm.task_id].float()
            spec_fp32 = torch.stack([sos_emb, task_emb], dim=0).numpy().astype("<f4")
            (out_dir / "llm_special_embed.fp32.bin").write_bytes(spec_fp32.tobytes())
            (out_dir / "flow_rand_noise.fp32.bin").write_bytes(
                flow.decoder.rand_noise[:, :, :1024].float().numpy().astype("<f4").tobytes()
            )
        print(f"[OK] v{ver}: Saved config, tokenizer & embeddings")

    # 2. Export LLM (INT8 per-block-64)
    if only in ("all", "llm"):
        t0 = time.perf_counter()
        llm_q = quantized_llm(qcfg, llm.state_dict(), ver)
        inputs = llm_inputs(torch.randn(1, 1, qcfg.hidden_size), 0, 512)
        save_graph(llm_q, {"decode_step": inputs}, ["logits"], out_dir / "llm.aimodel")
        del llm_q
        print(f"[OK] v{ver}: Saved llm.aimodel in {time.perf_counter() - t0:.1f}s")

    # 3–4. Export the baseline Flow encoder and estimator.
    if only == "all":
        export_flow(flow, ver, "flow", out_dir)

    # 5. Export HiFT
    if only in ("all", "hift"):
        t3 = time.perf_counter()
        hift_wrap = HiFTCoreAIWrapper(hift, is_causal=(ver == 3)).eval()
        with torch.no_grad():
            test_wav = hift_wrap(torch.randn(1, 80, 64))
            assert test_wav.shape == (1, 64 * 480) and torch.isfinite(test_wav).all(), f"HiFT sanity failed: {test_wav.shape}"
        export_hift(hift_wrap, out_dir)
        print(f"[OK] v{ver}: Saved hift.aimodel in {time.perf_counter() - t3:.1f}s")


if __name__ == "__main__":
    main()

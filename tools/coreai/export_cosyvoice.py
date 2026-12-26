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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch import TorchConverter, get_decomp_table
import coreai_opt.quantization as cq
from hyperpyyaml import load_hyperpyyaml

_mu = types.ModuleType("matcha.utils")
_mu.__path__ = [str(Path(".local/coreai/CosyVoice/third_party/Matcha-TTS/matcha/utils").resolve())]
_mpy = types.ModuleType("matcha.utils.pylogger")
_mpy.get_pylogger = lambda name=__name__: logging.getLogger(name)
_mu.pylogger = _mpy
sys.modules.update({"matcha.utils": _mu, "matcha.utils.pylogger": _mpy})

sys.path.insert(0, str(Path(".local/coreai/CosyVoice").resolve()))
sys.path.insert(0, str(Path(".local/coreai/CosyVoice/third_party/Matcha-TTS").resolve()))
from transformers import Qwen2Config, Qwen2ForCausalLM
Qwen2ForCausalLM.from_pretrained = classmethod(lambda cls, p, **kw: cls(Qwen2Config.from_pretrained(p)))

import cosyvoice.transformer.upsample_encoder as _ue
import cosyvoice.flow.decoder as _fd
import cosyvoice.flow.DiT.dit as _dit
_ue.add_optional_chunk_mask = lambda xs, masks, *args, **kwargs: masks.bool()
_fd.add_optional_chunk_mask = lambda xs, masks, *args, **kwargs: masks.bool()
_dit.add_optional_chunk_mask = lambda xs, masks, *args, **kwargs: masks.bool()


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

class Qwen2LayerCoreAI(nn.Module):
    def __init__(self, hidden: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.rep = n_heads // n_kv
        self.scale = 1.0 / math.sqrt(head_dim)
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=True)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=True)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward_step(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     k_slice: torch.Tensor, v_slice: torch.Tensor, idx: torch.Tensor,
                     attn_mask: torch.Tensor):
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(1, 1, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(1, 1, self.n_kv, self.head_dim).transpose(1, 2)

        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        k_new = k_slice.index_copy(2, idx, k)
        v_new = v_slice.index_copy(2, idx, v)

        k_exp = k_new.repeat_interleave(self.rep, dim=1)
        v_exp = v_new.repeat_interleave(self.rep, dim=1)

        scores = torch.matmul(q, k_exp.transpose(-1, -2)) * self.scale + attn_mask
        probs = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        attn_out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(1, 1, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn_out)
        hn = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(hn)) * self.up_proj(hn))
        return x, k, v


class CosyVoiceLLMCoreAI(nn.Module):
    def __init__(self, qcfg, vocab_out: int, decoder_bias: bool, max_len: int = 512):
        super().__init__()
        self.num_layers = qcfg.num_hidden_layers
        h = qcfg.hidden_size
        nq = qcfg.num_attention_heads
        nkv = qcfg.num_key_value_heads
        hd = h // nq
        self.layers = nn.ModuleList([
            Qwen2LayerCoreAI(h, qcfg.intermediate_size, nq, nkv, hd, qcfg.rms_norm_eps)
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
        idx = pos.long()
        h = x.half()
        mask_h = attn_mask.half()
        cos = self.cos_table.index_select(0, idx).view(1, 1, 1, -1)
        sin = self.sin_table.index_select(0, idx).view(1, 1, 1, -1)
        ks, vs = [], []
        for i in range(self.num_layers):
            h, k_i, v_i = self.layers[i].forward_step(
                h, cos, sin, self.k_cache[i:i + 1], self.v_cache[i:i + 1], idx, mask_h
            )
            ks.append(k_i)
            vs.append(v_i)
        self.k_cache.index_copy_(2, idx, torch.cat(ks, dim=0))
        self.v_cache.index_copy_(2, idx, torch.cat(vs, dim=0))
        return self.llm_decoder(self.norm(h)).squeeze(1).float()


# ---------------------------------------------------------------------------
# Component B: Flow Encoder & Estimator Wrappers
# ---------------------------------------------------------------------------

class FlowEncoderWrapper(nn.Module):
    def __init__(self, flow, ver: int):
        super().__init__()
        self.ver = ver
        self.input_embedding = flow.input_embedding
        self.spk_embed_affine_layer = flow.spk_embed_affine_layer
        self.token_mel_ratio = flow.token_mel_ratio
        if ver == 2:
            self.encoder = flow.encoder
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
            h, _ = self.encoder(tok_emb, tok_len, streaming=False)
            h = self.encoder_proj(h)
        else:
            h = self.pre_lookahead_layer(tok_emb)
            h = h.repeat_interleave(self.token_mel_ratio, dim=1)
        return h.transpose(1, 2).contiguous().float(), spk_proj.float()


class FlowEstimatorWrapper(nn.Module):
    def __init__(self, estimator: nn.Module, use_fp16: bool = True):
        super().__init__()
        self.estimator = estimator
        self.use_fp16 = use_fp16

    def forward(self, x: torch.Tensor, mask: torch.Tensor, mu: torch.Tensor,
                t: torch.Tensor, spks: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if self.use_fp16:
            return self.estimator(
                x.half(), mask.half(), mu.half(), t.half(), spks.half(), cond.half(), streaming=False
            ).float()
        return self.estimator(x, mask, mu, t, spks, cond, streaming=False).float()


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
    ap.add_argument("--only", choices=["all", "meta", "llm", "flow_enc", "flow_est", "hift"], default="all")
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

    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml_path.read_text()
    if "# gan related module" in yaml_text:
        yaml_text = yaml_text.split("# gan related module")[0]
    configs = load_hyperpyyaml(io.StringIO(yaml_text), overrides={"qwen_pretrain_path": str(mdir / "CosyVoice-BlankEN")})

    llm = configs["llm"].eval()
    flow = configs["flow"].eval()
    hift = configs["hift"].eval()

    llm.load_state_dict(torch.load(llm_pt, map_location="cpu", weights_only=True), strict=True)
    flow.load_state_dict(torch.load(mdir / "flow.pt", map_location="cpu", weights_only=True), strict=True)
    hift_sd = {k: v for k, v in torch.load(mdir / "hift.pt", map_location="cpu", weights_only=True).items() if "disc" not in k}
    hift.load_state_dict(hift_sd, strict=True)
    from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations
    for m in hift.modules():
        if is_parametrized(m, "weight"):
            remove_parametrizations(m, "weight")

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

    decomp = get_decomp_table()
    w_spec = cq.QuantizationSpec(dtype=torch.int8, granularity={"type": "per_block", "block_size": [1, 64]})
    q_cfg = cq.QuantizerConfig(
        global_config=cq.ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None, op_state_spec={"weight": w_spec}),
        execution_mode=cq.ExecutionMode.EAGER,
    )

    # 2. Export LLM (INT8 per-block-64)
    if only in ("all", "llm"):
        t0 = time.perf_counter()
        llm_core = CosyVoiceLLMCoreAI(qcfg, vocab_out, decoder_bias=(ver == 2), max_len=512).eval()
        l_sd = {}
        for k, v in llm.state_dict().items():
            if k.startswith("llm.model.model.layers."):
                nk = k[len("llm.model.model."):].replace("self_attn.", "").replace("mlp.", "")
                l_sd[nk] = v
            elif k == "llm.model.model.norm.weight":
                l_sd["norm.weight"] = v
            elif k.startswith("llm_decoder."):
                l_sd[k] = v
        llm_core.load_state_dict(l_sd, strict=False)
        llm_core.half()

        ex_l = (torch.randn(1, 1, qcfg.hidden_size), torch.tensor([0], dtype=torch.int32), torch.zeros(1, 1, 1, 512))
        ql = cq.Quantizer(llm_core, q_cfg)
        ql.prepare(ex_l)
        llm_q = ql.finalize()
        ep_l = torch.export.export(llm_q, ex_l).run_decompositions(decomp)
        TorchConverter().add_exported_program(
            ep_l, input_names=["x", "pos", "attn_mask"], output_names=["logits"], entrypoint_name="decode_step"
        ).to_coreai().save_asset(out_dir / "llm.aimodel")
        print(f"[OK] v{ver}: Saved llm.aimodel in {time.perf_counter() - t0:.1f}s")

    # 3. Export Flow Encoder
    if only in ("all", "flow_enc"):
        t1 = time.perf_counter()
        fenc = FlowEncoderWrapper(flow, ver).eval()
        fenc_conv = TorchConverter()
        for T_tok in (256, 384):
            ex_fe = (torch.zeros((1, T_tok), dtype=torch.int32), torch.ones((1, T_tok), dtype=torch.float32), torch.randn(1, 192))
            ep_fe = torch.export.export(fenc, ex_fe).run_decompositions(decomp)
            fenc_conv.add_exported_program(
                ep_fe, input_names=["tokens", "token_mask", "spk_emb"], output_names=["mu", "spk_proj"], entrypoint_name=f"enc_{T_tok}"
            )
        fenc_conv.to_coreai().save_asset(out_dir / "flow_enc.aimodel")
        print(f"[OK] v{ver}: Saved flow_enc.aimodel in {time.perf_counter() - t1:.1f}s")

    # 4. Export Flow Estimator (unquantized FP16 for v2 U-Net, FP32 for v3 DiT)
    if only in ("all", "flow_est"):
        t2 = time.perf_counter()
        use_fp16 = (ver == 2)
        fest = FlowEstimatorWrapper(flow.decoder.estimator, use_fp16=use_fp16).eval()
        if use_fp16:
            fest = fest.half()
        fest_conv = TorchConverter()
        for L_mel in (512, 768):
            ex_est = (
                torch.randn(2, 80, L_mel), torch.ones(2, 1, L_mel), torch.randn(2, 80, L_mel),
                torch.zeros(2), torch.randn(2, 80), torch.randn(2, 80, L_mel)
            )
            ep_est = torch.export.export(fest, ex_est).run_decompositions(decomp)
            fest_conv.add_exported_program(
                ep_est, input_names=["x", "mask", "mu", "t", "spks", "cond"], output_names=["dphi_dt"], entrypoint_name=f"est_{L_mel}"
            )
        fest_conv.to_coreai().save_asset(out_dir / "flow_est.aimodel")
        print(f"[OK] v{ver}: Saved flow_est.aimodel ({'fp16' if use_fp16 else 'fp32'}) in {time.perf_counter() - t2:.1f}s")

    # 5. Export HiFT
    if only in ("all", "hift"):
        t3 = time.perf_counter()
        hift_wrap = HiFTCoreAIWrapper(hift, is_causal=(ver == 3)).eval()
        with torch.no_grad():
            test_wav = hift_wrap(torch.randn(1, 80, 64))
            assert test_wav.shape == (1, 64 * 480) and torch.isfinite(test_wav).all(), f"HiFT sanity failed: {test_wav.shape}"
        hift_conv = TorchConverter()
        for L_mel in (256, 512):
            ex_h = (torch.randn(1, 80, L_mel),)
            ep_h = torch.export.export(hift_wrap, ex_h).run_decompositions(decomp)
            hift_conv.add_exported_program(
                ep_h, input_names=["mel"], output_names=["audio"], entrypoint_name=f"hift_{L_mel}"
            )
        hift_conv.to_coreai().save_asset(out_dir / "hift.aimodel")
        print(f"[OK] v{ver}: Saved hift.aimodel in {time.perf_counter() - t3:.1f}s")


if __name__ == "__main__":
    main()

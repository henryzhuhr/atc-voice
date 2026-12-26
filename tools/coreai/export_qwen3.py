#!/usr/bin/env python3
"""Export Qwen3-TTS 12Hz 0.6B CustomVoice to Apple Core AI (.aimodel)."""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coreai_torch import TorchConverter, get_decomp_table
import coreai_opt.quantization as cq
from safetensors import safe_open


# ---------------------------------------------------------------------------
# MLX 8-bit Affine Dequantization
# ---------------------------------------------------------------------------

def dequantize_mlx_affine(w_u32: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    # w_u32: [out, in // 4] uint32, scales/biases: [out, in // group_size]
    w_i32 = w_u32.to(torch.int64)
    b0 = (w_i32 & 0xFF).to(torch.float32)
    b1 = ((w_i32 >> 8) & 0xFF).to(torch.float32)
    b2 = ((w_i32 >> 16) & 0xFF).to(torch.float32)
    b3 = ((w_i32 >> 24) & 0xFF).to(torch.float32)
    u8 = torch.stack([b0, b1, b2, b3], dim=-1).reshape(w_u32.shape[0], -1)  # [out, in]
    out_dim, in_dim = u8.shape
    u8_g = u8.view(out_dim, in_dim // group_size, group_size)
    s_g = scales.float().unsqueeze(-1)
    b_g = biases.float().unsqueeze(-1)
    return (u8_g * s_g + b_g).reshape(out_dim, in_dim)


def load_dequantized_dict(safetensors_path: Path, group_size: int = 64, *,
                          attention_only: bool = False, predictor_only: bool = False) -> dict[str, torch.Tensor]:
    raw = {}
    with safe_open(str(safetensors_path), framework="pt") as f:
        for k in f.keys():
            if predictor_only and not k.startswith("talker.code_predictor."):
                continue
            if attention_only and k.startswith(("talker.model.text_embedding.", "talker.text_projection.", "talker.model.codec_embedding.")):
                continue
            raw[k] = f.get_tensor(k)

    out = {}
    skip = set()
    for k in raw:
        if k.endswith(".scales"):
            base = k[:-len(".scales")]
            wk = base + ".weight"
            bk = base + ".biases"
            if wk in raw and bk in raw:
                out[wk] = dequantize_mlx_affine(raw[wk], raw[k], raw[bk], group_size)
                skip.update((k, wk, bk))
    for k, v in raw.items():
        if k not in skip:
            out[k] = v.float()
    return out


# ---------------------------------------------------------------------------
# Shared RoPE & Norm Helpers
# ---------------------------------------------------------------------------

def build_rope_table(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    freqs = pos * inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)  # [max_len, head_dim]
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


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, down_scale: float = 1.0):
        super().__init__()
        self.down_scale = down_scale
        self.inter = inter
        self.gate_up_proj = None
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj is None:
            gate = F.silu(self.gate_proj(x))
            up = self.up_proj(x)
        else:
            gate, up = self.gate_up_proj(x).split([self.inter, self.inter], dim=-1)
            gate = F.silu(gate)
        if self.down_scale != 1:
            # The down projection is bias-free. Reduce the range before the
            # float16 matmul and undo that power-of-two scale in the FP32 residual.
            product = gate.float() * (up.float() / self.down_scale)
            return self.down_proj(product.half()).float() * self.down_scale
        return self.down_proj(gate * up)


# ---------------------------------------------------------------------------
# Component A: Stateful 28-Layer Talker
# ---------------------------------------------------------------------------

class TalkerLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.rep = n_heads // n_kv
        self.scale = 1.0 / math.sqrt(head_dim)
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = SwiGLUMLP(hidden, inter)

    def forward_step(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     k_slice: torch.Tensor, v_slice: torch.Tensor, idx: torch.Tensor,
                     attn_mask: torch.Tensor):
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(1, 1, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(1, 1, self.n_kv, self.head_dim)).transpose(1, 2)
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
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, k, v


class Qwen3TalkerCoreAI(nn.Module):
    def __init__(self, tc: dict, max_len: int = 256):
        super().__init__()
        self.num_layers = tc["num_hidden_layers"]
        h = tc["hidden_size"]
        inter = tc["intermediate_size"]
        nq = tc["num_attention_heads"]
        nkv = tc["num_key_value_heads"]
        hd = tc["head_dim"]
        eps = tc["rms_norm_eps"]

        self.layers = nn.ModuleList([TalkerLayer(h, inter, nq, nkv, hd, eps) for _ in range(self.num_layers)])
        self.norm = RMSNorm(h, eps)
        self.codec_head = nn.Linear(h, tc["vocab_size"], bias=False)

        cos_t, sin_t = build_rope_table(hd, max_len, tc["rope_theta"])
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

        h_norm = self.norm(h)
        logits = self.codec_head(h_norm).squeeze(1).float()
        return logits, h_norm.float()


# ---------------------------------------------------------------------------
# Component B: Fused 15-Step CodePredictor
# ---------------------------------------------------------------------------

class CodePredictorLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float,
                 compute_dtype: torch.dtype, down_scale: float):
        super().__init__()
        self.compute_dtype = compute_dtype
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.rep = n_heads // n_kv
        self.scale = 1.0 / math.sqrt(head_dim)
        self.qkv_proj = None
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = SwiGLUMLP(hidden, inter, down_scale)

    def forward_func(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     k_in: torch.Tensor | None, v_in: torch.Tensor | None, causal: bool):
        B, T, _ = x.shape
        h = self.input_layernorm(x).to(self.compute_dtype)
        if self.qkv_proj is None:
            q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        else:
            kv_width = self.n_kv * self.head_dim
            q, k, v = self.qkv_proj(h).split([self.n_heads * self.head_dim, kv_width, kv_width], dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.n_kv, self.head_dim)).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)

        q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
        k = k * cos.unsqueeze(1) + rotate_half(k) * sin.unsqueeze(1)

        if k_in is not None:
            k = torch.cat([k_in, k], dim=2)
            v = torch.cat([v_in, v], dim=2)

        # For a single position, adjacent query heads sharing a KV head can
        # occupy the rows of one matmul. Leave the two-token causal mask intact.
        grouped = self.qkv_proj is not None and T == 1
        if grouped:
            q = q.reshape(B, self.n_kv, self.rep, self.head_dim)
            k_exp, v_exp = k, v
        else:
            k_exp = k.repeat_interleave(self.rep, dim=1)
            v_exp = v.repeat_interleave(self.rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-1, -2)) * self.scale
        if causal and T > 1:
            mask = torch.triu(torch.full((T, k_exp.shape[2]), -1e4, dtype=self.compute_dtype, device=x.device), diagonal=1)
            scores = scores + mask.unsqueeze(0).unsqueeze(0)
        probs = torch.softmax(scores.float(), dim=-1).to(self.compute_dtype)
        out = torch.matmul(probs, v_exp)
        if grouped:
            out = out.reshape(B, self.n_heads, T, self.head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.post_attention_layernorm(x).to(self.compute_dtype))
        return x, k, v


class Qwen3CodePredictorCoreAI(nn.Module):
    def __init__(self, cp_cfg: dict, talker_hidden: int, mixed: bool = False):
        super().__init__()
        # Keep residuals in float32. With a real Talker hidden state the third
        # SwiGLU gate * up product reaches ~155k, beyond float16's 65504 limit.
        self.compute_dtype = torch.float16 if mixed else torch.float32
        self.num_layers = cp_cfg["num_hidden_layers"]
        self.num_steps = cp_cfg["num_code_groups"] - 1
        h = cp_cfg["hidden_size"]
        inter = cp_cfg["intermediate_size"]
        nq = cp_cfg["num_attention_heads"]
        nkv = cp_cfg["num_key_value_heads"]
        hd = cp_cfg["head_dim"]
        eps = cp_cfg["rms_norm_eps"]
        vocab = cp_cfg["vocab_size"]

        self.codec_embedding = nn.ModuleList([nn.Embedding(vocab, talker_hidden) for _ in range(self.num_steps)])
        self.layers = nn.ModuleList([
            CodePredictorLayer(h, inter, nq, nkv, hd, eps, self.compute_dtype,
                               down_scale=16.0 if mixed and index == 2 else 1.0)
            for index in range(self.num_layers)
        ])
        self.norm = RMSNorm(h, eps)
        self.lm_head = nn.ModuleList([nn.Linear(h, vocab, bias=False) for _ in range(self.num_steps)])

        cos_t, sin_t = build_rope_table(hd, 16, cp_cfg["rope_theta"])
        self.register_buffer("cos_table", cos_t.unsqueeze(0))  # [1, 16, hd]
        self.register_buffer("sin_table", sin_t.unsqueeze(0))

    def forward(self, code_hidden: torch.Tensor, code0_embed: torch.Tensor, gumbel: torch.Tensor):
        # code_hidden, code0_embed: [1, 1, H] fp32; gumbel: [15, vocab] fp32
        ks = [None] * self.num_layers
        vs = [None] * self.num_layers
        codes = []
        embed_sum = None
        offset = 0

        for step in range(self.num_steps):
            if step == 0:
                x = torch.cat([code_hidden, code0_embed], dim=1)
            else:
                prev_emb = self.codec_embedding[step - 1](codes[step - 1]).float()
                embed_sum = prev_emb if embed_sum is None else (embed_sum + prev_emb)
                x = prev_emb

            seq_len = x.shape[1]
            cos = self.cos_table[:, offset:offset + seq_len, :]
            sin = self.sin_table[:, offset:offset + seq_len, :]
            for l in range(self.num_layers):
                x, ks[l], vs[l] = self.layers[l].forward_func(x, cos, sin, ks[l], vs[l], causal=(seq_len > 1))
            offset += seq_len

            last_h = self.norm(x[:, -1:, :]).to(self.compute_dtype)
            logits = self.lm_head[step](last_h).squeeze(1).float()  # [1, vocab]
            next_code = torch.argmax(logits + gumbel[step:step + 1, :], dim=-1, keepdim=True).to(torch.int32)
            codes.append(next_code)

        last_emb = self.codec_embedding[self.num_steps - 1](codes[-1])
        total_emb = (embed_sum + last_emb).float()
        all_res = torch.cat(codes, dim=1)  # [1, 15] int32
        return all_res, total_emb


def fuse_predictor(cp: Qwen3CodePredictorCoreAI) -> None:
    """Pack output rows after strict checkpoint loading, before [1, 64] quantization."""
    def pack(*projections: nn.Linear) -> nn.Linear:
        if any(proj.bias is not None for proj in projections):
            raise ValueError("Predictor fusion requires bias-free projections")
        weight = torch.cat([proj.weight.detach() for proj in projections], dim=0)
        # Install the existing rows without allocating another random matrix.
        packed = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
        packed.weight = nn.Parameter(weight)
        return packed.eval()

    for layer in cp.layers:
        layer.qkv_proj = pack(layer.q_proj, layer.k_proj, layer.v_proj)
        del layer.q_proj, layer.k_proj, layer.v_proj
        mlp = layer.mlp
        mlp.gate_up_proj = pack(mlp.gate_proj, mlp.up_proj)
        del mlp.gate_proj, mlp.up_proj


# ---------------------------------------------------------------------------
# Component C: Causal SpeechDecoder (FP32 source graph)
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int, stride: int = 1, dilation: int = 1, groups: int = 1):
        super().__init__()
        self.pad_amt = (k - 1) * dilation + 1 - stride
        self.conv = nn.Conv1d(in_c, out_c, k, stride=stride, padding=0, dilation=dilation, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_amt > 0:
            x = F.pad(x, (self.pad_amt, 0))
        return self.conv(x)


class CausalTransposeConv1d(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int, stride: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_c, out_c, k, stride=stride, padding=0)
        self.trim_right = k - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.trim_right > 0:
            y = y[:, :, :-self.trim_right]
        return y


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.register_buffer("exp_alpha", torch.ones(1, channels, 1))
        self.register_buffer("inv_beta", torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.sin(x * self.exp_alpha)
        return x + self.inv_beta * (s * s)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x).transpose(1, 2)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h)))) * self.gamma
        return x + h.transpose(1, 2)


class DecoderResUnit(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConv1d(dim, dim, 7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConv1d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class DecoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, up_rate: int):
        super().__init__()
        self.act = SnakeBeta(in_dim)
        self.upsample = CausalTransposeConv1d(in_dim, out_dim, 2 * up_rate, up_rate)
        self.res1 = DecoderResUnit(out_dim, 1)
        self.res2 = DecoderResUnit(out_dim, 3)
        self.res3 = DecoderResUnit(out_dim, 9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res3(self.res2(self.res1(self.upsample(self.act(x)))))


class DecoderTransformerLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = cfg["hidden_size"]
        nq = cfg["num_attention_heads"]
        nkv = cfg["num_key_value_heads"]
        hd = cfg["head_dim"]
        self.nq, self.nkv, self.hd = nq, nkv, hd
        self.scale = 1.0 / math.sqrt(hd)
        self.q_proj = nn.Linear(h, nq * hd, bias=cfg["attention_bias"])
        self.k_proj = nn.Linear(h, nkv * hd, bias=cfg["attention_bias"])
        self.v_proj = nn.Linear(h, nkv * hd, bias=cfg["attention_bias"])
        self.o_proj = nn.Linear(nq * hd, h, bias=cfg["attention_bias"])
        self.input_layernorm = RMSNorm(h, cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(h, cfg["rms_norm_eps"])
        self.mlp = SwiGLUMLP(h, cfg["intermediate_size"])
        self.attn_scale = nn.Parameter(torch.ones(h) * cfg["layer_scale_initial_scale"])
        self.mlp_scale = nn.Parameter(torch.ones(h) * cfg["layer_scale_initial_scale"])

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.nq, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
        k = k * cos.unsqueeze(1) + rotate_half(k) * sin.unsqueeze(1)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale + mask
        probs = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, self.nq * self.hd)
        x = x + self.attn_scale * self.o_proj(out)
        x = x + self.mlp_scale * self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3SpeechDecoderCoreAI(nn.Module):
    def __init__(self, dc: dict):
        super().__init__()
        self.n_q_sem = dc["num_semantic_quantizers"]
        self.n_q = dc["num_quantizers"]
        vq_dim = dc["codebook_dim"] // 2
        self.rvq_first_embs = nn.ModuleList([nn.Embedding(dc["codebook_size"], vq_dim) for _ in range(self.n_q_sem)])
        self.rvq_rest_embs = nn.ModuleList([nn.Embedding(dc["codebook_size"], vq_dim) for _ in range(self.n_q - self.n_q_sem)])
        self.rvq_first_proj = nn.Conv1d(vq_dim, dc["codebook_dim"], 1, bias=False)
        self.rvq_rest_proj = nn.Conv1d(vq_dim, dc["codebook_dim"], 1, bias=False)

        self.pre_conv = CausalConv1d(dc["codebook_dim"], dc["latent_dim"], 3)
        self.tf_in = nn.Linear(dc["latent_dim"], dc["hidden_size"])
        self.tf_layers = nn.ModuleList([DecoderTransformerLayer(dc) for _ in range(dc["num_hidden_layers"])])
        self.tf_norm = RMSNorm(dc["hidden_size"], dc["rms_norm_eps"])
        self.tf_out = nn.Linear(dc["hidden_size"], dc["latent_dim"])
        self.sliding_window = dc["sliding_window"]

        cos_t, sin_t = build_rope_table(dc["head_dim"], 256, dc["rope_theta"])
        self.register_buffer("cos_table", cos_t.unsqueeze(0))
        self.register_buffer("sin_table", sin_t.unsqueeze(0))

        self.upsample = nn.ModuleList([
            nn.Sequential(CausalTransposeConv1d(dc["latent_dim"], dc["latent_dim"], f, f), ConvNeXtBlock(dc["latent_dim"]))
            for f in dc["upsampling_ratios"]
        ])
        self.init_conv = CausalConv1d(dc["latent_dim"], dc["decoder_dim"], 7)
        self.blocks = nn.ModuleList([
            DecoderBlock(dc["decoder_dim"] >> i, dc["decoder_dim"] >> (i + 1), r)
            for i, r in enumerate(dc["upsample_rates"])
        ])
        final_dim = dc["decoder_dim"] >> len(dc["upsample_rates"])
        self.output_snake = SnakeBeta(final_dim)
        self.output_conv = CausalConv1d(final_dim, 1, 7)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: [1, 16, T] int32
        q1 = sum(self.rvq_first_embs[i](codes[:, i, :]) for i in range(self.n_q_sem)).transpose(1, 2)
        q2 = sum(self.rvq_rest_embs[i](codes[:, self.n_q_sem + i, :]) for i in range(self.n_q - self.n_q_sem)).transpose(1, 2)
        h = self.rvq_first_proj(q1) + self.rvq_rest_proj(q2)  # [1, 512, T]
        h = self.pre_conv(h).transpose(1, 2)  # [1, T, 1024]

        T = h.shape[1]
        x = self.tf_in(h)
        r = torch.arange(T, device=x.device)
        allowed = (r.unsqueeze(0) <= r.unsqueeze(1)) & ((r.unsqueeze(1) - r.unsqueeze(0)) < self.sliding_window)
        mask = torch.where(allowed, torch.zeros(T, T, dtype=x.dtype, device=x.device), torch.full((T, T), -1e4, dtype=x.dtype, device=x.device)).unsqueeze(0).unsqueeze(0)
        cos = self.cos_table[:, :T, :].to(x.dtype)
        sin = self.sin_table[:, :T, :].to(x.dtype)
        for layer in self.tf_layers:
            x = layer(x, cos, sin, mask)
        h = self.tf_out(self.tf_norm(x)).transpose(1, 2)  # [1, 1024, T]

        for u in self.upsample:
            h = u(h)
        h = self.init_conv(h)
        for b in self.blocks:
            h = b(h)
        wav = self.output_conv(self.output_snake(h)).squeeze(1)
        return torch.clamp(wav.float(), -1.0, 1.0)


# ---------------------------------------------------------------------------
# Weight Loading & Export
# ---------------------------------------------------------------------------

def load_ar_weights(talker: Qwen3TalkerCoreAI | None, cp: Qwen3CodePredictorCoreAI, weights: dict[str, torch.Tensor]):
    """Both exported layer classes own the attention projections directly.

    A permissive load with the checkpoint's extra self_attn level leaves all
    33 attention modules at initialization. Only RoPE and empty KV are local.
    """
    t_sd = {}
    cp_sd = {name: getattr(cp, name) for name in ("cos_table", "sin_table")}
    for key, value in weights.items():
        if key.startswith("talker.model.layers.") or key == "talker.model.norm.weight":
            t_sd[key.removeprefix("talker.model.").replace(".self_attn.", ".")] = value
        elif key == "talker.codec_head.weight":
            t_sd["codec_head.weight"] = value
        elif key.startswith("talker.code_predictor.model."):
            cp_sd[key.removeprefix("talker.code_predictor.model.").replace(".self_attn.", ".")] = value
        elif key.startswith("talker.code_predictor.lm_head."):
            cp_sd[key.removeprefix("talker.code_predictor.")] = value
    if talker is not None:
        for name in ("cos_table", "sin_table", "k_cache", "v_cache"):
            t_sd[name] = getattr(talker, name)
        talker.load_state_dict(t_sd, strict=True)
        print(f"[OK] Strictly loaded {len(t_sd)-4} Talker tensors")
    cp.load_state_dict(cp_sd, strict=True)
    print(f"[OK] Strictly loaded {len(cp_sd)-2} CodePredictor tensors (matmul={cp.compute_dtype}, FP32 residual)")


def export_tables(out_dir: Path, w: dict[str, torch.Tensor]):
    with torch.no_grad():
        te = w["talker.model.text_embedding.weight"]
        fc1_w, fc1_b = w["talker.text_projection.linear_fc1.weight"], w["talker.text_projection.linear_fc1.bias"]
        fc2_w, fc2_b = w["talker.text_projection.linear_fc2.weight"], w["talker.text_projection.linear_fc2.bias"]
        with (out_dir / "qwen3_text_proj.fp16.bin").open("wb") as f:
            for i in range(0, te.shape[0], 4096):
                h = F.silu(F.linear(te[i:i + 4096], fc1_w, fc1_b))
                F.linear(h, fc2_w, fc2_b).half().numpy().astype("<f2").tofile(f)
        w["talker.model.codec_embedding.weight"].float().numpy().astype("<f4").tofile(out_dir / "qwen3_codec_embed.fp32.bin")
    print("[OK] Saved qwen3_text_proj.fp16.bin & qwen3_codec_embed.fp32.bin")


def check_tables(model_dir: Path, table_dir: Path, cfg: dict, corpus: Path | None = None):
    """Check a reused lookup table using NumPy's byte view, independent of the exporter's bit shifts."""
    tc = cfg["talker_config"]
    rows = {cfg[key] for key in ("im_start_token_id", "assistant_token_id", "tts_bos_token_id",
                                 "tts_eos_token_id", "tts_pad_token_id")}
    rows.add(198)  # newline ending the assistant role
    if corpus is not None:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        for item in json.loads(corpus.read_text())["entries"]:
            rows.update(tokenizer.encode(item["text"]).ids)
    rows = sorted(rows)

    with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
        def linear(x: np.ndarray, layer: int) -> np.ndarray:
            key = f"talker.text_projection.linear_fc{layer}."
            packed = f.get_tensor(key + "weight").numpy()
            values = packed.view(np.uint8).reshape(packed.shape[0], -1, 64)
            scales = f.get_tensor(key + "scales").float().numpy()
            biases = f.get_tensor(key + "biases").float().numpy()
            weights = values * scales[:, :, None] + biases[:, :, None]
            return x @ weights.reshape(packed.shape[0], -1).T + f.get_tensor(key + "bias").float().numpy()

        embedding = f.get_slice("talker.model.text_embedding.weight")
        h = linear(np.stack([embedding[i].float().numpy() for i in rows]), 1)
        expected = linear(h / (1 + np.exp(-h)), 2)
        actual = np.memmap(table_dir / "qwen3_text_proj.fp16.bin", mode="r", dtype="<f2",
                           shape=(tc["text_vocab_size"], tc["hidden_size"]))[rows].astype(np.float32)
        np.testing.assert_allclose(actual, expected, rtol=6e-4, atol=1e-5, equal_nan=False)
        codec = f.get_tensor("talker.model.codec_embedding.weight").float().numpy()
        np.testing.assert_array_equal(np.fromfile(table_dir / "qwen3_codec_embed.fp32.bin", dtype="<f4"),
                                      codec.reshape(-1))
        diff = actual - expected
        cosine = (actual * expected).sum(1) / np.sqrt((actual**2).sum(1) * (expected**2).sum(1))
        print(json.dumps({"text_rows": len(rows), "max_abs": float(np.abs(diff).max()),
                          "rmse": float(np.sqrt(np.mean(diff**2))), "cosine_min": float(cosine.min()),
                          "codec_rows_exact": len(codec)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path.home() / ".cache/huggingface/hub/mlx-audio/mlx-community_Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"))
    ap.add_argument("--out-dir", default=".local/coreai/qwen3-v3-mixed")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check-tables", action="store_true",
                      help="Compare corpus text projections and all codec rows against the source, without exporting")
    mode.add_argument("--attention-only", action="store_true",
                    help="Rebuild Talker and CodePredictor in a fresh directory, reusing the same checkpoint's tables and speech decoder")
    mode.add_argument("--predictor-only", action="store_true",
                      help="Reuse a strict Talker export from --reuse-dir and rebuild the CodePredictor")
    mode.add_argument("--decoder-only", action="store_true",
                      help="Reuse a v3 Talker and CodePredictor, rebuilding only the decoder with 32/64/128/192-frame buckets")
    ap.add_argument("--predictor-precision", choices=("fp32", "mixed"), default="mixed",
                    help="mixed uses FP16 predictor matmuls and FP32 residuals, with the third SwiGLU rescaled")
    ap.add_argument("--fuse-predictor", action="store_true",
                    help="Pack Q/K/V and gate/up projections and group single-token attention in the predictor")
    ap.add_argument("--reuse-dir", type=Path, default=Path(".local/coreai"))
    args = ap.parse_args()
    if args.fuse_predictor and (args.check_tables or args.decoder_only):
        ap.error("--fuse-predictor requires a predictor export")

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)

    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["talker_config"]
    if (cfg["tts_model_type"], cfg["tts_model_size"], cfg["quantization"]) != (
        "custom_voice", "0b6", {"bits": 8, "group_size": 64, "mode": "affine"}
    ):
        ap.error("Expected the MLX 0.6B CustomVoice affine 8-bit, group-size 64 checkpoint")
    if args.check_tables:
        corpus = Path(__file__).resolve().parents[2] / "Resources/corpus.v1.json"
        check_tables(model_dir, out_dir, cfg, corpus)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save Swift config + tokenizer
    swift_config = {
        "im_start_token_id": cfg["im_start_token_id"],
        "im_end_token_id": cfg["im_end_token_id"],
        "tts_bos_token_id": cfg["tts_bos_token_id"],
        "tts_eos_token_id": cfg["tts_eos_token_id"],
        "tts_pad_token_id": cfg["tts_pad_token_id"],
        "codec_bos_id": tc["codec_bos_id"],
        "codec_eos_token_id": tc["codec_eos_token_id"],
        "codec_pad_id": tc["codec_pad_id"],
        "codec_think_id": tc["codec_think_id"],
        "codec_nothink_id": tc["codec_nothink_id"],
        "codec_think_bos_id": tc["codec_think_bos_id"],
        "codec_think_eos_id": tc["codec_think_eos_id"],
        "vocab_size": tc["vocab_size"],
        "cp_vocab_size": tc["code_predictor_config"]["vocab_size"],
        "spk_id": tc["spk_id"],
        "codec_language_id": tc["codec_language_id"],
        "spk_is_dialect": tc["spk_is_dialect"],
    }
    config_path = out_dir / "qwen3_config.json"
    reuse = args.attention_only or args.predictor_only or args.decoder_only
    buckets = [32, 64, 128]
    if reuse:
        if out_dir.resolve() == args.reuse_dir.resolve() or any(out_dir.glob("qwen3_*")):
            ap.error("Partial export needs a fresh --out-dir to preserve the previous export")
        old = json.loads((args.reuse_dir / "qwen3_config.json").read_text())
        if any(old.get(key) != value for key, value in swift_config.items()):
            ap.error("Incompatible config in --reuse-dir")
        if args.predictor_only and old.get("export_version") not in (2, 3):
            ap.error("--predictor-only requires a strict Talker export in --reuse-dir")
        if args.decoder_only and old.get("export_version") != 3:
            ap.error("--decoder-only requires a v3 Talker and CodePredictor export in --reuse-dir")
        check_tables(model_dir, args.reuse_dir, cfg)
        if args.predictor_only or args.decoder_only:
            name = "qwen3_talker.aimodel"
            shutil.copytree(args.reuse_dir / name, out_dir / name)
        for name, rows, width in (("qwen3_text_proj.fp16.bin", tc["text_vocab_size"], 2),
                                  ("qwen3_codec_embed.fp32.bin", tc["vocab_size"], 4)):
            src = args.reuse_dir / name
            if src.stat().st_size != rows * tc["hidden_size"] * width:
                ap.error(f"Incompatible table: {src}")
            shutil.copy2(src, out_dir / name)
        if args.decoder_only:
            name = "qwen3_code_predictor.aimodel"
            shutil.copytree(args.reuse_dir / name, out_dir / name)
            # Preserve the actual source predictor settings, including fusion.
            swift_config.update(old)
            buckets.append(192)
            print(f"[OK] Reused embedding tables, Talker and CodePredictor from {args.reuse_dir}")
        else:
            name = "qwen3_speech_decoder.aimodel"
            shutil.copytree(args.reuse_dir / name, out_dir / name)
            buckets = old.get("decoder_buckets", buckets)
            print(f"[OK] Reused embedding tables and speech decoder from {args.reuse_dir}")
    swift_config["export_version"] = 3
    swift_config["decoder_buckets"] = buckets
    if not args.decoder_only:
        swift_config["predictor_precision"] = args.predictor_precision
        swift_config["predictor_fused"] = args.fuse_predictor
    tok_dir = out_dir / "qwen3_tokenizer"
    tok_dir.mkdir(exist_ok=True)
    shutil.copy2(model_dir / "vocab.json", tok_dir / "vocab.json")
    shutil.copy2(model_dir / "merges.txt", tok_dir / "merges.txt")

    if not args.decoder_only:
        export_ar(model_dir, out_dir, tc, args)
    if not reuse or args.decoder_only:
        export_decoder(model_dir, out_dir, buckets)
    config_path.write_text(json.dumps(swift_config, ensure_ascii=False, indent=2))


def export_ar(model_dir: Path, out_dir: Path, tc: dict, args: argparse.Namespace):
    cp_cfg = tc["code_predictor_config"]
    print("Loading & dequantizing Qwen3-TTS 0.6B weights...")
    w = load_dequantized_dict(model_dir / "model.safetensors", group_size=64,
                              attention_only=args.attention_only, predictor_only=args.predictor_only)
    if not (args.attention_only or args.predictor_only):
        export_tables(out_dir, w)
    talker = None if args.predictor_only else Qwen3TalkerCoreAI(tc, max_len=256).eval()
    mixed = args.predictor_precision == "mixed"
    cp = Qwen3CodePredictorCoreAI(cp_cfg, tc["hidden_size"], mixed=mixed).eval()
    load_ar_weights(talker, cp, w)
    del w
    if mixed:
        cp.half()
    if args.fuse_predictor:
        fuse_predictor(cp)
        print("[OK] Packed predictor QKV and gate/up rows, using grouped single-token attention")

    # Quantize Talker & CodePredictor weights to INT8 per-block-64
    w_spec = cq.QuantizationSpec(dtype=torch.int8, granularity={"type": "per_block", "block_size": [1, 64]})
    # A 2-D [1, 64] block is invalid for the 1-D RMSNorm scale. Restrict weight
    # quantization to the matrices so CPU and GPU keep normalization in float.
    matrices = cq.ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None, op_state_spec={"weight": w_spec})
    q_cfg = cq.QuantizerConfig(
        global_config=None,
        module_type_configs={
            "torch.nn.modules.linear.Linear": matrices,
            "torch.nn.modules.sparse.Embedding": matrices,
        },
        execution_mode=cq.ExecutionMode.EAGER,
    )
    decomp = get_decomp_table()

    if talker is not None:
        talker.half()
        t0 = time.perf_counter()
        ex_t = (torch.randn(1, 1, tc["hidden_size"]), torch.tensor([0], dtype=torch.int32), torch.zeros(1, 1, 1, 256))
        qt = cq.Quantizer(talker, q_cfg)
        qt.prepare(ex_t)
        talker_q = qt.finalize()
        ep_t = torch.export.export(talker_q, ex_t).run_decompositions(decomp)
        prog_t = TorchConverter().add_exported_program(
            ep_t, input_names=["x", "pos", "attn_mask"], output_names=["logits", "hidden"], entrypoint_name="decode_step"
        ).to_coreai()
        prog_t.save_asset(out_dir / "qwen3_talker.aimodel")
        print(f"[OK] Saved qwen3_talker.aimodel in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    ex_cp = (torch.randn(1, 1, tc["hidden_size"]), torch.randn(1, 1, tc["hidden_size"]), torch.zeros(15, cp_cfg["vocab_size"]))
    qcp = cq.Quantizer(cp, q_cfg)
    qcp.prepare(ex_cp)
    cp_q = qcp.finalize()
    ep_cp = torch.export.export(cp_q, ex_cp).run_decompositions(decomp)
    prog_cp = TorchConverter().add_exported_program(
        ep_cp, input_names=["code_hidden", "code0_embed", "gumbel"], output_names=["residual_codes", "residual_embed_sum"], entrypoint_name="predict"
    ).to_coreai()
    prog_cp.save_asset(out_dir / "qwen3_code_predictor.aimodel")
    print(f"[OK] Saved qwen3_code_predictor.aimodel in {time.perf_counter() - t1:.1f}s")


def decoder_state_dict(sw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Account for every decoder tensor, including the paired codebook statistics."""
    d_sd = {}
    for k, v in sw.items():
        nk = k[len("decoder."):] if k.startswith("decoder.") else k
        # Only the encoder direction (latents -> IDs) needs the input projections.
        if nk in ("quantizer.rvq_first.input_proj.weight", "quantizer.rvq_rest.input_proj.weight"):
            continue
        if nk.endswith("._codebook.cluster_usage"):
            if k.replace("._codebook.cluster_usage", "._codebook.embedding_sum") not in sw:
                raise ValueError(f"Orphan decoder codebook usage: {k}")
            continue
        count = len(d_sd)
        if "._codebook.embedding_sum" in nk:
            base = nk.replace("._codebook.embedding_sum", "")
            usage = sw[k.replace("._codebook.embedding_sum", "._codebook.cluster_usage")].clamp(min=1e-5).unsqueeze(-1)
            emb = v / usage
            if base.startswith("quantizer.rvq_first.vq.layers."):
                idx = base.split(".")[-1]
                d_sd[f"rvq_first_embs.{idx}.weight"] = emb
            elif base.startswith("quantizer.rvq_rest.vq.layers."):
                idx = base.split(".")[-1]
                d_sd[f"rvq_rest_embs.{idx}.weight"] = emb
        elif nk == "quantizer.rvq_first.output_proj.weight":
            d_sd["rvq_first_proj.weight"] = v
        elif nk == "quantizer.rvq_rest.output_proj.weight":
            d_sd["rvq_rest_proj.weight"] = v
        elif nk.startswith("pre_conv.conv."):
            d_sd[nk] = v
        elif nk.startswith("pre_transformer.input_proj."):
            d_sd[nk.replace("pre_transformer.input_proj.", "tf_in.")] = v
        elif nk.startswith("pre_transformer.output_proj."):
            d_sd[nk.replace("pre_transformer.output_proj.", "tf_out.")] = v
        elif nk.startswith("pre_transformer.norm."):
            d_sd[nk.replace("pre_transformer.norm.", "tf_norm.")] = v
        elif nk.startswith("pre_transformer.layers."):
            nk2 = nk.replace("pre_transformer.layers.", "tf_layers.")
            nk2 = nk2.replace("self_attn.", "").replace("self_attn_layer_scale.scale", "attn_scale").replace("mlp_layer_scale.scale", "mlp_scale")
            d_sd[nk2] = v
        elif nk.startswith("upsample."):
            d_sd[nk] = v
        elif nk.startswith("decoder.0.conv."):
            d_sd["init_conv.conv." + nk[len("decoder.0.conv."):]] = v
        elif nk.startswith("decoder.5."):
            if nk.endswith(".alpha"):
                d_sd["output_snake.exp_alpha"] = torch.exp(v).view(1, -1, 1)
            elif nk.endswith(".beta"):
                d_sd["output_snake.inv_beta"] = (1.0 / (torch.exp(v) + 1e-9)).view(1, -1, 1)
        elif nk.startswith("decoder.6.conv."):
            d_sd["output_conv.conv." + nk[len("decoder.6.conv."):]] = v
        elif nk.startswith("decoder.") and ".block." in nk:
            parts = nk.split(".")
            b_idx = int(parts[1]) - 1
            sub_map = {"0": "act", "1": "upsample", "2": "res1", "3": "res2", "4": "res3"}
            sub = sub_map[parts[3]]
            rest = ".".join(parts[4:])
            if rest == "alpha" or rest.endswith(".alpha"):
                prefix = f"blocks.{b_idx}.{sub}." + (rest[:-6] + "." if rest.endswith(".alpha") else "")
                d_sd[f"{prefix}exp_alpha"] = torch.exp(v).view(1, -1, 1)
            elif rest == "beta" or rest.endswith(".beta"):
                prefix = f"blocks.{b_idx}.{sub}." + (rest[:-5] + "." if rest.endswith(".beta") else "")
                d_sd[f"{prefix}inv_beta"] = (1.0 / (torch.exp(v) + 1e-9)).view(1, -1, 1)
            else:
                d_sd[f"blocks.{b_idx}.{sub}.{rest}"] = v
        if len(d_sd) != count + 1:
            raise ValueError(f"Unmapped or duplicate decoder tensor: {k}")
    return d_sd


def export_decoder(model_dir: Path, out_dir: Path, buckets: list[int]):
    dc = json.loads((model_dir / "speech_tokenizer/config.json").read_text())["decoder_config"]
    with safe_open(str(model_dir / "speech_tokenizer/model.safetensors"), framework="pt") as f:
        sw = {k: f.get_tensor(k).float() for k in f.keys() if not k.startswith("encoder.")}
    dec = Qwen3SpeechDecoderCoreAI(dc).eval()
    d_sd = decoder_state_dict(sw)
    dec.load_state_dict({**d_sd, "cos_table": dec.cos_table, "sin_table": dec.sin_table}, strict=True)
    print(f"[OK] Loaded {len(d_sd)} SpeechDecoder tensors from {len(sw)} source entries (strict=True)")
    del sw, d_sd

    t2 = time.perf_counter()
    decomp = get_decomp_table()
    dec_conv = TorchConverter()
    for T_len in buckets:
        ex_d = (torch.zeros((1, 16, T_len), dtype=torch.int32),)
        ep_d = torch.export.export(dec, ex_d).run_decompositions(decomp)
        dec_conv.add_exported_program(
            ep_d, input_names=["codes"], output_names=["audio"], entrypoint_name=f"dec_{T_len}"
        )
    prog_d = dec_conv.to_coreai()
    prog_d.save_asset(out_dir / "qwen3_speech_decoder.aimodel")
    print(f"[OK] Saved qwen3_speech_decoder.aimodel with {buckets} in {time.perf_counter() - t2:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export Kokoro 82M to Apple Core AI (.aimodel) with multi-entrypoint bucketing."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

MODEL_DIR = Path(".local/demo-models/kokoro-82m-bf16")
COREAI_DIR = Path(".local/coreai")
ENCODER_BUCKETS = (64, 128, 256)


# ---------------------------------------------------------------------------
# Helpers: weight_norm folding
# ---------------------------------------------------------------------------

def fold_weight_norm(weight_g: torch.Tensor, weight_v: torch.Tensor, dim: int = 0) -> torch.Tensor:
    rank = weight_v.ndim
    axes = [i for i in range(rank) if i != (dim % rank)]
    norm_v = torch.sqrt(torch.sum(weight_v * weight_v, dim=axes, keepdim=True) + 1e-12)
    return weight_v * (weight_g / norm_v)


def make_conv1d(in_c, out_c, k, stride=1, padding=0, dilation=1, groups=1, bias=True):
    return nn.Conv1d(in_c, out_c, k, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)


def make_conv_t1d(in_c, out_c, k, stride=1, padding=0, dilation=1, groups=1, bias=True):
    return nn.ConvTranspose1d(in_c, out_c, k, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)


# ---------------------------------------------------------------------------
# Masked Normalization & AdaIN
# ---------------------------------------------------------------------------

class AdaIN1d(nn.Module):
    def __init__(self, style_dim: int, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.fc = nn.Linear(style_dim, num_features * 2)

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L], mask: [B, 1, L]
        denom = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean = (x * mask).sum(dim=-1, keepdim=True) / denom
        var = (((x - mean) * mask) ** 2).sum(dim=-1, keepdim=True) / denom
        normed = (x - mean) / torch.sqrt(var + self.eps)
        h = self.fc(s).unsqueeze(-1)
        gamma, beta = torch.chunk(h, 2, dim=1)
        return ((1.0 + gamma) * normed + beta) * mask


class AdaLayerNorm(nn.Module):
    def __init__(self, style_dim: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.fc = nn.Linear(style_dim, channels * 2)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = (x - mean) / torch.sqrt(var + self.eps)
        h = self.fc(s).unsqueeze(1)
        gamma, beta = torch.chunk(h, 2, dim=-1)
        return (1.0 + gamma) * normed + beta


# ---------------------------------------------------------------------------
# PL-BERT (ALBERT)
# ---------------------------------------------------------------------------

class AlbertEmbeddings(nn.Module):
    def __init__(self, cfg: dict, vocab_size: int):
        super().__init__()
        emb_size = cfg.get("embedding_size", 128)
        self.word_embeddings = nn.Embedding(vocab_size, emb_size)
        self.position_embeddings = nn.Embedding(cfg["max_position_embeddings"], emb_size)
        self.token_type_embeddings = nn.Embedding(cfg.get("type_vocab_size", 2), emb_size)
        self.LayerNorm = nn.LayerNorm(emb_size, eps=cfg.get("layer_norm_eps", 1e-12))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        pos_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        type_ids = torch.zeros_like(input_ids)
        emb = self.word_embeddings(input_ids) + self.position_embeddings(pos_ids) + self.token_type_embeddings(type_ids)
        return self.LayerNorm(emb)


class AlbertSelfAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.num_heads = cfg["num_attention_heads"]
        self.head_dim = cfg["hidden_size"] // self.num_heads
        self.all_head_size = self.num_heads * self.head_dim
        self.query = nn.Linear(cfg["hidden_size"], self.all_head_size)
        self.key = nn.Linear(cfg["hidden_size"], self.all_head_size)
        self.value = nn.Linear(cfg["hidden_size"], self.all_head_size)
        self.dense = nn.Linear(cfg["hidden_size"], cfg["hidden_size"])
        self.LayerNorm = nn.LayerNorm(cfg["hidden_size"], eps=cfg.get("layer_norm_eps", 1e-12))

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        q = self.query(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores + attention_mask
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, self.all_head_size)
        return self.LayerNorm(self.dense(ctx) + hidden_states)


class AlbertLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.attention = AlbertSelfAttention(cfg)
        self.full_layer_layer_norm = nn.LayerNorm(cfg["hidden_size"], eps=cfg.get("layer_norm_eps", 1e-12))
        self.ffn = nn.Linear(cfg["hidden_size"], cfg["intermediate_size"])
        self.ffn_output = nn.Linear(cfg["intermediate_size"], cfg["hidden_size"])

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(hidden_states, attention_mask)
        ffn_out = self.ffn_output(F.gelu(self.ffn(attn_out), approximate="tanh"))
        return self.full_layer_layer_norm(ffn_out + attn_out)


class AlbertLayerGroup(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.albert_layers = nn.ModuleList([AlbertLayer(cfg) for _ in range(cfg.get("inner_group_num", 1))])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for layer in self.albert_layers:
            x = layer(x, mask)
        return x


class AlbertEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.num_hidden_layers = cfg["num_hidden_layers"]
        self.num_hidden_groups = cfg.get("num_hidden_groups", 1)
        self.embedding_hidden_mapping_in = nn.Linear(cfg.get("embedding_size", 128), cfg["hidden_size"])
        self.albert_layer_groups = nn.ModuleList([AlbertLayerGroup(cfg) for _ in range(self.num_hidden_groups)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding_hidden_mapping_in(x)
        layers_per_group = self.num_hidden_layers // self.num_hidden_groups
        for i in range(self.num_hidden_layers):
            x = self.albert_layer_groups[i // layers_per_group](x, mask)
        return x


class Albert(nn.Module):
    def __init__(self, cfg: dict, vocab_size: int):
        super().__init__()
        self.embeddings = AlbertEmbeddings(cfg, vocab_size)
        self.encoder = AlbertEncoder(cfg)
        self.pooler = nn.Linear(cfg["hidden_size"], cfg["hidden_size"])

    def forward(self, input_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        emb = self.embeddings(input_ids)
        attn_mask = (1.0 - valid_mask).unsqueeze(1).unsqueeze(1) * (-10000.0)
        return self.encoder(emb, attn_mask)


# ---------------------------------------------------------------------------
# Encoder Modules: TextEncoder & DurationEncoder
# ---------------------------------------------------------------------------

class MaskedBiLSTM(nn.Module):
    """Run the reverse recurrence from the last valid token in a static bucket."""

    def __init__(self, layer: nn.LSTM):
        super().__init__()
        # Split only after strict checkpoint loading. Reuse both directions'
        # parameters, including both biases, without duplicating the weights.
        def direction(suffix):
            unit = nn.LSTM(layer.input_size, layer.hidden_size, batch_first=True)
            unit.load_state_dict({key: getattr(layer, key + suffix) for key in unit.state_dict()},
                                 assign=True)
            return unit

        self.left_to_right = direction("")
        self.right_to_left = direction("_reverse")
        self.train(layer.training)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # valid_mask is a prefix of ones including both boundary zeros. Reversing
        # that prefix twice restores token order and leaves padding at the end.
        pos = torch.arange(x.shape[1], dtype=valid_mask.dtype, device=x.device)
        last = valid_mask.sum(dim=1, keepdim=True) - 1
        index = torch.where(valid_mask > 0, last - pos, pos).long().unsqueeze(-1)
        reversed_x = torch.gather(x, 1, index.expand_as(x))
        forward, _ = self.left_to_right(x)
        backward, _ = self.right_to_left(reversed_x)
        return torch.cat([forward, torch.gather(backward, 1, index.expand_as(backward))], dim=-1)


def bucket_lstm(layer, x, valid_mask):
    # All callers mask the padded output before the next layer.
    if isinstance(layer, MaskedBiLSTM):
        return layer(x, valid_mask)
    return layer(x)[0]


class KokoroTextEncoder(nn.Module):
    def __init__(self, channels: int, kernel_size: int, depth: int, n_symbols: int):
        super().__init__()
        self.embedding = nn.Embedding(n_symbols, channels)
        pad = (kernel_size - 1) // 2
        self.cnn = nn.ModuleList([
            nn.ModuleList([
                make_conv1d(channels, channels, kernel_size, padding=pad),
                nn.LayerNorm(channels),
            ])
            for _ in range(depth)
        ])
        self.lstm = nn.LSTM(channels, channels // 2, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T], valid_mask: [B, T]
        m = valid_mask.unsqueeze(1)  # [B, 1, T]
        h = self.embedding(x).transpose(1, 2) * m
        for conv, ln in self.cnn:
            h = conv(h)
            h = ln(h.transpose(1, 2)).transpose(1, 2) * m
            h = F.leaky_relu(h, 0.2) * m
        lstm_out = bucket_lstm(self.lstm, h.transpose(1, 2), valid_mask)
        return lstm_out.transpose(1, 2) * m


class KokoroDurationEncoder(nn.Module):
    def __init__(self, style_dim: int, d_model: int, n_layers: int):
        super().__init__()
        self.n_layers = n_layers
        self.lstms = nn.ModuleList()
        for _ in range(n_layers):
            self.lstms.append(nn.LSTM(d_model + style_dim, d_model // 2, batch_first=True, bidirectional=True))
            self.lstms.append(AdaLayerNorm(style_dim, d_model))

    def forward(self, x: torch.Tensor, style: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], style: [B, style_dim], valid_mask: [B, T]
        m_bl = valid_mask.unsqueeze(-1)  # [B, T, 1]
        h = x.transpose(1, 2)  # [B, T, C]
        s = style.unsqueeze(1).expand(-1, h.shape[1], -1)  # [B, T, style_dim]
        h = torch.cat([h, s], dim=-1) * m_bl
        for i in range(self.n_layers):
            lstm_layer = self.lstms[i * 2]
            norm_layer = self.lstms[i * 2 + 1]
            out = bucket_lstm(lstm_layer, h, valid_mask)
            out = out * m_bl
            out = norm_layer(out, style) * m_bl
            h = torch.cat([out, s], dim=-1) * m_bl
        return h  # [B, T, d_model + style_dim]


# ---------------------------------------------------------------------------
# Decoder Modules: AdainResBlock1d, AdaINResBlock1, Real STFT/ISTFT, Generator
# ---------------------------------------------------------------------------

class AdainResBlock1d(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, style_dim: int, upsample: bool = False):
        super().__init__()
        self.upsample_flag = upsample
        self.conv1 = make_conv1d(dim_in, dim_out, 3, padding=1)
        self.conv2 = make_conv1d(dim_out, dim_out, 3, padding=1)
        self.norm1 = AdaIN1d(style_dim, dim_in)
        self.norm2 = AdaIN1d(style_dim, dim_out)
        self.conv1x1 = make_conv1d(dim_in, dim_out, 1, bias=False) if dim_in != dim_out else None
        self.pool = make_conv_t1d(dim_in, dim_in, 3, stride=2, padding=1, groups=dim_in) if upsample else None

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Shortcut
        sc = x
        if self.upsample_flag:
            sc = F.interpolate(sc, scale_factor=2.0, mode="nearest")
            mask_out = F.interpolate(mask, scale_factor=2.0, mode="nearest")
        else:
            mask_out = mask
        if self.conv1x1 is not None:
            sc = self.conv1x1(sc) * mask_out

        # Residual
        h = self.norm1(x, s, mask)
        h = F.leaky_relu(h, 0.2) * mask
        if self.pool is not None:
            h = self.pool(h)
            h = F.pad(h, (0, 1)) * mask_out
        h = self.conv1(h) * mask_out
        h = self.norm2(h, s, mask_out)
        h = F.leaky_relu(h, 0.2) * mask_out
        h = self.conv2(h) * mask_out
        return (h + sc) / math.sqrt(2.0)


class AdaINResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation=(1, 3, 5), style_dim: int = 64):
        super().__init__()
        self.convs1 = nn.ModuleList([
            make_conv1d(channels, channels, kernel_size, padding=(kernel_size * d - d) // 2, dilation=d)
            for d in dilation
        ])
        self.convs2 = nn.ModuleList([
            make_conv1d(channels, channels, kernel_size, padding=(kernel_size - 1) // 2)
            for _ in range(3)
        ])
        self.adain1 = nn.ModuleList([AdaIN1d(style_dim, channels) for _ in range(3)])
        self.adain2 = nn.ModuleList([AdaIN1d(style_dim, channels) for _ in range(3)])
        self.alpha1 = nn.ParameterList([nn.Parameter(torch.ones(1, channels, 1)) for _ in range(3)])
        self.alpha2 = nn.ParameterList([nn.Parameter(torch.ones(1, channels, 1)) for _ in range(3)])

    @staticmethod
    def _conv(layer: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        # The weight dtype is fixed at export. Keep the FP32 graph cast-free
        # and restore FP32 before masking, AdaIN and residual accumulation.
        if layer.weight.dtype == torch.float16:
            return layer(x.half()).float()
        return layer(x)

    def forward(self, x: torch.Tensor, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = x
        for i in range(3):
            a1 = self.alpha1[i]
            a2 = self.alpha2[i]
            xt = self.adain1[i](h, s, mask)
            xt = xt + (1.0 / a1) * (torch.sin(a1 * xt) ** 2)
            xt = self._conv(self.convs1[i], xt) * mask
            xt = self.adain2[i](xt, s, mask)
            xt = xt + (1.0 / a2) * (torch.sin(a2 * xt) ** 2)
            xt = self._conv(self.convs2[i], xt) * mask
            h = xt + h
        return h


class RealSTFT(nn.Module):
    """Exact real-valued STFT & ISTFT matching torch.stft / torch.istft (n_fft=20, hop=5, hann)."""

    def __init__(self, n_fft: int = 20, hop_length: int = 5):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop_length
        self.n_freqs = n_fft // 2 + 1
        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
        n = torch.arange(n_fft, dtype=torch.float32).unsqueeze(0)
        k = torch.arange(self.n_freqs, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * k * n / n_fft

        # Forward DFT kernels [n_freqs, 1, n_fft]
        self.register_buffer("fwd_cos", (torch.cos(angles) * win.unsqueeze(0)).unsqueeze(1))
        self.register_buffer("fwd_sin", (-torch.sin(angles) * win.unsqueeze(0)).unsqueeze(1))

        # Inverse DFT kernels for ConvTranspose1d: [2 * n_freqs, 1, n_fft]
        scale = torch.full((self.n_freqs, 1), 2.0 / n_fft, dtype=torch.float32)
        scale[0, 0] = 1.0 / n_fft
        if n_fft % 2 == 0:
            scale[-1, 0] = 1.0 / n_fft
        inv_cos = (torch.cos(angles) * scale * win.unsqueeze(0)).unsqueeze(1)
        inv_sin = (-torch.sin(angles) * scale * win.unsqueeze(0)).unsqueeze(1)
        self.register_buffer("inv_kernel", torch.cat([inv_cos, inv_sin], dim=0))
        self.register_buffer("win_sq", (win * win).view(1, 1, n_fft))

    def transform(self, x: torch.Tensor):
        # x: [B, L]
        pad = self.n_fft // 2
        x_pad = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect")
        real = F.conv1d(x_pad, self.fwd_cos, stride=self.hop)
        imag = F.conv1d(x_pad, self.fwd_sin, stride=self.hop)
        mag = torch.sqrt(real * real + imag * imag + 1e-9)
        phase = torch.atan2(imag, real)
        return mag, phase

    def inverse(self, mag: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        # mag, phase: [B, n_freqs, T_frames]
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        spec = torch.cat([real, imag], dim=1)  # [B, 2*n_freqs, T_frames]
        y = F.conv_transpose1d(spec, self.inv_kernel, stride=self.hop)  # [B, 1, L_pad]
        ones = torch.ones((1, 1, mag.shape[-1]), dtype=mag.dtype, device=mag.device)
        w_sum = F.conv_transpose1d(ones, self.win_sq, stride=self.hop).clamp(min=1e-8)
        pad = self.n_fft // 2
        return (y / w_sum)[:, :, pad:-pad]


class SourceModule(nn.Module):
    def __init__(self, sampling_rate: int = 24000, upsample_scale: int = 300, harmonic_num: int = 8,
                 sine_amp: float = 0.1, noise_std: float = 0.003, voiced_threshold: float = 10.0,
                 max_samples: int = 384 * 2 * 300):
        super().__init__()
        self.sampling_rate = sampling_rate
        self.upsample_scale = upsample_scale
        self.harmonic_num = harmonic_num
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.voiced_threshold = voiced_threshold
        self.l_linear = nn.Linear(harmonic_num + 1, 1)

        self.register_buffer("harmonics", torch.arange(1, harmonic_num + 2, dtype=torch.float32).view(1, 1, -1))
        gen = torch.Generator().manual_seed(42)
        rand_ini = torch.randn(1, harmonic_num + 1, generator=gen)
        rand_ini[:, 0] = 0.0
        self.register_buffer("rand_ini", rand_ini)
        self.register_buffer("har_noise", torch.randn(1, max_samples, harmonic_num + 1, generator=gen))

    def forward(self, f0: torch.Tensor) -> torch.Tensor:
        # f0: [B, L, 1]
        L = f0.shape[1]
        fn = f0 * self.harmonics
        rad_raw = fn / float(self.sampling_rate)
        rad_values = rad_raw - torch.floor(rad_raw)
        rad_values = torch.cat([rad_values[:, :1, :] + self.rand_ini.unsqueeze(1), rad_values[:, 1:, :]], dim=1)

        down_size = max(1, L // self.upsample_scale)
        rad_down = F.interpolate(rad_values.transpose(1, 2), size=down_size, mode="linear", align_corners=False).transpose(1, 2)
        phase_down = torch.cumsum(rad_down, dim=1) * (2.0 * math.pi)
        phase_scaled = phase_down.transpose(1, 2) * float(self.upsample_scale)
        phase = F.interpolate(phase_scaled, size=L, mode="linear", align_corners=False).transpose(1, 2)

        sine_waves = torch.sin(phase) * self.sine_amp
        uv = (f0 > self.voiced_threshold).float()
        noise_amp = uv * self.noise_std + (1.0 - uv) * (self.sine_amp / 3.0)
        noise = noise_amp * self.har_noise[:, :L, :]
        sine_wavs = sine_waves * uv + noise
        return torch.tanh(self.l_linear(sine_wavs)).transpose(1, 2)  # [B, 1, L]


class KokoroGenerator(nn.Module):
    def __init__(self, style_dim: int, cfg: dict):
        super().__init__()
        istft = cfg["istftnet"]
        self.num_upsamples = len(istft["upsample_rates"])
        self.num_kernels = len(istft["resblock_kernel_sizes"])
        self.post_n_fft = istft["gen_istft_n_fft"]
        self.upsample_rates = istft["upsample_rates"]
        total_up = math.prod(istft["upsample_rates"]) * istft["gen_istft_hop_size"]

        self.stft = RealSTFT(istft["gen_istft_n_fft"], istft["gen_istft_hop_size"])
        self.m_source = SourceModule(24000, total_up, harmonic_num=8, voiced_threshold=10.0)
        self.ups = nn.ModuleList()
        self.noise_convs = nn.ModuleList()
        self.noise_res = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        ch0 = istft["upsample_initial_channel"]
        for i, (u, k) in enumerate(zip(istft["upsample_rates"], istft["upsample_kernel_sizes"])):
            ch_in = ch0 // (1 << i)
            ch_out = ch0 // (1 << (i + 1))
            self.ups.append(make_conv_t1d(ch_in, ch_out, k, stride=u, padding=(k - u) // 2))
            if i + 1 < self.num_upsamples:
                stride_f0 = math.prod(istft["upsample_rates"][i + 1:])
                self.noise_convs.append(make_conv1d(self.post_n_fft + 2, ch_out, stride_f0 * 2, stride=stride_f0, padding=(stride_f0 + 1) // 2))
                self.noise_res.append(AdaINResBlock1(ch_out, 7, (1, 3, 5), style_dim))
            else:
                self.noise_convs.append(make_conv1d(self.post_n_fft + 2, ch_out, 1))
                self.noise_res.append(AdaINResBlock1(ch_out, 11, (1, 3, 5), style_dim))
            for rk, rd in zip(istft["resblock_kernel_sizes"], istft["resblock_dilation_sizes"]):
                self.resblocks.append(AdaINResBlock1(ch_out, rk, tuple(rd), style_dim))

        last_ch = ch0 // (1 << self.num_upsamples)
        self.conv_post = make_conv1d(last_ch, self.post_n_fft + 2, 7, padding=3)

    def forward(self, x: torch.Tensor, s: torch.Tensor, f0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, 512, 2*F], f0: [B, 2*F], mask: [B, 1, 2*F]
        total_up = math.prod(self.upsample_rates) * self.stft.hop
        f0_up = F.interpolate(f0.unsqueeze(1), scale_factor=float(total_up), mode="nearest").transpose(1, 2)
        har_src = self.m_source(f0_up).squeeze(1)  # [B, L_wav]
        har_spec, har_phase = self.stft.transform(har_src)
        har = torch.cat([har_spec, har_phase], dim=1)  # [B, 22, L_frames]

        h = x
        cur_mask = mask
        for i in range(self.num_upsamples):
            h = F.leaky_relu(h, 0.1) * cur_mask
            cur_mask = F.interpolate(cur_mask, scale_factor=float(self.upsample_rates[i]), mode="nearest")
            h = self.ups[i](h)
            if i == self.num_upsamples - 1:
                h = F.pad(h, (1, 0))
                cur_mask = F.pad(cur_mask, (1, 0), value=1.0)
            x_source = self.noise_res[i](self.noise_convs[i](har) * cur_mask, s, cur_mask)
            h = (h * cur_mask) + x_source
            xs = 0.0
            for j in range(self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](h, s, cur_mask)
            h = xs / float(self.num_kernels)

        h = F.leaky_relu(h, 0.01) * cur_mask
        h = self.conv_post(h) * cur_mask
        n_bins = self.post_n_fft // 2 + 1
        spec = torch.exp(h[:, :n_bins, :])
        phase = torch.sin(h[:, n_bins:, :])
        return self.stft.inverse(spec, phase).squeeze(1)  # [B, L_wav]


# ---------------------------------------------------------------------------
# Split Top-Level CoreAI Modules: Encoder & Decoder
# ---------------------------------------------------------------------------

class KokoroEncoderCoreAI(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.bert = Albert(cfg["plbert"], cfg["n_token"])
        self.bert_encoder = nn.Linear(cfg["plbert"]["hidden_size"], cfg["hidden_dim"])
        self.text_encoder = KokoroTextEncoder(cfg["hidden_dim"], cfg["text_encoder_kernel_size"], cfg["n_layer"], cfg["n_token"])
        self.dur_encoder = KokoroDurationEncoder(cfg["style_dim"], cfg["hidden_dim"], cfg["n_layer"])
        self.lstm = nn.LSTM(cfg["hidden_dim"] + cfg["style_dim"], cfg["hidden_dim"] // 2, batch_first=True, bidirectional=True)
        self.duration_proj = nn.Linear(cfg["hidden_dim"], cfg["max_dur"])

    def mask_padding(self):
        """Convert the loaded encoder in place, keeping the three-input interface."""
        self.text_encoder.lstm = MaskedBiLSTM(self.text_encoder.lstm)
        for i in range(0, len(self.dur_encoder.lstms), 2):
            self.dur_encoder.lstms[i] = MaskedBiLSTM(self.dur_encoder.lstms[i])
        self.lstm = MaskedBiLSTM(self.lstm)

    def forward(self, input_ids: torch.Tensor, valid_mask: torch.Tensor, ref_s: torch.Tensor):
        bert_out = self.bert(input_ids, valid_mask)
        d_en = self.bert_encoder(bert_out).transpose(1, 2) * valid_mask.unsqueeze(1)
        global_style = ref_s[:, 128:]
        d = self.dur_encoder(d_en, global_style, valid_mask)  # [B, T, 640]
        x = bucket_lstm(self.lstm, d, valid_mask)
        x = x * valid_mask.unsqueeze(-1)
        dur_logits = self.duration_proj(x)
        pred_dur = torch.sigmoid(dur_logits).sum(dim=-1) * valid_mask  # [B, T]
        t_en = self.text_encoder(input_ids, valid_mask)  # [B, 512, T]
        return d, t_en, pred_dur


class KokoroDecoderCoreAI(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h_dim = cfg["hidden_dim"]
        s_dim = cfg["style_dim"]
        asr_res_dim = cfg.get("asr_res_dim", 64)
        dec_dim = cfg["istftnet"]["upsample_initial_channel"] * 2
        out_dim = cfg["istftnet"]["upsample_initial_channel"]

        self.shared = nn.LSTM(h_dim + s_dim, h_dim // 2, batch_first=True, bidirectional=True)
        self.F0 = nn.ModuleList([
            AdainResBlock1d(h_dim, h_dim, s_dim, False),
            AdainResBlock1d(h_dim, h_dim // 2, s_dim, True),
            AdainResBlock1d(h_dim // 2, h_dim // 2, s_dim, False),
        ])
        self.N = nn.ModuleList([
            AdainResBlock1d(h_dim, h_dim, s_dim, False),
            AdainResBlock1d(h_dim, h_dim // 2, s_dim, True),
            AdainResBlock1d(h_dim // 2, h_dim // 2, s_dim, False),
        ])
        self.F0_proj = make_conv1d(h_dim // 2, 1, 1)
        self.N_proj = make_conv1d(h_dim // 2, 1, 1)

        self.encode = AdainResBlock1d(h_dim + 2, dec_dim, s_dim, False)
        self.decode = nn.ModuleList([
            AdainResBlock1d(dec_dim + 2 + asr_res_dim, dec_dim, s_dim, False),
            AdainResBlock1d(dec_dim + 2 + asr_res_dim, dec_dim, s_dim, False),
            AdainResBlock1d(dec_dim + 2 + asr_res_dim, dec_dim, s_dim, False),
            AdainResBlock1d(dec_dim + 2 + asr_res_dim, out_dim, s_dim, True),
        ])
        self.F0_conv = make_conv1d(1, 1, 3, stride=2, padding=1)
        self.N_conv = make_conv1d(1, 1, 3, stride=2, padding=1)
        self.asr_res = nn.ModuleList([make_conv1d(h_dim, asr_res_dim, 1)])
        self.generator = KokoroGenerator(s_dim, cfg)

    def forward(self, en: torch.Tensor, asr: torch.Tensor, frame_mask: torch.Tensor, ref_s: torch.Tensor) -> torch.Tensor:
        # en: [B, 640, F], asr: [B, 512, F], frame_mask: [B, F], ref_s: [B, 256]
        global_style = ref_s[:, 128:]
        acoustic_style = ref_s[:, :128]
        m_f = frame_mask.unsqueeze(1)  # [B, 1, F]
        m_2f = F.interpolate(m_f, scale_factor=2.0, mode="nearest")  # [B, 1, 2*F]

        shared_out = bucket_lstm(self.shared, en.transpose(1, 2), frame_mask)
        shared_out = shared_out.transpose(1, 2) * m_f

        f0 = shared_out
        for i, blk in enumerate(self.F0):
            f0 = blk(f0, global_style, m_f if i <= 1 else m_2f)
        f0 = (self.F0_proj(f0) * m_2f).squeeze(1)

        n = shared_out
        for i, blk in enumerate(self.N):
            n = blk(n, global_style, m_f if i <= 1 else m_2f)
        n = (self.N_proj(n) * m_2f).squeeze(1)

        f0_down = self.F0_conv(f0.unsqueeze(1)) * m_f
        n_down = self.N_conv(n.unsqueeze(1)) * m_f
        x = torch.cat([asr, f0_down, n_down], dim=1)
        x = self.encode(x, acoustic_style, m_f)
        asr_res_out = self.asr_res[0](asr) * m_f

        res = True
        for blk in self.decode:
            if res:
                x = torch.cat([x, asr_res_out, f0_down, n_down], dim=1)
            x = blk(x, acoustic_style, m_f if res else m_2f)
            if blk.upsample_flag:
                res = False

        return self.generator(x, acoustic_style, f0, m_2f)


# ---------------------------------------------------------------------------
# Weight Loading
# ---------------------------------------------------------------------------

def load_kokoro_weights(enc: KokoroEncoderCoreAI, dec: KokoroDecoderCoreAI | None, safetensors_path: Path):
    enc_prefixes = ("bert.", "bert_encoder.", "text_encoder.", "predictor.text_encoder.",
                    "predictor.lstm.", "predictor.duration_proj.")
    with safe_open(str(safetensors_path), framework="pt") as f:
        raw = {k: f.get_tensor(k).float() for k in f.keys()
               if dec is not None or k.startswith(enc_prefixes)}

    # Fold weight_norm pairs
    folded = {}
    used_wn = set()
    for k in list(raw.keys()):
        if k.endswith(".weight_g"):
            base = k[:-len(".weight_g")]
            vk = base + ".weight_v"
            if vk in raw:
                folded[base + ".weight"] = fold_weight_norm(raw[k], raw[vk], dim=0)
                used_wn.add(k)
                used_wn.add(vk)

    enc_sd = enc.state_dict()
    dec_sd = dec.state_dict() if dec is not None else {}
    enc_load, dec_load = {}, {}

    def map_key(k: str) -> str:
        nk = k.replace(".gamma", ".weight").replace(".beta", ".bias")
        if nk.startswith("predictor.text_encoder."):
            nk = "dur_encoder." + nk[len("predictor.text_encoder."):]
        elif nk.startswith("predictor.lstm."):
            nk = "lstm." + nk[len("predictor.lstm."):]
        elif nk.startswith("predictor.duration_proj.linear_layer."):
            nk = "duration_proj." + nk[len("predictor.duration_proj.linear_layer."):]
        elif nk.startswith("predictor."):
            nk = nk[len("predictor."):]
        elif nk.startswith("decoder."):
            nk = nk[len("decoder."):]
        return nk

    all_tensors = {k: v for k, v in raw.items() if k not in used_wn}
    all_tensors.update(folded)

    for k, v in all_tensors.items():
        if "position_ids" in k:
            continue
        nk = map_key(k)
        if nk in enc_sd:
            assert enc_sd[nk].shape == v.shape, f"enc shape mismatch {nk}: {enc_sd[nk].shape} vs {v.shape}"
            enc_load[nk] = v
        elif nk in dec_sd:
            assert dec_sd[nk].shape == v.shape, f"dec shape mismatch {nk}: {dec_sd[nk].shape} vs {v.shape}"
            dec_load[nk] = v
        else:
            raise KeyError(f"Unmapped Kokoro weight: {k} -> {nk}")

    missing_enc = set(enc_sd.keys()) - set(enc_load.keys())
    missing_dec = [k for k in (set(dec_sd.keys()) - set(dec_load.keys())) if not any(b in k for b in ("stft.", "m_source.harmonics", "m_source.rand_ini", "m_source.har_noise"))]
    assert not missing_enc, f"Missing enc keys: {missing_enc}"
    assert not missing_dec, f"Missing dec keys: {missing_dec}"
    enc.load_state_dict(enc_load, strict=True)
    if dec is not None:
        dec.load_state_dict(dec_load, strict=False)
    print(f"[OK] Loaded {len(enc_load)} encoder + {len(dec_load)} decoder tensors (0 missing).")


# ---------------------------------------------------------------------------
# Self-Tests & Export
# ---------------------------------------------------------------------------

def verify_stft_istft():
    stft = RealSTFT(20, 5)
    x = torch.randn(1, 2400)
    win = torch.hann_window(20, periodic=True)
    ref_spec = torch.stft(x, n_fft=20, hop_length=5, win_length=20, window=win, return_complex=True)
    mag, phase = stft.transform(x)
    mag_err = (mag - ref_spec.abs()).abs().max().item()
    rec = stft.inverse(mag, phase).squeeze(1)
    rec_err = (rec - x).abs().max().item()
    print(f"[SelfTest] STFT mag max_err={mag_err:.2e}, ISTFT roundtrip max_err={rec_err:.2e}")
    assert mag_err < 1e-4 and rec_err < 1e-4


def export_voices_and_vocab(model_dir: Path, out_dir: Path):
    cfg = json.loads((model_dir / "config.json").read_text())
    (out_dir / "kokoro_vocab.json").write_text(json.dumps(cfg["vocab"], ensure_ascii=False))
    voices_out = out_dir / "kokoro_voices"
    voices_out.mkdir(parents=True, exist_ok=True)
    count = 0
    for vf in sorted((model_dir / "voices").glob("*.safetensors")):
        with safe_open(str(vf), framework="pt") as f:
            k = "voice" if "voice" in f.keys() else list(f.keys())[0]
            arr = f.get_tensor(k).float().reshape(-1, 256).numpy().astype("<f4")
        (voices_out / f"{vf.stem}.bin").write_bytes(arr.tobytes())
        count += 1
    print(f"[OK] Exported {count} voices + vocab to {out_dir}")


def export_encoder(enc, out_dir, decomp, ref_s):
    from coreai_torch import TorchConverter

    t0 = time.perf_counter()
    enc_conv = TorchConverter()
    for T in ENCODER_BUCKETS:
        print(f"[Export] enc_{T}", flush=True)
        ids = torch.zeros((1, T), dtype=torch.int32)
        mask = torch.ones((1, T), dtype=torch.float32)
        ep = torch.export.export(enc, (ids, mask, ref_s)).run_decompositions(decomp)
        enc_conv.add_exported_program(
            ep,
            input_names=["input_ids", "valid_mask", "ref_s"],
            output_names=["d", "t_en", "pred_dur"],
            entrypoint_name=f"enc_{T}",
        )
    enc_prog = enc_conv.to_coreai()
    enc_path = out_dir / "kokoro_encoder.aimodel"
    enc_prog.save_asset(enc_path)
    print(f"[OK] Saved {enc_path} in {time.perf_counter() - t0:.1f}s")


def parse_export_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--out-dir", type=Path,
                    help="Defaults to .local/coreai or a separate subdirectory for partial exports")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--compact-decoder", action="store_true",
                      help="Export only the finer-grained decoder (default .local/coreai/kokoro-compact)")
    mode.add_argument("--masked-encoder", action="store_true",
                      help="Export only the padding-aware encoder (default .local/coreai/kokoro-masked)")
    mode.add_argument("--masked-decoder", action="store_true",
                      help="Export the compact decoder using the valid frame prefix for the pitch LSTM")
    ap.add_argument("--decoder-precision", choices=("fp32", "mixed"), default="fp32",
                    help="Use mixed for FP16 generator residual convolutions in a decoder-only export")
    args = ap.parse_args(argv)

    if args.decoder_precision == "mixed" and not (args.compact_decoder or args.masked_decoder):
        ap.error("--decoder-precision mixed requires --masked-decoder or --compact-decoder")
    if args.masked_encoder or args.compact_decoder or args.masked_decoder:
        name = "kokoro-masked" if args.masked_encoder else "kokoro-compact"
        if args.masked_decoder:
            name = "kokoro-masked-decoder"
        if args.decoder_precision == "mixed":
            name += "-mixed"
        out = args.out_dir or COREAI_DIR / name
        if out.resolve() == COREAI_DIR.resolve() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
            ap.error("Partial exports require a separate empty --out-dir to preserve existing assets")
        args.out_dir = out
    else:
        args.out_dir = args.out_dir or COREAI_DIR
    return args


def prepare_decoder(dec: KokoroDecoderCoreAI, args):
    """Apply optional graph changes only after loading and folding FP32 weights."""
    if args.masked_decoder:
        dec.shared = MaskedBiLSTM(dec.shared)
    if args.decoder_precision == "mixed":
        # Limit casts to the high-rate vocoder convolutions. Even small F0
        # errors accumulate in the source phase over an entire utterance.
        for block in (*dec.generator.noise_res, *dec.generator.resblocks):
            block.convs1.half()
            block.convs2.half()


def main():
    args = parse_export_args()
    from coreai_torch import TorchConverter, get_decomp_table

    model_dir, out_dir = args.model_dir, args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.masked_encoder:
        verify_stft_istft()
    decoder_only = args.compact_decoder or args.masked_decoder
    if not args.masked_encoder and not decoder_only:
        export_voices_and_vocab(model_dir, out_dir)

    cfg = json.loads((model_dir / "config.json").read_text())
    enc = KokoroEncoderCoreAI(cfg).eval()
    dec = None if args.masked_encoder else KokoroDecoderCoreAI(cfg).eval()
    name = "kokoro-v1_1-zh" if "ㄅ" in cfg["vocab"] else "kokoro-v1_0"
    load_kokoro_weights(enc, dec, model_dir / f"{name}.safetensors")

    decomp = get_decomp_table()
    ref_s = torch.randn(1, 256, dtype=torch.float32)
    if args.masked_encoder:
        enc.mask_padding()
    if not decoder_only:
        export_encoder(enc, out_dir, decomp, ref_s)
    if dec is None:
        return
    del enc
    prepare_decoder(dec, args)

    # Stage all shapes from the same decoder in one program so the entrypoints
    # can share weights. Keep every original bucket, including the 384-frame cap.
    buckets = (128, 144, 160, 176, 192, 224, 256, 384) if decoder_only else (128, 256, 384)
    t1 = time.perf_counter()
    dec_conv = TorchConverter()
    for F_len in buckets:
        print(f"[Export] dec_{F_len}", flush=True)
        en = torch.randn(1, 640, F_len, dtype=torch.float32)
        asr = torch.randn(1, 512, F_len, dtype=torch.float32)
        f_mask = torch.ones((1, F_len), dtype=torch.float32)
        ep = torch.export.export(dec, (en, asr, f_mask, ref_s)).run_decompositions(decomp)
        dec_conv.add_exported_program(
            ep,
            input_names=["en", "asr", "frame_mask", "ref_s"],
            output_names=["audio"],
            entrypoint_name=f"dec_{F_len}",
        )
    dec_prog = dec_conv.to_coreai()
    dec_path = out_dir / "kokoro_decoder.aimodel"
    dec_prog.save_asset(dec_path)
    print(f"[OK] Saved {dec_path} in {time.perf_counter() - t1:.1f}s")


if __name__ == "__main__":
    main()

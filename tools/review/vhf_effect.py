#!/usr/bin/env python3
"""Create a VHF-style listening copy: ~300-3000 Hz band-pass plus light compression.

Requires numpy. This is only a listening aid; latency measurements stay on dry audio.
The exact algorithm/parameters below are frozen and recorded in the output.
"""
import argparse
import json
import os
import wave

import numpy as np

BAND_LOW_HZ = 300.0
BAND_HIGH_HZ = 3000.0
THRESHOLD_DBFS = -18.0
RATIO = 2.0
ATTACK_MS = 5.0
RELEASE_MS = 80.0


def read_wav(path):
    with wave.open(path, "rb") as w:
        channels = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        count = w.getnframes()
        frames = w.readframes(count)
    if len(frames) != count * width * channels:
        raise ValueError("truncated WAV")
    if width != 2:
        raise ValueError("expected 16-bit PCM")
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def write_wav(path, samples, rate):
    samples = np.clip(samples, -1.0, 1.0)
    pcm = np.round(samples * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def bandpass(samples, rate):
    n = len(samples)
    if n == 0:
        return samples
    spectrum = np.fft.rfft(samples)
    freqs = np.fft.rfftfreq(n, d=1.0 / rate)
    mask = np.ones_like(freqs)
    mask[freqs < BAND_LOW_HZ] = 0.0
    mask[freqs > BAND_HIGH_HZ] = 0.0
    return np.fft.irfft(spectrum * mask, n=n).astype(np.float32)


def compress(samples, rate):
    threshold = 10.0 ** (THRESHOLD_DBFS / 20.0)
    attack = np.exp(-1.0 / (ATTACK_MS / 1000.0 * rate))
    release = np.exp(-1.0 / (RELEASE_MS / 1000.0 * rate))
    env = 0.0
    out = np.empty_like(samples)
    for i, x in enumerate(samples):
        a = abs(float(x))
        coeff = attack if a > env else release
        env = coeff * env + (1.0 - coeff) * a
        gain = 1.0
        if env > threshold:
            over_db = 20.0 * np.log10(env / threshold)
            gain = 10.0 ** (-(over_db * (1.0 - 1.0 / RATIO)) / 20.0)
        out[i] = x * gain
    return out


def vhf_samples(samples, rate):
    filtered = bandpass(samples, rate)
    # Normalize to avoid clipping after bandpass, then light compression.
    peak = float(np.max(np.abs(filtered))) if len(filtered) else 0.0
    if peak > 0:
        filtered = filtered / peak * 0.9
    compressed = compress(filtered, rate)
    peak2 = float(np.max(np.abs(compressed))) if len(compressed) else 0.0
    if peak2 > 0.98:
        compressed = compressed / peak2 * 0.98
    return compressed


def process(in_path, out_path):
    samples, rate = read_wav(in_path)
    compressed = vhf_samples(samples, rate)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_wav(out_path, compressed, rate)
    return {
        "input": in_path, "output": out_path, "sample_rate": rate,
        "band_low_hz": BAND_LOW_HZ, "band_high_hz": BAND_HIGH_HZ,
        "threshold_dbfs": THRESHOLD_DBFS, "ratio": RATIO,
        "attack_ms": ATTACK_MS, "release_ms": RELEASE_MS,
        "notes": "FFT brick-wall band-pass; peak-normalized to 0.9 before compression",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True, help="input WAV or directory of WAVs")
    ap.add_argument("--out", required=True, help="output WAV or directory")
    args = ap.parse_args()
    records = []
    if os.path.isdir(args.input):
        os.makedirs(args.out, exist_ok=True)
        for name in sorted(os.listdir(args.input)):
            if not name.lower().endswith(".wav"):
                continue
            records.append(process(os.path.join(args.input, name), os.path.join(args.out, name)))
        with open(os.path.join(args.out, "vhf_effect_config.json"), "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    else:
        records.append(process(args.input, args.out))
        print(json.dumps(records[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

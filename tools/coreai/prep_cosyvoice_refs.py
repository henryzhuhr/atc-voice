#!/usr/bin/env python3
"""Precompute offline reference voice packs (spk_emb, speech_token, mel) for CosyVoice 2 & 3."""
import argparse
import hashlib
import json
import re
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import whisper

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "matcha_audio",
    str(Path(".local/coreai/CosyVoice/third_party/Matcha-TTS/matcha/utils/audio.py").resolve()),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
mel_spectrogram = _mod.mel_spectrogram


REFS = [
    ("zh_male", "国航幺两三四，跑道洞九左，可以起飞。", ".local/coreai/cosyvoice_refs/zh_male.wav"),
    ("zh_female", "国航幺两三四，跑道洞九左，可以起飞。", ".local/coreai/cosyvoice_refs/zh_female.wav"),
    ("en_male", "Air China one two three four, runway zero niner left, cleared for takeoff.", ".local/coreai/cosyvoice_refs/en_male.wav"),
]


def load_audio(path: str, target_sr: int) -> torch.Tensor:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    t = torch.from_numpy(wav).unsqueeze(0)
    if sr != target_sr:
        t = torchaudio.functional.resample(t, sr, target_sr)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, choices=[2, 3], required=True)
    ap.add_argument("--wav", type=Path, help="Single authorized or synthetic reference WAV")
    ap.add_argument("--transcript")
    ap.add_argument("--voice", default="reference")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--stats", action="store_true", help="Print per-voice timing as JSON, with process peak RSS on macOS")
    args = ap.parse_args()
    refs = REFS
    if args.wav or args.transcript or args.out_dir:
        if not (args.wav and args.transcript and args.out_dir and re.fullmatch(r"[a-zA-Z0-9_-]+", args.voice)):
            ap.error("Use --wav, --transcript, a safe --voice and a separate --out-dir together")
        def canonical(text):
            return "".join(c for c in text.casefold() if c.isalnum())
        tests = json.loads(Path("Resources/corpus.v1.json").read_text())["entries"]
        if not canonical(args.transcript) or any(canonical(t["text"]) == canonical(args.transcript) for t in tests):
            ap.error("Reference text is empty or overlaps the benchmark")
        refs = [(args.voice, args.transcript.strip(), args.wav)]

    if args.version == 2:
        model_dir = Path(".local/demo-models/cosyvoice2-0.5b")
        tok_onnx = model_dir / "speech_tokenizer_v2.onnx"
        out_dir = Path(".local/coreai/cosyvoice2_refs")
    else:
        model_dir = Path(".local/demo-models/cosyvoice3-0.5b")
        tok_onnx = model_dir / "speech_tokenizer_v3.onnx"
        out_dir = Path(".local/coreai/cosyvoice3_refs")

    if args.out_dir:
        if args.out_dir.resolve() == out_dir.resolve():
            ap.error("Use a separate directory to preserve the original voices")
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # On macOS ru_maxrss is a peak in bytes, not current RSS. Keep timing
    # and process-dependent measurements out of the reusable voice pack.
    if sys.platform == "darwin":
        import resource
        initial_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    init_start = perf_counter()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    campplus = ort.InferenceSession(str(model_dir / "campplus.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    tok_sess = ort.InferenceSession(str(tok_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    init_ms = (perf_counter() - init_start) * 1000
    for vid, transcript, wav_path in refs:
        start = perf_counter()
        w16 = load_audio(wav_path, 16000)
        w24 = load_audio(wav_path, 24000)

        # 1. Speaker embedding (192-dim)
        fbank = kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        spk_emb = campplus.run(None, {campplus.get_inputs()[0].name: fbank.unsqueeze(0).numpy()})[0].reshape(-1).astype("<f4")

        # 2. Speech tokens (25 Hz)
        w_mel = whisper.log_mel_spectrogram(w16, n_mels=128)
        toks = tok_sess.run(None, {
            tok_sess.get_inputs()[0].name: w_mel.numpy(),
            tok_sess.get_inputs()[1].name: np.array([w_mel.shape[2]], dtype=np.int32),
        })[0].reshape(-1).astype("<i4")

        # 3. 24 kHz 80-bin mel (token_mel_ratio = 2)
        mel = mel_spectrogram(w24, n_fft=1920, num_mels=80, sampling_rate=24000, hop_size=480, win_size=1920, fmin=0, fmax=None, center=False)
        mel = mel.squeeze(0).transpose(0, 1).numpy().astype("<f4")  # [T_mel, 80]

        t_len = min(mel.shape[0] // 2, toks.shape[0])
        toks = toks[:t_len]
        mel = mel[:2 * t_len]

        (out_dir / f"{vid}.spk.bin").write_bytes(spk_emb.tobytes())
        (out_dir / f"{vid}.tok.bin").write_bytes(toks.tobytes())
        (out_dir / f"{vid}.mel.bin").write_bytes(mel.tobytes())

        prompt_text = f"You are a helpful assistant.<|endofprompt|>{transcript}" if args.version == 3 else transcript
        (out_dir / f"{vid}.json").write_text(json.dumps({
            "id": vid,
            "wav_sha256": hashlib.sha256(Path(wav_path).read_bytes()).hexdigest(),
            "prompt_text": prompt_text,
            "token_len": int(t_len),
            "mel_len": int(2 * t_len),
        }, ensure_ascii=False, indent=2))
        stats = {"version": args.version, "voice": vid, "token_len": int(t_len),
                 "mel_len": int(2 * t_len), "sessions_ms": init_ms,
                 "features_and_save_ms": (perf_counter() - start) * 1000}
        if sys.platform == "darwin":
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            stats.update(peak_rss_bytes=peak, peak_growth_since_setup_bytes=peak - initial_peak)
        if args.stats:
            print(json.dumps(stats))
        else:
            print(f"[v{args.version}] {vid}: tokens={t_len}, mel={2*t_len}x80")


if __name__ == "__main__":
    main()

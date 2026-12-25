#!/usr/bin/env python3
"""Persistent Kokoro v1.0 ONNX worker for voice-demo (zero-download, proper Mandarin tones)."""
import json
import os
import struct
import sys
from pathlib import Path

import sherpa_onnx


def main():
    repo_root = Path(__file__).resolve().parents[2]
    model_dir = repo_root / ".local" / "cpu" / "models" / "kokoro-int8-multi-lang-v1_0"
    lexicons = [
        str(model_dir / "lexicon-us-en.txt"),
        str(model_dir / "lexicon-zh.txt"),
        str(repo_root / "tools" / "cpu" / "lexicon-supplement.txt"),
    ]
    lexicon_arg = ",".join(p for p in lexicons if os.path.exists(p))

    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(model_dir / "model.int8.onnx"),
                voices=str(model_dir / "voices.bin"),
                tokens=str(model_dir / "tokens.txt"),
                lexicon=lexicon_arg,
                length_scale=1.0,
            ),
            provider="cpu",
            num_threads=4,
            debug=False,
        ),
        max_num_sentences=1,
        silence_scale=0.2,
    )
    if not cfg.validate():
        print("[kokoro-onnx] OfflineTtsConfig.validate() failed", file=sys.stderr, flush=True)
        sys.exit(1)

    tts = sherpa_onnx.OfflineTts(cfg)
    sr = int(tts.sample_rate)
    sys.stdout.buffer.write(f"READY {sr}\n".encode("utf-8"))
    sys.stdout.buffer.flush()

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            text = str(req["text"])
            sid = int(req.get("sid", 50))
            speed = float(req.get("speed", 1.0))
            audio = tts.generate(text, sid=sid, speed=speed)
            samples = audio.samples
            if not samples:
                sys.stdout.buffer.write(struct.pack("<I", 0))
                sys.stdout.buffer.flush()
                continue
            pcm = struct.pack(f"<{len(samples)}f", *samples)
            sys.stdout.buffer.write(struct.pack("<I", len(pcm)))
            sys.stdout.buffer.write(pcm)
            sys.stdout.buffer.flush()
        except Exception as e:
            print(f"[kokoro-onnx] error: {e}", file=sys.stderr, flush=True)
            sys.stdout.buffer.write(struct.pack("<I", 0))
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()

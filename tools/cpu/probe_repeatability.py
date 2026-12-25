#!/usr/bin/env python3
"""Ad-hoc repeatability probe for the Kokoro CPU prescreen.

Runs the same Z1 text / sid=52 / speed=1.0 / silence_scale=0.2 with
num_threads=1 and prints (sample_count, sha256(float32 samples)[:16]).
The Kokoro ONNX graph contains RandomNormalLike / RandomUniformLike source
noise and sherpa-onnx exposes no seed for Kokoro, so run this in a fresh
process to observe cross-process variation.

Usage:
    .local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py once
    .local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py warm
    .local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py twice
    .local/cpu/.venv/bin/python tools/cpu/probe_repeatability.py warm_twice

See results/screen/cpu/repeatability-probe.md for the observed output.
This probe is auxiliary and not part of the six-sentence prescreen.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / ".local" / "cpu" / "models" / "kokoro-int8-multi-lang-v1_0"
Z1 = "国航幺两三四，跑道洞九左，可以起飞。"
WARMUP = "塔台，你好。"


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("once", "warm", "twice", "warm_twice"):
        print(__doc__, file=sys.stderr)
        return 2
    mode = sys.argv[1]
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(MODEL_DIR / "model.int8.onnx"),
                voices=str(MODEL_DIR / "voices.bin"),
                tokens=str(MODEL_DIR / "tokens.txt"),
                lexicon=",".join(
                    [
                        str(MODEL_DIR / "lexicon-us-en.txt"),
                        str(MODEL_DIR / "lexicon-zh.txt"),
                    ]
                ),
            ),
            provider="cpu",
            num_threads=1,
        ),
        max_num_sentences=1,
    )
    tts = sherpa_onnx.OfflineTts(config)
    gen_config = sherpa_onnx.GenerationConfig()
    gen_config.sid = 52
    gen_config.speed = 1.0
    gen_config.silence_scale = 0.2

    def gen(text: str):
        audio = tts.generate(text, gen_config)
        samples = np.asarray(audio.samples, dtype=np.float32)
        return len(samples), hashlib.sha256(samples.tobytes()).hexdigest()[:16]

    if mode in ("warm", "warm_twice"):
        print("warmup", gen(WARMUP), flush=True)
    if mode in ("once", "warm"):
        print("Z1", gen(Z1), flush=True)
    elif mode in ("twice", "warm_twice"):
        print("Z1-1", gen(Z1), flush=True)
        print("Z1-2", gen(Z1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

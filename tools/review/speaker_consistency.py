#!/usr/bin/env python3
"""Compare VoiceBench short-phrase timbre offline, after timed runs.

Run from the repository root using .local/coreai/.venv/bin/python.
Pass --reference only for runs using the same authorized reference WAV.
Only the aggregate cosines and sample provenance leave memory.
"""

import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from make_blind_kit import iter_candidates
from review_runs import GROUP, group, source, validate_wav


CAMPPLUS = Path(__file__).resolve().parents[2] / ".local/demo-models/cosyvoice2-0.5b/campplus.onnx"
ZH = ("Z1", "Z2", "Z3", "Z4", "Z5")
EN = ("E1", "E2", "E3", "E4", "E5")
LIMITS = (
    "仅供筛选同席位双语音色复听样本。语种、内容、时长及合成伪影均可能影响余弦值。"
    "各样本对复用同一批短句，不能视为独立观测。缺失样本不补零。"
    "CosyVoice 的参考音处理也使用此编码器，对照存在同源偏差。"
    "不用于身份识别、正确性或放行判断，仍需人工盲听。"
)


def load_encoder(model):
    # Mirror the speaker-only path in tools/coreai/prep_cosyvoice_refs.py.
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def encode(path):
        audio, rate = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        waveform = torch.from_numpy(audio).unsqueeze(0)
        if rate != 16000:
            waveform = torchaudio.functional.resample(waveform, rate, 16000)
        features = kaldi.fbank(waveform, num_mel_bins=80, dither=0, sample_frequency=16000)
        features -= features.mean(dim=0, keepdim=True)
        return session.run(None, {name: features.unsqueeze(0).numpy()})[0].reshape(-1)

    return encode


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(length) or not length:
        raise ValueError("invalid speaker vector")
    return vector / length


def scores(vectors, left, right=None):
    pairs = list(combinations(left, 2) if right is None else product(left, right))
    values = [(float(vectors[a] @ vectors[b]), [a, b]) for a, b in pairs if a in vectors and b in vectors]
    minimum, worst = min(values, default=(None, None))
    return {
        "pairs": len(values), "expected_pairs": len(pairs),
        "mean": fmean(value for value, _ in values) if values else None,
        "min": minimum, "worst_pair": worst,
    }


def analyze(items, encode, reference=None):
    vectors, hashes, excluded = {}, {}, {}
    for sample, item in items.items():
        row = item["row"]
        if row["status"] != "ok":
            excluded[sample] = row["status"] or "missing status"
            continue
        if row["lang"] != ("zh-CN" if sample in ZH else "en-US"):
            excluded[sample] = "unexpected language"
            continue
        native = f"audio/{sample}-r{row['round']}-a{row['attempt']}.wav"
        if row["audio_path"] != native or row["backend"] in {"simulator", "mlx-python"}:
            excluded[sample] = "not a native VoiceBench WAV"
            continue
        path = Path(item["source_audio"])
        try:
            digest = validate_wav(path, row)
            vectors[sample] = normalize(encode(path))
            hashes[sample] = digest
        except Exception as exc:
            excluded[sample] = f"audio or extraction error ({type(exc).__name__})"

    metrics = {"zh_zh": scores(vectors, ZH), "en_en": scores(vectors, EN), "zh_en": scores(vectors, ZH, EN)}
    if reference is not None:
        vectors["reference"] = reference
        metrics["reference_zh"] = scores(vectors, ("reference",), ZH)
        metrics["reference_en"] = scores(vectors, ("reference",), EN)
    return {
        "zh_count": len(set(ZH) & hashes.keys()), "en_count": len(set(EN) & hashes.keys()),
        "missing": [sample for sample in ZH + EN if sample not in items],
        "excluded": excluded, "wav_sha256": hashes, "scores": metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, action="extend", nargs="+", required=True,
                        help="Explicit VoiceBench sentences.csv files. May repeat.")
    parser.add_argument("--reference", type=Path, help="Authorized reference WAV, scored separately by language")
    parser.add_argument("--campplus", type=Path, default=CAMPPLUS, help="Local campplus.onnx")
    parser.add_argument("--out", type=Path, help="New JSON file. Default stdout.")
    args = parser.parse_args(argv)
    if args.out and args.out.exists():
        parser.error("choose a new output file")

    groups, inputs = defaultdict(dict), []
    for path in args.csv:
        info = dict(source(path), warmup=0, other_samples=0, short=0)
        for item in iter_candidates(path):
            row = item["row"]
            sample = row["sample_id"]
            if row["phase"] == "warmup":
                info["warmup"] += 1
            elif sample not in ZH + EN:
                info["other_samples"] += 1
            else:
                key = group(item, "round", "attempt")
                if sample in groups[key]:
                    parser.error(f"duplicate {sample} for {key} in {path}")
                groups[key][sample] = item
                info["short"] += 1
        inputs.append(info)
    if not groups:
        parser.error("no non-warmup Z1–Z5 or E1–E5 records")

    report = {
        "limitations": LIMITS, "inputs": inputs, "tool": source(Path(__file__)),
        "encoder": {**source(args.campplus), "provider": "CPUExecutionProvider",
                    "sample_rate": 16000, "mel_bins": 80, "centering": "per utterance and bin"},
        "reference": None, "groups": [],
    }
    encode = load_encoder(args.campplus)
    reference = None
    if args.reference:
        validate_wav(args.reference, {})
        reference = normalize(encode(args.reference))
        report["reference"] = source(args.reference)
    for key, items in groups.items():
        identity = dict(zip((*GROUP, "round", "attempt"), key))
        report["groups"].append({**identity, **analyze(items, encode, reference)})
    output = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as file:
            print(output, file=file)
    else:
        print(output)


if __name__ == "__main__":
    main()

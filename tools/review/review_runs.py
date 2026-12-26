#!/usr/bin/env python3
"""Prepare anonymous listening copies and optionally screen original VoiceBench WAVs offline."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import wave

import numpy as np

import asr_screen as asr
from make_blind_kit import anonymize, iter_candidates
import vhf_effect as vhf


GROUP = ("run_id", "config_id", "backend", "model_id", "model_revision", "voice",
         "phase", "load_condition", "seed_group", "streaming")
IDENTITY = (*GROUP, "round", "attempt", "sample_id", "lang", "seed", "status", "error")
RMS_DBFS = -23.0
PEAK_LIMIT = 0.98
LISTENER_GUIDE = """# 双语听辨

1. 按 listening_sheet.csv 的行序先听干声，独立记录呼号、数字、单位、方向和动作，再听电台副本。听不清的地方写“？”并注明时间。原始听写请保留，不根据复听结果回填。
2. 记录左右混淆、音量或语速变化、口音和尾音异常。韵律与尾音分别打 1–5 分，1 表示明显影响听辨，5 表示自然清楚。
3. 完成单句听写后按 sequence.csv 中的序号和位置分组回听。同组中英文是否像同一位管制员？写出判断和理由。音色一致性从 1（明显换人）到 5（高度一致），无法判断时留空并写明原因。
4. 填写听者和日期，交卷后再核对答案。
"""


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, action="extend", nargs="+", required=True,
                        help="Explicit sentences.csv files. May repeat. No directory search.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--run-id", action="append", help="Exact run_id. May repeat.")
    parser.add_argument("--round", action="append", help="CSV round, including 0. May repeat.")
    parser.add_argument("--phase", action="append", help="Exact phase. Default all except warmup. May repeat.")
    parser.add_argument("--samples", help="Comma-separated sample IDs. Default all.")
    parser.add_argument("--seed", type=int, default=20261226, help="Shuffle and spot-check seed, independent of TTS")
    parser.add_argument("--kit", choices=("all", "review", "none"), default="all",
                        help="review limits sustained copies to exceptions and spot checks. ASR always uses all original dry WAVs.")
    parser.add_argument("--asr", action="store_true", help="Enable local MLX ASR after measurements")
    parser.add_argument("--model", type=Path, default=asr.ROOT / asr.DEFAULT_MODEL,
                        help="Local directory of a pinned ASR preset")
    parser.add_argument("--cache-dir", type=Path, help="Default OUT/../asr-cache. Only successful decodes are reused.")
    parser.add_argument("--corpus", type=Path, default=asr.ROOT / "Resources/corpus.v1.json")
    parser.add_argument("--answers", type=Path, default=asr.ROOT / "Resources/answers.v1.json")
    args = parser.parse_args(argv)
    if len({path.resolve() for path in args.csv}) != len(args.csv):
        parser.error("duplicate --csv input")
    if "warmup" in (args.phase or []):
        parser.error("warmup is always excluded")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Use a fresh directory to preserve listener forms.")
    return args


def source(path):
    return {"path": asr._display_path(path), "sha256": asr._sha256_file(path)}


def save_table(path, columns, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def select(args):
    samples = args.samples.split(",") if args.samples else None
    filters = {"run_id": args.run_id, "phase": args.phase, "round": args.round, "sample_id": samples}
    selected, inputs, errors = [], [], []
    for path in args.csv:
        counts = Counter()
        try:
            info = source(path)
            for candidate in iter_candidates(path):
                row = candidate["row"]
                if row.get("phase") == "warmup":
                    counts["warmup"] += 1
                elif any(values and row.get(key) not in values for key, values in filters.items()):
                    counts["filtered"] += 1
                else:
                    counts["selected"] += 1
                    selected.append(candidate)
            if not counts:
                errors.append(f"{path} has no sentence records")
            inputs.append({**info, **counts})
        except (OSError, csv.Error, UnicodeError) as exc:
            errors.append(f"{path}: {exc}")
    for key, requested in filters.items():
        missing = set(requested or []) - {item["row"].get(key) for item in selected}
        if missing:
            errors.append(f"no matching {key}: {sorted(missing)}")
    if not selected:
        errors.append("empty selection")
    return selected, inputs, errors


def local_model(path):
    # The preloaded directory, not a repository name, is passed to mlx-audio.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from mlx_audio.stt.utils import load_model

    return load_model(path)


class Recognizer:
    """Load at most once. A cache hit never copies IDs, answers or screening results."""

    def __init__(self, path, cache):
        self.path = path.resolve()
        self.model = None
        self.error = None
        self.meta = {"runtime": asr._runtime_metadata(), "temperature": 0.0, "initial_prompt": None,
                     "model_dir": asr._display_path(path)}
        try:
            if path.name not in asr.MODEL_PRESETS:
                raise ValueError(f"unknown local ASR preset: {path.name}")
            self.meta["model"] = asr._select_model_metadata(path, None, None)
            self.meta["frontend"] = {p.name: asr._sha256_file(p) for p in sorted(path.iterdir())
                                     if p.is_file() and p.suffix in {".json", ".txt", ".model"}}
            fingerprint = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode()).hexdigest()
            self.cache = cache / fingerprint
            self.cache.mkdir(parents=True, exist_ok=True)
            self.meta["cache"] = asr._display_path(self.cache)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def transcribe(self, audio, sha256, lang):
        if self.error:
            raise RuntimeError(self.error)
        language = lang.split("-", 1)[0].lower()
        if language not in {"zh", "en"}:
            raise ValueError(f"unsupported language hint: {lang}")
        file = self.cache / f"{language}-{sha256}.json"
        if file.exists():
            record = json.loads(file.read_text(encoding="utf-8"))
            if record["sha256"] != sha256 or record["language_hint"] != language:
                raise ValueError(f"invalid cache record: {file}")
            result, cached = record["result"], True
        else:
            if self.model is None:
                try:
                    self.model = local_model(self.path)
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    raise
            result = asr.transcribe_one(self.model, audio, self.meta["model"]["model_type"], language)
            cached = False
        if not cached and result["text"].strip():
            temp = file.with_suffix(f".{os.getpid()}.tmp")
            asr._write_json(temp, {"sha256": sha256, "language_hint": language, "result": result})
            temp.replace(file)
        return result, cached


def validate_wav(path, row):
    with wave.open(str(path), "rb") as wav:
        n, rate, channels = wav.getnframes(), wav.getframerate(), wav.getnchannels()
        for key, value in (("samples", n), ("sample_rate", rate), ("channels", channels)):
            if row.get(key) and int(row[key]) != value:
                raise ValueError(f"{key} differs between CSV and WAV")
        if not n or rate <= 0 or wav.getsampwidth() != 2:
            raise ValueError("expected non-empty PCM16")
        pcm = wav.readframes(n)
        if len(pcm) != 2 * channels * n or not any(pcm):
            raise ValueError("truncated or silent WAV")
    return asr._sha256_file(path)


def screen(item, references, answers, recognizer, converter):
    row = item["row"]
    path = Path(item["source_audio"])
    item.update(flags=[], asr_status="not_requested", screened=False)
    if row.get("status") != "ok":
        item.update(asr_status="tts_failed", review_error=row.get("error") or row.get("status"))
        return
    try:
        item["wav_sha256"] = validate_wav(path, row)
    except Exception as exc:
        item.update(asr_status="invalid_audio", review_error=f"{type(exc).__name__}: {exc}")
        return
    ref = references.get(row.get("sample_id"))
    if not ref or ref["lang"] != row.get("lang") or (row.get("text") and row["text"] != ref["text"]):
        item["reference_error"] = "missing or mismatched sample, text or language"
    else:
        item["expected_text"] = ref["text"]
    if recognizer is None:
        return
    try:
        result, cached = recognizer.transcribe(path, item["wav_sha256"], row["lang"])
        if not result["text"].strip():
            item["empty_output"] = result
            raise ValueError("empty ASR transcript")
        item.update(transcript=result, cache_hit=cached, asr_status="ok")
        normalized, steps = asr.normalize_transcript(result["text"], converter)
        item.update(normalized_text=normalized, normalization_steps=steps)
        if "reference_error" not in item:
            comparison = asr.compare_fields(normalized, ref, answers)
            item.update(comparison=comparison, flags=comparison["flags"], screened=True)
    except Exception as exc:
        item["asr_status"] = "comparison_failed" if "transcript" in item else "asr_failed"
        item["review_error"] = f"{type(exc).__name__}: {exc}"


def group(item, *extra):
    return tuple(item["row"].get(key) for key in (*GROUP, *extra))


def set_priorities(items, seed):
    pool = defaultdict(list)
    for item in items:
        if not item["screened"]:
            item["priority"] = "unscreened"
        elif item["flags"]:
            item["priority"] = "alarm"
        else:
            item["priority"] = "routine"
            pool[group(item, "round", "lang")].append(item)
    rng = random.Random(seed)
    for candidates in pool.values():
        rng.choice(candidates)["priority"] = "spot_check"
        # An inserted word or a repeated suffix can be a transcript convention.
        # Keep the field result, but always audition the ambiguous readout as well.
        for item in candidates:
            runway = item["comparison"]["observed"].get("runway") or {}
            side = runway.get("selected") or {}
            if side.get("intervening_tokens") or len(side.get("all_sides", [])) > 1:
                item["priority"] = "spot_check"
                item["spot_check_reason"] = "ambiguous_runway_side"


def matched(samples):
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    peak = float(np.max(np.abs(samples)))
    if not rms:
        raise ValueError("silent listening copy")
    gain = min(10 ** (RMS_DBFS / 20) / rms, PEAK_LIMIT / peak)
    return samples * gain, gain


def listening_kit(items, args):
    listener = args.out / "listener"
    for folder in ("audio", "vhf"):
        (listener / folder).mkdir(parents=True)
    clips, copies, blocks = [], {}, defaultdict(list)
    for token, item in anonymize(items, args.seed):
        row = item["row"]
        if not item.get("wav_sha256"):
            continue
        if args.kit == "review" and row.get("phase") == "sustained" and item["priority"] == "routine":
            continue
        dry, radio = f"audio/{token}.wav", f"vhf/{token}.wav"
        digest = item["wav_sha256"]
        try:
            if digest in copies:
                old_dry, old_radio, gains = copies[digest]
                shutil.copyfile(listener / old_dry, listener / dry)
                shutil.copyfile(listener / old_radio, listener / radio)
            else:
                samples, rate = vhf.read_wav(item["source_audio"])
                clean, dry_gain = matched(samples)
                filtered, vhf_gain = matched(vhf.vhf_samples(samples, rate))
                vhf.write_wav(str(listener / dry), clean, rate)
                vhf.write_wav(str(listener / radio), filtered, rate)
                gains = {"dry": dry_gain, "vhf": vhf_gain}
                copies[digest] = dry, radio, gains
        except Exception as exc:
            item["kit_error"] = f"{type(exc).__name__}: {exc}"
            continue
        item.update(anonymous_id=token, audio_file=dry, vhf_file=radio, listening_gain=gains)
        clips.append(item)
    # Keep the model hidden. The second pass follows synthesis order within
    # each configuration and round, so that switching languages is audible.
    for item in items:
        if "anonymous_id" in item:
            blocks[group(item, "round", "attempt")].append(item)
    order = list(blocks.values())
    random.Random(args.seed + 1).shuffle(order)
    sequences = []
    for index, block in enumerate(order, 1):
        for position, item in enumerate(block, 1):
            sequences.append(dict(sequence=f"S{index:04d}", position=position, **item))
    paths = ["anonymous_id", "audio_file", "vhf_file"]
    (listener / "README.md").write_text(LISTENER_GUIDE, encoding="utf-8")
    save_table(listener / "listening_sheet.csv", [
        *paths, "dry_transcription", "vhf_transcription", "prosody_1_5", "tail_1_5",
        "left_right_confusion", "volume_jump", "rate_change", "accent", "tail_issue",
        "notes", "listener", "date",
    ], clips)
    save_table(listener / "sequence.csv", [
        "sequence", "position", *paths, "same_seat_voice", "consistency_1_5", "reason", "listener", "date",
    ], sequences)
    keys = [*paths, "source_csv", "source_line", "source_audio", "wav_sha256", "listening_gain"]
    asr._write_json(args.out / "answer_key.json", {
        "seed": args.seed, "order": [
            {**item["row"], **{key: item[key] for key in keys}, "text": item.get("expected_text")}
            for item in clips
        ],
    })
    return len(clips)


def summarize(items):
    counts = Counter(item["asr_status"] for item in items)
    return {
        "attempts": len(items),
        "tts_failed": counts["tts_failed"],
        "invalid_audio": counts["invalid_audio"],
        "asr_failed": counts["asr_failed"],
        "comparison_failed": counts["comparison_failed"],
        "not_requested": counts["not_requested"],
        "reference_errors": sum("reference_error" in item for item in items),
        "kit_errors": sum("kit_error" in item for item in items),
        "transcribed": sum("transcript" in item for item in items),
        "cache_hits": sum(bool(item.get("cache_hit")) for item in items),
        "screened": sum(item["screened"] for item in items),
        "alarms": sum(bool(item["flags"]) for item in items),
        "no_asr_alarm": sum(item["screened"] and not item["flags"] for item in items),
        "spot_checks_requested": sum(item["priority"] == "spot_check" for item in items),
        "human_reviewed": 0, "unresolved": len(items), "confirmed_errors": 0,
    }


def reports(items, manifest, out):
    groups = defaultdict(list)
    queue = []
    completed = out / ".attempts.tmp"
    with completed.open("w", encoding="utf-8") as file:
        for item in items:
            groups[group(item)].append(item)
            print(json.dumps(item, ensure_ascii=False), file=file)
            queue.append({
                **item["row"], **item,
                "flags": " ".join(item["flags"]),
                "raw_text": item.get("transcript", {}).get("text"),
            })
    completed.replace(out / "attempts.jsonl")
    by_run = [{**dict(zip(GROUP, key)), **summarize(rows)} for key, rows in groups.items()]
    totals = summarize(items)
    save_table(out / "summary.csv", [*GROUP, *totals], by_run)
    columns = [
        "anonymous_id", *IDENTITY, "source_csv", "source_line", "source_audio", "wav_sha256",
        "asr_status", "cache_hit", "screened", "alarm", "flags", "raw_text", "normalized_text",
        "expected_text", "review_error", "reference_error", "kit_error",
    ]
    save_table(out / "field_comparison.csv", columns, queue)
    priorities = ["alarm", "unscreened", "spot_check", "routine"]
    save_table(out / "human_review_queue.csv", [
        "priority", *columns, "human_transcription", "manual_verdict", "false_alarm", "missed_alarm",
        "review_notes", "reviewer", "review_date",
    ], sorted(queue, key=lambda entry: priorities.index(entry["priority"])))
    manifest["summary"] = totals
    manifest["flag_counts"] = Counter(flag for item in items for flag in item["flags"])
    asr._write_json(out / "summary.json", manifest)
    print(json.dumps({**totals, "clips": manifest["clips"], "out": str(out)}, ensure_ascii=False))
    for error in manifest["input_errors"]:
        print(error, file=sys.stderr)
    incomplete = ("tts_failed", "invalid_audio", "asr_failed", "comparison_failed", "reference_errors", "kit_errors")
    return 2 if manifest["input_errors"] or any(totals[key] for key in incomplete) else 0


def main(argv=None):
    args = arguments(argv)
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    if answers["corpus"]["sha256"] != asr._sha256_file(args.corpus):
        raise SystemExit("answers and corpus SHA-256 mismatch")
    texts = {row["id"]: (row["text"], row["lang"]) for row in corpus["entries"]}
    references = {ref["id"]: ref for ref in answers["entries"]
                  if texts.get(ref["id"]) == (ref["text"], ref["lang"])}
    items, inputs, errors = select(args)
    args.out.mkdir(parents=True)
    manifest = {
        "generated_at_utc": asr._utc_now(), "disclaimer": asr.DISCLAIMER,
        "inputs": inputs, "input_errors": errors, "command": sys.argv[1:] if argv is None else argv,
        "tools": [source(Path(__file__).with_name(name)) for name in
                  ("review_runs.py", "asr_screen.py", "make_blind_kit.py", "vhf_effect.py")],
        "corpus": source(args.corpus), "answers": {**source(args.answers), "status": answers["status"],
            "version": answers["version"], "frozen": answers.get("frozen")},
        "listening": {"seed": args.seed, "mode": args.kit, "target_rms_dbfs": RMS_DBFS,
                      "peak_limit": PEAK_LIMIT, "vhf_band_hz": [vhf.BAND_LOW_HZ, vhf.BAND_HIGH_HZ],
                      "compression_ratio": vhf.RATIO, "threshold_dbfs": vhf.THRESHOLD_DBFS,
                      "attack_ms": vhf.ATTACK_MS, "release_ms": vhf.RELEASE_MS},
        "clips": 0, "asr": None,
    }
    recognizer, converter = None, None
    if args.asr and items:
        recognizer = Recognizer(args.model, args.cache_dir or args.out.parent / "asr-cache")
        converter = asr._load_opencc()
        manifest["asr"] = {**recognizer.meta, "opencc": converter is not None,
                           "audio": "original dry WAV", "language_hint": "CSV lang",
                           "confidence": "Stored per segment when supplied. No inferred scores."}
    # Preserve completed attempts even if a long ASR process is interrupted.
    # The final report adds the listening IDs and priorities atomically.
    with (args.out / "attempts.jsonl").open("w", encoding="utf-8") as progress:
        for number, item in enumerate(items, 1):
            screen(item, references, answers, recognizer, converter)
            item["alarm"] = bool(item["flags"]) if item["screened"] else None
            print(json.dumps(item, ensure_ascii=False), file=progress, flush=True)
            if number % 25 == 0 or item.get("review_error"):
                print(f"[review] {number}/{len(items)} {item['asr_status']} {item.get('review_error', '')}", flush=True)
    set_priorities(items, args.seed)
    if args.kit != "none":
        manifest["clips"] = listening_kit(items, args)
    return reports(items, manifest, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

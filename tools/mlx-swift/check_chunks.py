#!/usr/bin/env python3
"""Audit Qwen3-TTS native frame boundaries and PCM joins from existing VoiceBench runs."""
import argparse
from array import array
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import wave

RATE = 24_000
FRAME = 1_920


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_end(meta, metrics, stream):
    fast = meta["engine"] == "fast"
    expected = "observed" if fast or stream else "inferred"
    check(metrics.get("eos") == expected, "missing end-of-speech evidence")
    if expected == "observed":
        check(metrics.get("eosTokenID") == int(meta["codec_eos_token_id"]),
              "missing or wrong codec EOS token")
    if fast:
        check(0 < metrics["codecFrames"] < metrics.get("frameLimit", 0),
              "missing or exhausted Fast frame budget")


def playback(events, row, stream):
    # Preserve the onset measured on the original float PCM, before WAV quantization.
    onset = round(float(row["speech_onset_ms"]) * RATE / 1000)
    check(0 <= onset < events[-1]["cumulativeSamples"], "speech onset outside waveform")
    speech = next(e for e in events if e["cumulativeSamples"] > onset)
    check(math.isclose(speech["arrivalMs"], float(row["first_speech_block_ms"]), abs_tol=0.001),
          "first speech block and CSV disagree")
    ready = next((i for i, e in enumerate(events)
                  if e["cumulativeSamples"] >= onset + RATE // 5), None)
    if ready is None:
        check(not row["buffer_ready_ms"] and not row["underruns"], "impossible buffer readiness")
        return None
    start = events[ready]["arrivalMs"]
    check(math.isclose(start, float(row["buffer_ready_ms"]), abs_tol=0.001),
          "200 ms buffer and CSV disagree")
    if not stream or len(events) == 1:
        check(not row["underruns"], "underruns do not apply to a single block")
        return None
    end = start + (events[ready]["cumulativeSamples"] - onset) * 1000 / RATE
    underruns = 0
    for event in events[ready + 1:]:
        if event["arrivalMs"] > end + 1e-6:
            underruns += 1
            end = event["arrivalMs"]
        end += event["samples"] * 1000 / RATE
    check(underruns == int(row["underruns"]), "continuous playback simulation and CSV disagree")
    return underruns


def audit(run, row):
    key = f'{row["phase"]}-r{row["round"]}-a{row["attempt"]}'
    snapshot = json.loads((run / f"config-{key}.json").read_text())
    config, meta = snapshot["config"], snapshot["backendMetadata"]
    check(row["run_id"] == config["runID"] and row["sample_id"] in (config.get("sampleIDs") or [row["sample_id"]]),
          "run or sample ID differs from config")
    strategy = row["seed_group"]
    check(strategy == config["seedGroup"] and strategy in ("fixed", "variable", "explicit"),
          "invalid seed group")
    if strategy == "explicit":
        seed = int(config["seed"])
    else:
        prefix = "corpus-v1" if strategy == "fixed" else "var-v1|" + row["round"]
        seed_key = (prefix + "|" + row["sample_id"]).encode()
        seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "big")
    check(seed == int(row["seed"]), "seed and policy disagree")
    check(row["backend"] == "mlx-swift", "expected mlx-swift")
    check(all(row[k] == meta[k] for k in ("model_id", "model_revision", "voice")),
          "CSV model, revision or voice differs from config")
    path = run / row["chunks_path"]
    events = [json.loads(line) for line in path.read_text().splitlines()]
    check(events and len(events) == int(row["chunk_count"]), "chunk count mismatch")
    with wave.open(str(run / row["audio_path"]), "rb") as wav:
        check(wav.getframerate() == int(row["sample_rate"]) == RATE
              and wav.getnchannels() == int(row["channels"]) == 1 and wav.getsampwidth() == 2,
              "expected 24 kHz mono PCM16")
        pcm = array("h", wav.readframes(wav.getnframes()))
        if sys.byteorder == "big":
            pcm.byteswap()
        check(len(pcm) == wav.getnframes() == int(row["samples"]), "truncated or mismatched WAV")

    check(row["streaming"] == str(config["stream"]).lower(), "stream mode differs from config")
    stream = row["streaming"] == "true"
    full = FRAME * int(meta["streaming_chunk_tokens"])
    check(full == FRAME * max(1, int(float(meta["streaming_interval_seconds"]) * 12.5)),
          "configured interval and frame count disagree")
    steady = None
    initial = int(meta.get("fast_initial_frames", 8))
    check(1 <= initial <= 64 and ("fast_initial_frames" not in meta or "fast_steady_frames" in meta),
          "invalid initial frame budget")
    requested = config.get("backendConfig", {})
    check(int(requested.get("fast_initial_frames", 8)) == initial, "wrong initial frame budget")
    if "fast_steady_frames" in meta:
        steady = int(meta["fast_steady_frames"])
        check(stream and meta["engine"] == "fast" and 1 <= steady <= 32,
              "invalid fast_steady_frames or streaming mode")
    if not stream:
        check(len(events) == 1, "whole synthesis must emit only once")
    joined = 0
    last = 0.0
    # Zero-based positions for exact PCM16 duplicates. Silence is listed independently.
    seen = {}
    repeats = []
    zeros = []
    jumps = []
    for index, event in enumerate(events):
        count = event["samples"]
        t = event["arrivalMs"]
        check(event["index"] == index and event["sampleRate"] == RATE and count > 0,
              f"invalid event {index}")
        check(last <= t <= float(row["total_ms"]) + 0.001, f"timestamp outside request at {index}")
        check(joined + count == event["cumulativeSamples"] <= len(pcm),
              f"non-contiguous PCM at {index}")
        if stream:
            # joined is generated PCM only. A chunk crossing eight frames keeps its initial size.
            limit = steady * FRAME if steady is not None and joined >= initial * FRAME else full
            check(count % FRAME == 0 and count <= limit, f"invalid frame count at {index}")
            check(index == len(events) - 1 or count == limit, f"short non-final chunk at {index}")
        if joined:
            jump = abs(pcm[joined] - pcm[joined - 1]) / 32767
            jumps.append((jump, index))
        chunk = pcm[joined:joined + count]
        raw = chunk.tobytes()
        if not any(chunk):
            zeros.append(index)
        elif raw in seen:
            repeats.append([seen[raw], index])
        else:
            seen[raw] = index
        joined += count
        last = t
    check(joined == len(pcm), "missing final PCM")
    check(len(zeros) < len(events), "all chunks are silent")
    frames, residue = divmod(joined, FRAME)
    # Upstream's proportional cut of reference audio can round down by one sample.
    check(frames > 0 and (residue == 0 or
          (residue == 1 and not stream and meta["tts_model_type"] == "base"
           and meta["engine"] == "upstream")),
          "WAV does not end on a codec frame")
    check(abs(events[0]["arrivalMs"] - float(row["first_chunk_ms"])) <= 0.001,
          "first arrival and CSV disagree")
    check(abs(float(row["rtf"]) - float(row["total_ms"]) * RATE / (1000 * joined)) <= 0.00002,
          "RTF and PCM duration disagree")
    metrics = {}
    if "eos_verification" in meta:
        metrics = json.loads(path.with_suffix(".metrics.json").read_text())
        check(metrics["sampleID"] == row["sample_id"] and metrics["codecFrames"] == frames,
              "diagnostic frame count differs from WAV")
        language = meta.get("voice_dialect_override", "none")
        if language == "none":
            language = {"zh-CN": "Chinese", "en-US": "English"}[row["lang"]]
        token = metrics["codecLanguageID"]
        check(metrics["codecLanguage"] == language
              and f'{row["lang"]}->{language}({token})' in meta["language"],
              "language or dialect differs between request and diagnostics")
        if meta["tts_model_type"] == "custom_voice":
            check(str(metrics["speakerID"]) == meta["voice_speaker_id"],
                  "speaker ID differs between request and diagnostics")
        else:
            check("speakerID" not in metrics and "reference_audio_sha256" in meta
                  and "reference_text_sha256" in meta, "missing reference conditioning")
            if meta["engine"] == "fast":
                shape = json.loads(meta["reference_speech_codes_shape"])
                check(len(shape) == 3 and shape[:2] == [1, 16] and shape[2] > 0,
                      "unexpected reference codec shape")
                # Three role tokens, six language/speaker positions, text EOS and codec BOS.
                prefill = 11 + int(meta["reference_text_tokens"]) + metrics["targetTokenCount"] + shape[2]
                check(metrics["prefillTokens"] == prefill, "reference prefill length mismatch")
                check(metrics["decoderReferenceFrames"] == (min(25, shape[2]) if stream else shape[2]),
                      "incorrect decoder reference context")
        check_end(meta, metrics, stream)
        if meta.get("trace_codes") == "true":
            check(len(metrics["firstCodebookIDs"]) == frames, "first-code trace length mismatch")
            if meta["engine"] == "fast":
                codes = metrics["codecCodes"]
                check(all(len(frame) == 16 for frame in codes)
                      and [frame[0] for frame in codes] == metrics["firstCodebookIDs"],
                      "inconsistent residual-code trace")
    peak, boundary = max(jumps, default=(None, None))
    return dict(engine=meta.get("engine", "unrecorded"), model_id=row["model_id"],
                model_revision=row["model_revision"], streaming=stream, frames=frames,
                chunks=len(events), stream_applicable=stream and len(events) > 1,
                seed=str(seed), pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                language=metrics.get("codecLanguage"), voice=row["voice"],
                first_chunk_duration_ms=events[0]["samples"] * 1000 / RATE,
                last_chunk_duration_ms=events[-1]["samples"] * 1000 / RATE,
                last_minus_first_arrival_ms=round(last - events[0]["arrivalMs"], 3),
                max_boundary_jump=peak, max_jump_before_chunk=boundary,
                repeated_pcm_chunks=repeats, silent_chunks=zeros,
                underruns=playback(events, row, stream),
                eos=metrics.get("eos", "unrecorded"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="directories containing sentences.csv")
    args = parser.parse_args()
    failed = False
    for run in args.runs:
        try:
            with (run / "sentences.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            check(rows, "empty sentences.csv")
        except (ValueError, OSError, csv.Error) as exc:
            print(json.dumps(dict(run=str(run), error=str(exc))))
            failed = True
            continue
        for row in rows:
            result = {k: row.get(k) for k in ("run_id", "phase", "round", "attempt", "sample_id", "status")}
            try:
                check(row["status"] == "ok", row.get("error") or "failed request")
                result.update(audit(run, row))
            except (KeyError, TypeError, ValueError, OSError, wave.Error, EOFError, StopIteration) as exc:
                result["error"] = str(exc)
                failed = True
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

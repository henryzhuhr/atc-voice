#!/usr/bin/env python3
"""ATC Voice — MLX Python prescreen for Qwen3-TTS 0.6B CustomVoice 8-bit.

This tool is deliberately a *prescreen* helper, not the Swift formal timing
harness described in docs/benchmark.md. It generates the six core sentences
from docs/corpus.md with one fixed voice, writes native-rate mono WAVs and
records machine-readable provenance (model revision, package versions,
generation parameters, per-sentence audio metadata and wall-clock time).

Wall-clock values here are Python prescreen information only. They are not
formal benchmark results, and a generated WAV is not a pass: per
docs/benchmark.md §模型与声线预筛, the WAVs must be human-listened and
transcribed before any keep/drop decision. This script performs no listening
and no ASR.

Typical use (from the repository root, with the project venv):

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    .local/mlx/venv/bin/python tools/mlx/prescreen.py \
        --model "$SNAPSHOT_DIR" \
        --out-root results/screen/mlx \
        --run-id 20261225T003000Z-vivian \
        --voice Vivian \
        --sentences core6

Exit codes: 0 = all requested sentences generated and WAVs verified,
3 = run finished but at least one requested sentence failed/timed out,
1 = fatal run error (e.g. model load failed; partial results are still written),
2 = argument/input validation error (no run directory is created).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
import wave
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA = "atc-voice.mlx-prescreen.v1"
KIND = "python_prescreen"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = REPO_ROOT / "results" / "screen" / "mlx"
DEFAULT_CORPUS = REPO_ROOT / "docs" / "corpus.md"
DEFAULT_MODEL_REPO = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
DEFAULT_VOICE = "Vivian"
DEFAULT_SEED = 20261225
CORE6 = ("Z1", "E1", "Z4", "E4", "C1", "A3")
EXPECTED_NATIVE_SAMPLE_RATE = 24000

# Verbatim copy of the six core sentences from docs/corpus.md §固定语料
# (frozen plan, 2026-12-25). It is only used to detect accidental drift in the
# corpus file. The text actually synthesized is always read from --corpus.
REFERENCE_CORE6 = {
    "Z1": "国航幺两三四，跑道洞九左，可以起飞。",
    "E1": "Air China One Two Three Four, Runway Zero Niner Left, cleared for takeoff.",
    "Z4": "国航洞幺拐，跑道洞九右外等待。",
    "E4": "Air China Zero One Seven, hold short of Runway Zero Niner Right.",
    "C1": "国航幺两三四，滑行至跑道两拐右外等待，联系塔台幺幺八点幺。",
    "A3": "川航八六三三，复飞，爬升保持高度幺两洞洞米。",
}

# Files hashed for the model provenance record (relative to the snapshot dir).
# Missing optional files are recorded as absent, not treated as errors.
MODEL_HASH_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
    "model.safetensors",
    "speech_tokenizer/config.json",
    "speech_tokenizer/preprocessor_config.json",
    "speech_tokenizer/model.safetensors",
)

PACKAGE_NAMES = (
    "mlx",
    "mlx-audio",
    "mlx-metal",
    "numpy",
    "scipy",
    "transformers",
    "tokenizers",
    "safetensors",
    "huggingface-hub",
    "miniaudio",
    "soundfile",
    "tqdm",
    "kernels",
)

ENV_NAMES = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
    "HF_HOME",
    "HF_HUB_CACHE",
    "UV_CACHE_DIR",
    "PYTHONHASHSEED",
    "MLX_METAL_*",
)

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
CORPUS_ROW_RE = re.compile(r"^\|\s*([A-Z]\d+)\s*\|\s*(.+?)\s*\|\s*$")
ANSWER_ROW_RE = re.compile(
    r"^\|\s*([A-Z]\d+(?:[、,，/][A-Z]\d+)*)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$"
)


class PrescreenError(Exception):
    """Input/validation problem detected before a run directory is created."""


class SentenceTimeout(RuntimeError):
    """Raised by the per-sentence SIGALRM timeout."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def repo_relative(path: Path) -> str:
    """Path relative to the repository root when possible, else absolute."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def write_json_atomic(path: Path, obj: Any) -> None:
    """Write strict JSON (no NaN/Infinity) atomically with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_capture(cmd: list[str], timeout: float = 5.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def package_versions() -> dict[str, Optional[str]]:
    versions: dict[str, Optional[str]] = {}
    for dist in PACKAGE_NAMES:
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def host_info() -> dict[str, Any]:
    mem = run_capture(["sysctl", "-n", "hw.memsize"])
    cpu = run_capture(["sysctl", "-n", "machdep.cpu.brand_string"])
    build = run_capture(["sw_vers", "-buildVersion"])
    product = run_capture(["sw_vers", "-productVersion"])
    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "macos_version": product or platform.mac_ver()[0],
        "macos_build": build,
        "cpu_brand": cpu,
        "cpu_count": os.cpu_count(),
        "memory_bytes": int(mem) if mem and mem.isdigit() else None,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "uname": " ".join(platform.uname()),
    }


def environment_record() -> dict[str, Optional[str]]:
    rec: dict[str, Optional[str]] = {}
    for name in ENV_NAMES:
        if name.endswith("*"):
            prefix = name[:-1]
            for key in sorted(os.environ):
                if key.startswith(prefix):
                    rec[key] = os.environ.get(key)
        else:
            rec[name] = os.environ.get(name)
    return rec


def section_text(raw: str, title: str) -> str:
    m = re.search(rf"^##\s+{re.escape(title)}\s*$", raw, flags=re.M)
    if not m:
        raise PrescreenError(f"corpus is missing the '## {title}' section")
    rest = raw[m.end() :]
    nxt = re.search(r"^##\s+", rest, flags=re.M)
    return rest[: nxt.start()] if nxt else rest


def parse_corpus(corpus_path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = corpus_path.read_text(encoding="utf-8")
    section = section_text(raw, "固定语料")
    rows: list[dict[str, Any]] = []
    for line in section.splitlines():
        m = CORPUS_ROW_RE.match(line.strip())
        if not m:
            continue
        rows.append({"id": m.group(1), "text": m.group(2).strip()})
    if not rows:
        raise PrescreenError(f"no rows found in '## 固定语料' of {corpus_path}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise PrescreenError("duplicate sentence ids in docs/corpus.md fixed corpus")
    for i, row in enumerate(rows):
        row["row_index"] = i
        row["text_sha256"] = sha256_text(row["text"])
    return rows, sha256_text(raw)


def check_reference_core6(corpus_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Hard-check that the docs text still equals the frozen six-sentence text."""
    by_id = {r["id"]: r["text"] for r in corpus_rows}
    mismatches = []
    for sid, expected in REFERENCE_CORE6.items():
        got = by_id.get(sid)
        if got != expected:
            mismatches.append({"id": sid, "frozen_reference": expected, "corpus": got})
    return {
        "frozen_reference_ids": list(REFERENCE_CORE6),
        "all_match": not mismatches,
        "mismatches": mismatches,
    }


def parse_answer_rows(corpus_path: Path) -> list[dict[str, Any]]:
    """Parse docs/corpus.md §六句听辨答案 for the listening index draft."""
    raw = corpus_path.read_text(encoding="utf-8")
    section = section_text(raw, "六句听辨答案")
    rows: list[dict[str, Any]] = []
    for line in section.splitlines():
        m = ANSWER_ROW_RE.match(line.strip())
        if not m:
            continue
        ids = [
            x.strip()
            for x in re.split(r"[、,，/]", m.group(1))
            if re.fullmatch(r"[A-Z]\d+", x.strip())
        ]
        rows.append(
            {"ids": ids, "expected": m.group(2).strip(), "special_check": m.group(3).strip()}
        )
    if not rows:
        raise PrescreenError("could not parse answer rows from docs/corpus.md")
    return rows


def infer_language(text: str) -> str:
    """Per-sentence language for this corpus: CJK present -> Chinese, else English."""
    return "Chinese" if CJK_RE.search(text) else "English"


def canonical_language(name: str, allowed_langs: dict[str, Any]) -> str:
    key = name.strip().lower()
    if key == "auto":
        return "auto"
    if key not in allowed_langs:
        raise PrescreenError(
            f"language {name!r} is not supported by the model; "
            f"supported codec languages: {sorted(allowed_langs)}"
        )
    return key[:1].upper() + key[1:]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate the fixed-corpus prescreen WAVs with Qwen3-TTS CustomVoice "
            "through mlx-audio and record provenance. Python prescreen only; "
            "not the Swift formal benchmark."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model",
        required=True,
        help="Local path to the MLX snapshot directory (loaded offline; no download).",
    )
    p.add_argument("--model-repo", default=DEFAULT_MODEL_REPO, help="HF repo id for provenance.")
    p.add_argument(
        "--model-revision",
        default=None,
        help="Snapshot revision; auto-detected from the path or .mlx-audio-snapshot.json.",
    )
    p.add_argument(
        "--out-root",
        default=str(DEFAULT_OUT_ROOT),
        help="Root directory for per-run output (<out-root>/<run-id>/).",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Run directory name; default is UTC timestamp + voice, e.g. 20261225T003000Z-vivian.",
    )
    p.add_argument("--voice", default=DEFAULT_VOICE, help="CustomVoice preset speaker name.")
    p.add_argument(
        "--sentences",
        default="core6",
        help="'core6' or comma-separated ids from the docs/corpus.md fixed corpus (order preserved).",
    )
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="docs/corpus.md path.")
    p.add_argument(
        "--language",
        default="auto",
        help="'auto' picks Chinese/English per sentence from the text; or force one model language.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base seed; per-sentence seed = seed + zero-based row index in the fixed corpus table.",
    )
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Per-sentence generation cap (maps to the model's max_new_tokens).",
    )
    p.add_argument(
        "--sentence-timeout",
        type=float,
        default=180.0,
        help="Per-sentence (and per-warmup) wall-clock timeout in seconds; 0 disables.",
    )
    p.add_argument(
        "--warmup-ids",
        default="Z2,E2",
        help="Comma-separated fixed-corpus ids used for discarded warmup; empty string disables.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing run directory (only a direct child of --out-root).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments, write config.json, and print the plan without loading the model.",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Planning / provenance
# ---------------------------------------------------------------------------


def _resolve_ids(spec: str, corpus_by_id: dict[str, dict[str, Any]], *, what: str) -> list[str]:
    raw = (spec or "").strip()
    if what == "sentences" and raw.lower() in {"core6", "core-6", "six"}:
        ids = list(CORE6)
    elif raw.lower() in {"", "none", "-"}:
        ids = []
    else:
        ids = [s.strip() for s in raw.split(",") if s.strip()]
    if what == "sentences" and not ids:
        raise PrescreenError("no sentences selected")
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise PrescreenError(f"duplicate {what} ids: {duplicates}")
    missing = [i for i in ids if i not in corpus_by_id]
    if missing:
        raise PrescreenError(
            f"unknown {what} ids {missing}; valid ids: {sorted(corpus_by_id)}"
        )
    return ids


def detect_revision(model_dir: Path, arg: Optional[str]) -> tuple[str, str]:
    if arg:
        return arg, "argument"
    snap = model_dir / ".mlx-audio-snapshot.json"
    if snap.is_file():
        try:
            rev = json.loads(snap.read_text(encoding="utf-8")).get("revision")
            if rev:
                return str(rev), "mlx-audio-snapshot-json"
        except Exception:
            pass
    parts = model_dir.parts
    if "snapshots" in parts:
        idx = parts.index("snapshots")
        if idx + 1 < len(parts):
            return parts[idx + 1], "hf-snapshot-path"
    return "unknown", "not-found"


def model_file_records(model_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for rel in MODEL_HASH_FILES:
        path = model_dir / rel
        if not path.is_file():
            records.append({"path": rel, "present": False, "bytes": None, "sha256": None})
            continue
        records.append(
            {
                "path": rel,
                "present": True,
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    return records


def build_plan(
    args: argparse.Namespace,
    corpus_rows: list[dict[str, Any]],
    corpus_sha: str,
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    corpus_by_id = {r["id"]: r for r in corpus_rows}
    selected_ids = _resolve_ids(args.sentences, corpus_by_id, what="sentences")
    warmup_ids = _resolve_ids(args.warmup_ids, corpus_by_id, what="warmup")

    talker_cfg = model_cfg.get("talker_config") or {}
    if model_cfg.get("tts_model_type") != "custom_voice":
        raise PrescreenError(
            "model is not a CustomVoice checkpoint "
            f"(tts_model_type={model_cfg.get('tts_model_type')!r})"
        )
    spk_ids = {k.lower(): int(v) for k, v in (talker_cfg.get("spk_id") or {}).items()}
    lang_ids = {k.lower(): int(v) for k, v in (talker_cfg.get("codec_language_id") or {}).items()}
    dialect_map = talker_cfg.get("spk_is_dialect") or {}
    voice_key = args.voice.strip().lower()
    if voice_key not in spk_ids:
        raise PrescreenError(
            f"voice {args.voice!r} is not in the checkpoint's spk_id list: {sorted(spk_ids)}"
        )
    if not lang_ids:
        raise PrescreenError("checkpoint has no codec_language_id map; cannot set language")

    if args.language.strip().lower() == "auto":
        language_mode = "auto"
    else:
        language_mode = "forced"
        forced_language = canonical_language(args.language, lang_ids)

    def plan_item(row: dict[str, Any]) -> dict[str, Any]:
        lang = (
            infer_language(row["text"])
            if language_mode == "auto"
            else forced_language
        )
        lang_key = lang.lower()
        if lang_key not in lang_ids:
            raise PrescreenError(
                f"resolved language {lang!r} for {row['id']} is not supported "
                f"(codec_language_id keys: {sorted(lang_ids)})"
            )
        return {
            "id": row["id"],
            "text": row["text"],
            "text_sha256": row["text_sha256"],
            "row_index": row["row_index"],
            "language": lang,
            "language_id": int(lang_ids[lang_key]),
            "voice": args.voice,
            "speaker_id": int(spk_ids[voice_key]),
            "seed": int(args.seed) + int(row["row_index"]),
        }

    sentences = [plan_item(corpus_by_id[i]) for i in selected_ids]
    warmup = [plan_item(corpus_by_id[i]) for i in warmup_ids]

    # Guard against accidentally corrupting the frozen core-six text.
    reference = check_reference_core6(corpus_rows)

    return {
        "corpus": {
            "path": repo_relative(Path(args.corpus)),
            "sha256": corpus_sha,
            "section": "固定语料",
            "row_order": [r["id"] for r in corpus_rows],
            "reference_core6_check": reference,
        },
        "voice": args.voice,
        "voice_key": voice_key,
        "speaker_id": int(spk_ids[voice_key]),
        "speaker_is_dialect": bool(dialect_map.get(voice_key)) if dialect_map else False,
        "language_mode": language_mode,
        "language_rule": (
            "CJK character present -> Chinese; otherwise -> English"
            if language_mode == "auto"
            else f"forced to {forced_language}"
        ),
        "languages_by_sentence": {s["id"]: s["language"] for s in sentences},
        "seeds_by_sentence": {s["id"]: s["seed"] for s in sentences},
        "sentences": sentences,
        "warmup": warmup,
        "supported_languages_lower": sorted(lang_ids),
    }


def base_config(args: argparse.Namespace, plan: dict[str, Any], model_meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA + ".config",
        "kind": KIND,
        "formal_benchmark": False,
        "run_id": None,
        "created_at": utc_now_iso(),
        "finished_at": None,
        "status": "initialized",
        "command": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "repo_git": {
            "branch": run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "head": run_capture(["git", "rev-parse", "HEAD"]),
            "dirty_entries_note": "see repository state at run time; this prescreen writes ignored experiment outputs",
        },
        "model": model_meta,
        "corpus": plan["corpus"],
        "voice": plan["voice"],
        "voice_key": plan["voice_key"],
        "speaker_id": plan["speaker_id"],
        "speaker_is_dialect": plan["speaker_is_dialect"],
        "language_mode": plan["language_mode"],
        "language_rule": plan["language_rule"],
        "sentences_plan": plan["sentences"],
        "warmup_plan": plan["warmup"],
        "generation": {
            "method": "Model.generate_custom_voice (mlx-audio Qwen3-TTS CustomVoice path)",
            "requested": {
                "temperature": args.temperature,
                "top_k": args.top_k,
                "top_p": args.top_p,
                "repetition_penalty": args.repetition_penalty,
                "max_tokens": args.max_tokens,
            },
            "instruct": None,
            "stream": False,
            "speed": None,
            "seed_base": args.seed,
            "seed_rule": (
                "seed = --seed + zero-based row index in docs/corpus.md '固定语料' table; "
                "mlx.core.random.seed(seed) is called before each generation "
                "(mlx-audio 0.6.13 exposes no seed argument)"
            ),
            "seeds": {
                **{s["id"]: s["seed"] for s in plan["sentences"]},
                **{f"warmup:{s['id']}": s["seed"] for s in plan["warmup"]},
            },
        },
        "timeouts": {
            "sentence_timeout_seconds": args.sentence_timeout,
            "warmup_timeout_seconds": args.sentence_timeout,
            "timeout_mechanism": "signal.setitimer(ITIMER_REAL) around each generation call",
        },
        "warmup": {
            "ids": [s["id"] for s in plan["warmup"]],
            "discarded_from_prescreen": True,
            "note": "Warmup generations are not part of the six-sentence record and are discarded; their WAVs are kept under warmup/ only as diagnostics.",
        },
        "expected_native_sample_rate": EXPECTED_NATIVE_SAMPLE_RATE,
        "host": host_info(),
        "runtime": {
            "packages": package_versions(),
            "uv": run_capture(["uv", "--version"]),
            "mlx_audio_note": "installed with: uv pip install --python .local/mlx/venv/bin/python mlx-audio==0.6.13 (UV_CACHE_DIR=.local/mlx/uv)",
        },
        "environment_variables": environment_record(),
        "paths": {
            "model_dir": str(Path(args.model).expanduser().resolve()),
            "out_root": repo_relative(Path(args.out_root)),
            "run_dir": None,
            "wav_dir": None,
            "warmup_dir": None,
        },
        "notes": [
            "Python prescreen only; not the Swift formal timing path and not a benchmark score.",
            "Wall-clock time is informational prescreen evidence, measured from just before mx.random.seed() until all PCM samples are materialized in NumPy; WAV writing/hashing excluded.",
            "WAVs are native 24 kHz mono, signed 16-bit PCM; clipped to [-1,1], scaled by 32767 and truncated, mirroring mlx_audio.audio_io.write.",
            "No listening and no ASR were performed by this script; generated audio is not a pass until human listening is recorded.",
        ],
    }


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------


@contextmanager
def time_limit(seconds: float, what: str):
    if not seconds or seconds <= 0:
        yield
        return

    def _handler(signum, frame):  # noqa: ARG001
        raise SentenceTimeout(f"{what} exceeded {seconds:g} s timeout")

    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def safe_memory(mx) -> dict[str, Optional[int]]:
    out: dict[str, Optional[int]] = {
        "mlx_active_memory_bytes": None,
        "mlx_peak_memory_bytes_so_far": None,
        "process_max_rss_bytes": None,
    }
    try:
        out["mlx_active_memory_bytes"] = int(mx.get_active_memory())
    except Exception:
        pass
    try:
        out["mlx_peak_memory_bytes_so_far"] = int(mx.get_peak_memory())
    except Exception:
        pass
    try:
        # On macOS ru_maxrss is in bytes (Linux reports KiB); recorded host is macOS.
        out["process_max_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        pass
    return out


def attempt_generation(
    *,
    model,
    mx,
    np,
    item: dict[str, Any],
    gen: argparse.Namespace,
    timeout: float,
) -> dict[str, Any]:
    """Run one generation. Returns a plain dict; never raises for generation errors."""
    t0 = time.perf_counter()
    result: dict[str, Any] = {
        "status": "error",
        "error": None,
        "traceback": None,
        "wall_time_seconds": None,
        "audio": None,
        "sample_rate": None,
        "chunks_yielded": None,
        "mlx_audio_reported": None,
    }
    try:
        # mlx-audio 0.6.13 has no seed parameter; reset MLX's global RNG state
        # before each sentence (categorical_sampling consumes mx.random.state).
        mx.random.seed(int(item["seed"]))
        with time_limit(timeout, f"generation of {item['id']}"):
            chunks = list(
                model.generate_custom_voice(
                    text=item["text"],
                    speaker=item["voice"],
                    language=item["language"],
                    instruct=None,
                    temperature=float(gen.temperature),
                    max_tokens=int(gen.max_tokens),
                    top_k=int(gen.top_k),
                    top_p=float(gen.top_p),
                    repetition_penalty=float(gen.repetition_penalty),
                    verbose=False,
                    stream=False,
                )
            )
            if not chunks:
                raise RuntimeError("mlx-audio yielded no GenerationResult objects")
            parts = []
            sample_rates = set()
            for r in chunks:
                a = np.asarray(r.audio)
                if a.ndim == 2 and a.shape[1] == 1:
                    a = a.reshape(-1)
                if a.ndim != 1:
                    raise RuntimeError(f"unexpected audio shape {tuple(a.shape)} (expected mono 1-D)")
                sample_rates.add(int(r.sample_rate))
                parts.append(a.astype(np.float32, copy=False))
            if len(sample_rates) != 1:
                raise RuntimeError(f"inconsistent sample rates in yielded chunks: {sorted(sample_rates)}")
            sr = int(next(iter(sample_rates)))
            audio = parts[0] if len(parts) == 1 else np.concatenate(parts)
        elapsed = time.perf_counter() - t0
        reported = {
            "chunks_yielded": len(chunks),
            "reported_sample_rate": sr,
            "reported_samples": int(audio.shape[0]),
            "reported_audio_duration": str(chunks[0].audio_duration),
            "reported_processing_time_seconds": round(
                float(sum(float(r.processing_time_seconds) for r in chunks)), 6
            ),
            "reported_real_time_factor": (
                float(chunks[0].real_time_factor) if len(chunks) == 1 else None
            ),
            "reported_real_time_factor_note": (
                "mlx-audio 0.6.13 sets this field to audio_duration / processing_time "
                "(audio seconds per wall second), the inverse of the RTF definition in docs/benchmark.md; "
                "kept verbatim, not used as a formal metric"
            ),
            "reported_peak_memory_usage_gb": max(
                float(r.peak_memory_usage) for r in chunks
            ),
            "token_count": int(sum(int(r.token_count) for r in chunks)),
            "prompt": chunks[0].prompt if len(chunks) == 1 else None,
        }
        result.update(
            status="ok",
            wall_time_seconds=round(elapsed, 6),
            audio=audio,
            sample_rate=sr,
            chunks_yielded=len(chunks),
            mlx_audio_reported=reported,
        )
    except SentenceTimeout as exc:
        result.update(
            status="timeout",
            error=f"TimeoutError: {exc}",
            traceback=traceback.format_exc(),
            wall_time_seconds=round(time.perf_counter() - t0, 6),
        )
        try:
            mx.clear_cache()
        except Exception:
            pass
    except Exception as exc:
        result.update(
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            wall_time_seconds=round(time.perf_counter() - t0, 6),
        )
        try:
            mx.clear_cache()
        except Exception:
            pass
    return result


def write_pcm16_mono_wav(path: Path, audio, sample_rate: int, np) -> None:
    """Write native-rate mono PCM16 WAV; float clipped/scaled/truncated like mlx-audio."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    tmp = path.with_name(path.name + ".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def read_wav_header(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as w:
        return {
            "channels": int(w.getnchannels()),
            "sample_width_bytes": int(w.getsampwidth()),
            "sample_rate": int(w.getframerate()),
            "frames": int(w.getnframes()),
            "compression": w.getcomptype(),
        }


def process_item(
    *,
    model,
    mx,
    np,
    item: dict[str, Any],
    args: argparse.Namespace,
    role: str,
    wav_path: Path,
    run_dir: Path,
    expected_sr: int,
) -> dict[str, Any]:
    """Generate, validate and write one WAV; return the per-item record."""
    base: dict[str, Any] = {
        "role": role,
        "id": item["id"],
        "text": item["text"],
        "text_sha256": item["text_sha256"],
        "language": item["language"],
        "language_id": item["language_id"],
        "voice": item["voice"],
        "speaker_id": item["speaker_id"],
        "seed": item["seed"],
        "status": "error",
        "error": None,
        "traceback": None,
        "wall_time_seconds": None,
        "samples": None,
        "sample_rate": None,
        "channels": None,
        "duration_seconds": None,
        "wav_path": None,
        "wav_path_relative_to_run": None,
        "wav_sha256": None,
        "wav_bytes": None,
        "wav_format": "RIFF/WAVE PCM signed 16-bit little-endian, mono, native sample rate",
        "wav_header": None,
        "wav_header_verified": False,
        "peak_abs": None,
        "rms": None,
        "rms_dbfs": None,
        "clipped_samples": None,
        "all_finite": None,
        "hit_max_tokens": None,
        "prescreen_rtf_info": None,
        "mlx_audio_reported": None,
        "mlx_active_memory_bytes": None,
        "mlx_peak_memory_bytes_so_far": None,
        "process_max_rss_bytes": None,
    }
    if role == "warmup":
        base["discarded_from_prescreen"] = True

    att = attempt_generation(
        model=model,
        mx=mx,
        np=np,
        item=item,
        gen=args,
        timeout=float(args.sentence_timeout),
    )
    base["wall_time_seconds"] = att.get("wall_time_seconds")

    def _finish(status: str, error: Optional[str]) -> dict[str, Any]:
        base["status"] = status
        base["error"] = error
        base.update(safe_memory(mx))
        try:
            mx.clear_cache()
        except Exception:
            pass
        return base

    if att["status"] != "ok":
        base["traceback"] = att.get("traceback")
        return _finish(att["status"], att.get("error") or "generation failed")

    audio = att["audio"]
    sr = int(att["sample_rate"])
    samples = int(audio.shape[0])
    base["samples"] = samples
    base["sample_rate"] = sr
    base["channels"] = 1
    base["duration_seconds"] = round(samples / sr, 6) if sr > 0 else None
    base["mlx_audio_reported"] = att.get("mlx_audio_reported")

    token_count = None
    if att.get("mlx_audio_reported"):
        token_count = att["mlx_audio_reported"].get("token_count")
    hit_max = bool(token_count is not None and int(token_count) >= int(args.max_tokens))
    base["hit_max_tokens"] = hit_max

    errors: list[str] = []
    finite = bool(np.isfinite(audio).all())
    base["all_finite"] = finite
    if samples <= 0:
        errors.append("empty audio (0 samples)")
    if sr != expected_sr:
        errors.append(f"native sample rate {sr} != model sample rate {expected_sr}")
    if not finite:
        errors.append("audio contains non-finite samples")

    if not errors:
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        base["peak_abs"] = round(peak, 8)
        base["rms"] = round(rms, 8)
        base["rms_dbfs"] = round(20.0 * math.log10(rms), 4) if rms > 0 else None
        base["clipped_samples"] = int(np.sum(np.abs(audio) >= 1.0))

        try:
            write_pcm16_mono_wav(wav_path, audio, sr, np)
            header = read_wav_header(wav_path)
            base["wav_header"] = header
            base["wav_path"] = repo_relative(wav_path)
            base["wav_path_relative_to_run"] = str(wav_path.relative_to(run_dir))
            base["wav_bytes"] = int(wav_path.stat().st_size)
            base["wav_sha256"] = sha256_file(wav_path)
            if (
                header["channels"] == 1
                and header["sample_width_bytes"] == 2
                and header["sample_rate"] == sr
                and header["frames"] == samples
                and header["compression"] == "NONE"
            ):
                base["wav_header_verified"] = True
            else:
                errors.append(f"WAV header verification failed: {header}")
        except Exception as exc:
            errors.append(f"WAV write/verify failed: {type(exc).__name__}: {exc}")
            base["traceback"] = traceback.format_exc()
            base["wav_header_verified"] = False

        if base["wav_header_verified"] and base["duration_seconds"] and base["wall_time_seconds"] is not None:
            base["prescreen_rtf_info"] = round(
                float(base["wall_time_seconds"]) / float(base["duration_seconds"]), 6
            )

        if peak == 0.0:
            errors.append("silent audio (all samples are zero)")
        if hit_max:
            errors.append(
                f"generation hit max_tokens={args.max_tokens} (possible truncation; no EOS)"
            )

    if errors:
        if base["traceback"] is None:
            base["traceback"] = None
        return _finish("error", "; ".join(errors))
    return _finish("ok", None)


# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------


def _summary(results: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    sents = results.get("sentences", [])
    ok = [s for s in sents if s.get("status") == "ok"]
    walls = [float(s["wall_time_seconds"]) for s in ok if s.get("wall_time_seconds") is not None]
    durs = [float(s["duration_seconds"]) for s in ok if s.get("duration_seconds") is not None]
    rtfs = [float(s["prescreen_rtf_info"]) for s in ok if s.get("prescreen_rtf_info") is not None]

    def stats(values: list[float]) -> Optional[dict[str, float]]:
        if not values:
            return None
        return {
            "min": round(min(values), 6),
            "median": round(float(statistics.median(values)), 6),
            "mean": round(sum(values) / len(values), 6),
            "max": round(max(values), 6),
        }

    failed = [s for s in sents if s.get("status") != "ok"]
    return {
        "requested": len(plan["sentences"]),
        "attempted": len(sents),
        "generated_ok": len(ok),
        "failed": len(failed),
        "timeouts": sum(1 for s in failed if s.get("status") == "timeout"),
        "all_requested_generated": bool(
            len(sents) == len(plan["sentences"]) and len(ok) == len(plan["sentences"])
        ),
        "wall_time_seconds_total_ok": round(sum(walls), 6) if walls else 0.0,
        "audio_duration_seconds_total_ok": round(sum(durs), 6) if durs else 0.0,
        "wall_time_stats_seconds": stats(walls),
        "prescreen_rtf_info_stats": stats(rtfs),
        "timing_scope_note": (
            "Python prescreen wall clock only (seed reset -> PCM materialized, WAV write excluded). "
            "Not formal benchmark timing and not a pass/fail metric."
        ),
    }


def run(args: argparse.Namespace) -> int:
    t_run0 = time.perf_counter()
    corpus_path = Path(args.corpus).expanduser().resolve()
    model_dir = Path(args.model).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()

    if not corpus_path.is_file():
        raise PrescreenError(f"corpus file not found: {corpus_path}")
    if not model_dir.is_dir():
        raise PrescreenError(f"model directory not found: {model_dir}")
    if not (model_dir / "config.json").is_file():
        raise PrescreenError(f"model directory has no config.json: {model_dir}")
    if args.sentence_timeout < 0 or args.max_tokens <= 0:
        raise PrescreenError("--sentence-timeout must be >= 0 and --max-tokens must be > 0")

    corpus_rows, corpus_sha = parse_corpus(corpus_path)
    model_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    plan = build_plan(args, corpus_rows, corpus_sha, model_cfg)

    ref = plan["corpus"]["reference_core6_check"]
    if not ref["all_match"]:
        raise PrescreenError(
            "docs/corpus.md '固定语料' no longer matches the frozen six-sentence reference "
            f"for: {[m['id'] for m in ref['mismatches']]}. Refusing to synthesize; "
            "review the text change instead of silently altering the corpus."
        )

    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + args.voice.lower()
    )
    if not RUN_ID_RE.fullmatch(run_id):
        raise PrescreenError(f"invalid --run-id {run_id!r} (allowed: letters, digits, . _ -)")
    run_dir = (out_root / run_id).resolve()
    if run_dir.parent != out_root:
        raise PrescreenError(f"run dir {run_dir} is not a direct child of out-root {out_root}")
    if run_dir.exists():
        if not args.overwrite:
            raise PrescreenError(
                f"run directory already exists: {run_dir} (choose a new --run-id or pass --overwrite)"
            )
        if run_dir == out_root or run_dir.parent != out_root:
            raise PrescreenError(f"refusing to overwrite unsafe path: {run_dir}")
        shutil.rmtree(run_dir)

    wav_dir = run_dir / "wav"
    warmup_dir = run_dir / "warmup"
    wav_dir.mkdir(parents=True, exist_ok=False)
    warmup_dir.mkdir(parents=True, exist_ok=True)

    revision, revision_source = detect_revision(model_dir, args.model_revision)
    model_meta: dict[str, Any] = {
        "repo": args.model_repo,
        "revision": revision,
        "revision_source": revision_source,
        "path": str(model_dir),
        "path_real": os.path.realpath(model_dir),
        "checkpoint": {
            "model_type": model_cfg.get("model_type"),
            "tts_model_type": model_cfg.get("tts_model_type"),
            "tts_model_size": model_cfg.get("tts_model_size"),
            "tokenizer_type": model_cfg.get("tokenizer_type"),
            "quantization": model_cfg.get("quantization"),
            "quantization_config": model_cfg.get("quantization_config"),
            "architectures": model_cfg.get("architectures"),
        },
        "files": model_file_records(model_dir),
        "license_note": "apache-2.0 per model card README.md in the snapshot (not re-verified against upstream)",
        "notes": [
            "Loaded by absolute local snapshot path; no Hub download or online file fill was needed.",
            f"Detected revision {revision} (source={revision_source}); the HF snapshot and the "
            "mlx-audio cache mirror hold the same checkpoint, and the files listed here are the "
            "exact bytes loaded from --model.",
        ],
    }

    config = base_config(args, plan, model_meta)
    config["run_id"] = run_id
    config["model"] = model_meta
    config["paths"] = {
        "model_dir": str(model_dir),
        "out_root": repo_relative(out_root),
        "run_dir": repo_relative(run_dir),
        "wav_dir": repo_relative(wav_dir),
        "warmup_dir": repo_relative(warmup_dir),
    }
    config["plan"] = {
        "sentences": [
            {k: s[k] for k in ("id", "language", "language_id", "voice", "speaker_id", "seed", "row_index")}
            for s in plan["sentences"]
        ],
        "warmup": [
            {k: s[k] for k in ("id", "language", "language_id", "voice", "speaker_id", "seed", "row_index")}
            for s in plan["warmup"]
        ],
    }
    results: dict[str, Any] = {
        "schema": SCHEMA + ".results",
        "kind": KIND,
        "formal_benchmark": False,
        "run_id": run_id,
        "started_at": config["created_at"],
        "finished_at": None,
        "status": "initialized",
        "source_config": repo_relative(run_dir / "config.json"),
        "model": {
            "repo": model_meta["repo"],
            "revision": model_meta["revision"],
            "revision_source": model_meta["revision_source"],
            "path": model_meta["path"],
            "checkpoint": model_meta["checkpoint"],
            "files_sha256": {
                f["path"]: f["sha256"] for f in model_meta["files"] if f["present"]
            },
        },
        "runtime": {
            "packages": config["runtime"]["packages"],
            "uv": config["runtime"]["uv"],
            "host": config["host"],
            "environment_variables": config["environment_variables"],
        },
        "voice": plan["voice"],
        "speaker_id": plan["speaker_id"],
        "language_mode": plan["language_mode"],
        "language_rule": plan["language_rule"],
        "generation": config["generation"],
        "warmup": [],
        "sentences": [],
        "summary": None,
        "errors": [],
        "prescreen_review": {
            "human_listening": "not_performed",
            "status": "pending_human_review",
            "passed": False,
            "note": (
                "Generated WAVs are not a pass. docs/benchmark.md §模型与声线预筛 requires human "
                "listening/transcription of the six core samples before keep/drop; no listening "
                "conclusion and no ASR were produced by this script."
            ),
        },
    }

    config_path = run_dir / "config.json"
    results_path = run_dir / "results.json"
    write_json_atomic(config_path, config)
    write_json_atomic(results_path, results)

    print(f"run_dir: {run_dir}", flush=True)
    print(f"model: {model_dir} (revision={revision}, source={revision_source})", flush=True)
    print(f"plan: {[s['id'] for s in plan['sentences']]} warmup={[s['id'] for s in plan['warmup']]}", flush=True)
    print(f"voice: {plan['voice']} language_mode: {plan['language_mode']}", flush=True)

    if args.dry_run:
        config["status"] = "dry_run"
        config["finished_at"] = utc_now_iso()
        write_json_atomic(config_path, config)
        results["status"] = "dry_run"
        results["finished_at"] = utc_now_iso()
        write_json_atomic(results_path, results)
        print("dry run: config written; model not loaded, no audio generated", flush=True)
        return 0

    # Lazy imports so argument errors never require MLX and failures are recorded.
    try:
        import mlx.core as mx
        import numpy as np
        import mlx_audio
        from mlx_audio.tts.utils import load_model
    except Exception as exc:
        err = f"import failed: {type(exc).__name__}: {exc}"
        results.update(
            status="failed",
            finished_at=utc_now_iso(),
            errors=[{"stage": "import", "error": err, "traceback": traceback.format_exc()}],
        )
        results["summary"] = _summary(results, plan)
        config.update(status="failed", finished_at=utc_now_iso(), fatal_error=err)
        write_json_atomic(config_path, config)
        write_json_atomic(results_path, results)
        print(f"FATAL: {err}", file=sys.stderr, flush=True)
        return 1

    mlx_audio_version_module = None
    try:
        from mlx_audio.version import __version__ as _mlx_audio_module_version

        mlx_audio_version_module = _mlx_audio_module_version
    except Exception:
        pass
    config["runtime"]["packages"]["mlx-audio-module-version"] = mlx_audio_version_module
    config["runtime"]["mlx_audio_module_file"] = str(Path(mlx_audio.__file__).resolve())
    config["runtime"]["mlx_core_file"] = str(Path(mx.__file__).resolve())
    try:
        device_info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    except Exception as exc:
        device_info = {"error": f"{type(exc).__name__}: {exc}"}
    config["runtime"]["device_info"] = device_info
    results["runtime"]["packages"] = config["runtime"]["packages"]
    results["runtime"]["mlx_audio_module_file"] = config["runtime"]["mlx_audio_module_file"]
    results["runtime"]["mlx_core_file"] = config["runtime"]["mlx_core_file"]
    results["runtime"]["device_info"] = device_info

    # Model load (fatal if it fails).
    try:
        print("loading model ...", flush=True)
        t_load = time.perf_counter()
        model = load_model(model_dir)
        load_seconds = time.perf_counter() - t_load
        supported_speakers = [str(s) for s in model.get_supported_speakers()]
        supported_languages = [str(s) for s in model.get_supported_languages()]
        native_sr = int(model.sample_rate)
        expected_sr = native_sr
        loaded_info: dict[str, Any] = {
            "load_seconds": round(load_seconds, 6),
            "sample_rate": native_sr,
            "expected_sample_rate_24k": native_sr == EXPECTED_NATIVE_SAMPLE_RATE,
            "supported_speakers": supported_speakers,
            "supported_languages": supported_languages,
            "generation_config_from_checkpoint": getattr(model, "generate_config", None),
            "tokenizer_class": type(model.tokenizer).__name__ if getattr(model, "tokenizer", None) is not None else None,
            "speech_tokenizer_loaded": getattr(model, "speech_tokenizer", None) is not None,
            "model_class": f"{type(model).__module__}.{type(model).__name__}",
        }
        try:
            loaded_info["resolved_generation_options"] = model._resolve_generation_options(
                float(args.temperature),
                int(args.max_tokens),
                int(args.top_k),
                float(args.top_p),
                float(args.repetition_penalty),
            )
        except Exception as exc:
            loaded_info["resolved_generation_options"] = {"error": f"{type(exc).__name__}: {exc}"}
        if plan["voice"].lower() not in [s.lower() for s in supported_speakers]:
            raise RuntimeError(
                f"loaded model does not list voice {plan['voice']!r}: {supported_speakers}"
            )
        for lang in sorted({s["language"] for s in plan["sentences"] + plan["warmup"]}):
            if lang.lower() not in [x.lower() for x in supported_languages]:
                raise RuntimeError(
                    f"loaded model does not list language {lang!r}: {supported_languages}"
                )
        config["model"]["loaded"] = loaded_info
        results["model"]["loaded"] = loaded_info
        resolved = loaded_info.get("resolved_generation_options")
        if isinstance(resolved, dict) and "error" not in resolved:
            config["generation"]["resolved_by_mlx_audio"] = resolved
            results["generation"]["resolved_by_mlx_audio"] = resolved
        config["generation"]["seed_usage_note"] = (
            "mlx.core.random.seed(seed) is called immediately before each generate_custom_voice call; "
            "the per-sentence seed value is recorded in each sentence record."
        )
        print(
            f"model loaded in {load_seconds:.3f}s; native sample_rate={native_sr}; "
            f"speakers={supported_speakers}; languages={supported_languages}",
            flush=True,
        )
    except Exception as exc:
        err = f"model load failed: {type(exc).__name__}: {exc}"
        results.update(
            status="failed",
            finished_at=utc_now_iso(),
            errors=[{"stage": "model_load", "error": err, "traceback": traceback.format_exc()}],
        )
        results["summary"] = _summary(results, plan)
        config.update(
            status="failed",
            finished_at=utc_now_iso(),
            fatal_error=err,
            fatal_traceback=traceback.format_exc(),
        )
        write_json_atomic(config_path, config)
        write_json_atomic(results_path, results)
        print(f"FATAL: {err}", file=sys.stderr, flush=True)
        return 1

    # Warmup (discarded).
    for w in plan["warmup"]:
        print(f"[warmup] {w['id']} ({w['language']}, seed={w['seed']}) ...", flush=True)
        rec = process_item(
            model=model,
            mx=mx,
            np=np,
            item=w,
            args=args,
            role="warmup",
            wav_path=warmup_dir / f"{w['voice']}_{w['id']}.wav",
            run_dir=run_dir,
            expected_sr=expected_sr,
        )
        results["warmup"].append(rec)
        if rec["status"] == "ok":
            print(
                f"[warmup] {w['id']}: ok audio={rec['duration_seconds']}s wall={rec['wall_time_seconds']}s",
                flush=True,
            )
        else:
            print(
                f"[warmup] {w['id']}: {rec['status']} error={rec['error']}",
                file=sys.stderr,
                flush=True,
            )
        write_json_atomic(results_path, results)

    # Measured prescreen sentences.
    n = len(plan["sentences"])
    for idx, item in enumerate(plan["sentences"], 1):
        print(f"[{idx}/{n}] {item['id']} ({item['language']}, seed={item['seed']}) ...", flush=True)
        rec = process_item(
            model=model,
            mx=mx,
            np=np,
            item=item,
            args=args,
            role="sentence",
            wav_path=wav_dir / f"{item['voice']}_{item['id']}.wav",
            run_dir=run_dir,
            expected_sr=expected_sr,
        )
        results["sentences"].append(rec)
        if rec["status"] == "ok":
            print(
                f"[{idx}/{n}] {item['id']}: ok samples={rec['samples']} sr={rec['sample_rate']} "
                f"dur={rec['duration_seconds']}s wall={rec['wall_time_seconds']}s "
                f"tokens={rec['mlx_audio_reported']['token_count']} -> {rec['wav_path']}",
                flush=True,
            )
        else:
            results["errors"].append(
                {"sentence_id": item["id"], "status": rec["status"], "error": rec["error"]}
            )
            print(
                f"[{idx}/{n}] {item['id']}: {rec['status']} error={rec['error']}",
                file=sys.stderr,
                flush=True,
            )
        write_json_atomic(results_path, results)

    ok = sum(1 for s in results["sentences"] if s["status"] == "ok")
    all_ok = ok == n
    results["summary"] = _summary(results, plan)
    results["summary"]["total_run_wall_time_seconds_including_load_and_warmup"] = round(
        time.perf_counter() - t_run0, 6
    )
    results["status"] = "complete" if all_ok else "completed_with_errors"
    results["finished_at"] = utc_now_iso()
    config["status"] = results["status"]
    config["finished_at"] = results["finished_at"]
    config["summary"] = {
        "requested": n,
        "generated_ok": ok,
        "failed": n - ok,
        "wall_time_note": "see results.json; prescreen information only",
    }
    write_json_atomic(config_path, config)
    write_json_atomic(results_path, results)

    print(
        f"done: {ok}/{n} generated; status={results['status']}; "
        f"total run wall={results['summary']['total_run_wall_time_seconds_including_load_and_warmup']}s; "
        "human listening still pending (not a pass)",
        flush=True,
    )
    return 0 if all_ok else 3


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except PrescreenError as exc:
        print(f"prescreen input error: {exc}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())

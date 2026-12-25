#!/usr/bin/env python3
"""ATC Voice — sherpa-onnx / ONNX Runtime CPU prescreen for Kokoro multi-lang v1.0 int8.

This is a **Python/CPU prescreen**, NOT the Swift formal timing harness from
docs/benchmark.md.  It generates the six fixed prescreen sentences from
Resources/corpus.v1.json with one fixed speaker, writes native-rate mono WAVs
and records machine-readable provenance (model asset hashes, package versions,
speaker, lexicon mode, generation parameters, per-sentence wall time, audio
duration, samples, sample rate and RTF).

It performs no listening and no ASR.  A generated WAV is not a pass: per
docs/benchmark.md §模型与声线预筛, human listening/transcription is required
before any keep/drop decision.

The script intentionally keeps the CPU path small:
  * provider="cpu", ONNX Runtime CPUExecutionProvider (explicitly requested),
  * sherpa-onnx OfflineTts + OfflineTtsKokoroModelConfig, no GPU/Core ML,
  * lexicon-only G2P as required by sherpa-onnx >= 2.0.0 (espeak-ng fallback
    was removed; data_dir/lang/dict_dir are deprecated and ignored).

Typical use from the repository root (one run per thread count / lexicon mode):

    .local/cpu/.venv/bin/python tools/cpu/prescreen.py \
        --run-id 20261224T172500Z-kokoro-t1-stock \
        --num-threads 1

    .local/cpu/.venv/bin/python tools/cpu/prescreen.py \
        --run-id 20261224T172530Z-kokoro-t1-supp \
        --num-threads 1 \
        --extra-lexicon tools/cpu/lexicon-supplement.txt

Exit codes: 0 = all requested sentences generated and WAVs machine-verified
(OOV warnings may still make text_complete=false; see results.json);
3 = finished but at least one sentence failed; 2 = configuration/setup error.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_CONFIG = "atc-voice.cpu-prescreen.v1.config"
SCHEMA_RESULTS = "atc-voice.cpu-prescreen.v1.results"

DEFAULT_OUT_ROOT = REPO_ROOT / "results" / "screen" / "cpu"
DEFAULT_MODEL_DIR = REPO_ROOT / ".local" / "cpu" / "models" / "kokoro-int8-multi-lang-v1_0"
DEFAULT_ARCHIVE = REPO_ROOT / ".local" / "cpu" / "downloads" / "kokoro-int8-multi-lang-v1_0.tar.bz2"
DEFAULT_RELEASES = REPO_ROOT / ".local" / "cpu" / "releases.json"
DEFAULT_CORPUS = REPO_ROOT / "Resources" / "corpus.v1.json"
DEFAULT_WARMUP_TEXT = "塔台，你好。"
ASSET_NAME = "kokoro-int8-multi-lang-v1_0.tar.bz2"
ASSET_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "kokoro-int8-multi-lang-v1_0.tar.bz2"
)
RELEASE_PAGE = "https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models"
KOKORO_DOC_URL = "https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html"
MODEL_LICENSE = "Apache-2.0"
EXPECTED_SAMPLE_RATE = 24000
EXPECTED_NUM_SPEAKERS = 54

# Speaker table of kokoro-multi-lang-v1_0 (IDs 0-53), from the official
# sherpa-onnx Kokoro docs / PR #1795 and the model metadata
# (speaker_names / id2speaker printed with --debug=1).
SPEAKER_ID_TO_NAME: dict[int, str] = {
    0: "af_alloy",
    1: "af_aoede",
    2: "af_bella",
    3: "af_heart",
    4: "af_jessica",
    5: "af_kore",
    6: "af_nicole",
    7: "af_nova",
    8: "af_river",
    9: "af_sarah",
    10: "af_sky",
    11: "am_adam",
    12: "am_echo",
    13: "am_eric",
    14: "am_fenrir",
    15: "am_liam",
    16: "am_michael",
    17: "am_onyx",
    18: "am_puck",
    19: "am_santa",
    20: "bf_alice",
    21: "bf_emma",
    22: "bf_isabella",
    23: "bf_lily",
    24: "bm_daniel",
    25: "bm_fable",
    26: "bm_george",
    27: "bm_lewis",
    28: "ef_dora",
    29: "em_alex",
    30: "ff_siwis",
    31: "hf_alpha",
    32: "hf_beta",
    33: "hm_omega",
    34: "hm_psi",
    35: "if_sara",
    36: "im_nicola",
    37: "jf_alpha",
    38: "jf_gongitsune",
    39: "jf_nezumi",
    40: "jf_tebukuro",
    41: "jm_kumo",
    42: "pf_dora",
    43: "pm_alex",
    44: "pm_santa",
    45: "zf_xiaobei",
    46: "zf_xiaoni",
    47: "zf_xiaoxiao",
    48: "zf_xiaoyi",
    49: "zm_yunjian",
    50: "zm_yunxi",
    51: "zm_yunxia",
    52: "zm_yunyang",
    53: "em_santa",
}

OOV_RE = re.compile(r"OOV word skipped:\s*'([^']+)'")
UNKNOWN_TOKEN_RE = re.compile(r"Skip unknown token:\s*'([^']+)'")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rel_to_repo(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def resolve_cli_path(value: str | None) -> Path | None:
    if value is None:
        return None
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()


def file_record(path: Path) -> dict[str, Any]:
    p = path.resolve()
    rec: dict[str, Any] = {"path": rel_to_repo(p), "exists": p.is_file()}
    if p.is_file():
        rec["bytes"] = p.stat().st_size
        rec["sha256"] = sha256_file(p)
    return rec


def run_text(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            return None
        return proc.stdout.strip()
    except Exception:
        return None


def dist_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def host_info() -> dict[str, Any]:
    mem_raw = run_text(["sysctl", "-n", "hw.memsize"])
    mem_bytes = None
    try:
        mem_bytes = int(mem_raw) if mem_raw else None
    except ValueError:
        mem_bytes = None
    try:
        loadavg = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        loadavg = None
    return {
        "os": platform.platform(),
        "macos_version": run_text(["sw_vers", "-productVersion"]),
        "macos_build": run_text(["sw_vers", "-buildVersion"]),
        "arch": platform.machine(),
        "cpu_brand": run_text(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cpu_count": os.cpu_count(),
        "memory_bytes": mem_bytes,
        "loadavg_1_5_15_at_start": loadavg,
    }


def git_info() -> dict[str, Any]:
    status = run_text(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    return {
        "branch": run_text(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"]),
        "head": run_text(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
        "dirty_entries": len(status.splitlines()) if status else 0,
        "note": (
            "No commit/push. Other in-progress work may exist in the worktree; "
            "this tool only writes under tools/cpu, .local/cpu and results/screen/cpu."
        ),
    }


def runtime_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "sherpa_onnx": {
            "distribution_version": dist_version("sherpa-onnx"),
            "core_distribution_version": dist_version("sherpa-onnx-core"),
            "module_version": getattr(sherpa_onnx, "version", None),
            "git_sha1": getattr(sherpa_onnx, "git_sha1", None),
            "git_date": getattr(sherpa_onnx, "git_date", None),
            "onnxruntime_version": getattr(sherpa_onnx, "onnxruntime_version", None),
        },
        "numpy": dist_version("numpy"),
        "execution_provider_requested": "cpu",
        "execution_provider_evidence": (
            "OfflineTtsModelConfig(provider='cpu', num_threads=N). In sherpa-onnx "
            "v2.0.4 sherpa-onnx/csrc/session.cc GetSessionOptionsImpl(), the "
            "Provider::kCPU case appends no execution provider, so the ONNX Runtime "
            "default CPUExecutionProvider is used. No CoreML/CUDA provider was requested."
        ),
        "sherpa_onnx_source_refs": [
            "https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/sherpa-onnx/csrc/session.cc",
            "https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/sherpa-onnx/csrc/offline-tts-kokoro-model-config.cc",
            "https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/sherpa-onnx/csrc/offline-tts-kokoro-impl.h",
        ],
    }


def release_asset_record(releases_path: Path, asset_name: str) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "manifest_path": rel_to_repo(releases_path),
        "manifest_exists": releases_path.is_file(),
        "manifest_sha256": None,
        "asset": None,
    }
    if not releases_path.is_file():
        return rec
    rec["manifest_sha256"] = sha256_file(releases_path)
    try:
        data = json.loads(releases_path.read_text(encoding="utf-8"))
    except Exception:
        return rec
    rec["release_url"] = data.get("html_url")
    rec["tag_name"] = data.get("tag_name")
    rec["updated_at"] = data.get("updated_at")
    for a in data.get("assets", []):
        if a.get("name") == asset_name:
            rec["asset"] = {
                "name": a.get("name"),
                "size": a.get("size"),
                "digest": a.get("digest"),
                "browser_download_url": a.get("browser_download_url"),
                "api_url": a.get("url"),
                "updated_at": a.get("updated_at"),
            }
            break
    return rec


# --------------------------------------------------------------------------- #
# model / corpus loading
# --------------------------------------------------------------------------- #
def load_corpus(corpus_path: Path, sentence_ids_arg: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not corpus_path.is_file():
        raise SystemExit(f"corpus not found: {corpus_path}")
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in corpus.get("entries", [])}
    prescreen = list(corpus.get("prescreen", []))
    if sentence_ids_arg:
        ids = [s.strip() for s in sentence_ids_arg.split(",") if s.strip()]
    else:
        ids = prescreen
    if not ids:
        raise SystemExit("no sentence ids selected")
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"sentence ids not found in corpus: {missing}")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate sentence ids: {ids}")
    sentences: list[dict[str, Any]] = []
    for pos, sid_ in enumerate(ids):
        e = by_id[sid_]
        sentences.append(
            {
                "id": e["id"],
                "text": e["text"],
                "text_sha256": sha256_text(e["text"]),
                "lang": e.get("lang"),
                "group": e.get("group"),
                "corpus_order": e.get("order"),
                "run_order": pos,
            }
        )
    return corpus, sentences


def build_model_provenance(
    model_dir: Path,
    archive_path: Path,
    releases_path: Path,
    extra_lexicon_record: dict[str, Any] | None,
    lexicon_paths: list[Path],
    lexicon_mode: str,
) -> dict[str, Any]:
    release = release_asset_record(releases_path, ASSET_NAME)
    archive = file_record(archive_path)
    expected = release.get("asset") or {}
    expected_sha = expected.get("digest")
    if expected_sha and expected_sha.startswith("sha256:"):
        expected_sha = expected_sha.split(":", 1)[1]
    archive["expected_sha256_from_releases_manifest"] = expected_sha
    archive["expected_size_from_releases_manifest"] = expected.get("size")
    archive["sha256_matches_release_manifest"] = bool(
        archive.get("exists") and expected_sha and archive.get("sha256") == expected_sha
    )
    archive["size_matches_release_manifest"] = bool(
        archive.get("exists") and expected.get("size") and archive.get("bytes") == expected.get("size")
    )
    archive["asset_name"] = ASSET_NAME
    archive["source_url"] = ASSET_URL
    archive["release_page"] = RELEASE_PAGE

    model_files: dict[str, Any] = {}
    for fname in (
        "model.int8.onnx",
        "voices.bin",
        "tokens.txt",
        "lexicon-us-en.txt",
        "lexicon-zh.txt",
        "LICENSE",
        "README.md",
    ):
        p = model_dir / fname
        if p.exists():
            model_files[fname] = file_record(p)

    return {
        "name": "Kokoro-82M multi-lang v1.0 (sherpa-onnx int8 bundle)",
        "family": "Kokoro-82M",
        "license": MODEL_LICENSE,
        "license_evidence": (
            "model archive contains the Apache License 2.0 text in LICENSE; "
            "results/licensing.md §2.4 records Kokoro-82M weights/code as Apache-2.0"
        ),
        "asset": archive,
        "extracted_dir": rel_to_repo(model_dir),
        "extracted_dir_abs": str(model_dir),
        "files": model_files,
        "metadata_observed": {
            "n_speakers": EXPECTED_NUM_SPEAKERS,
            "sample_rate": EXPECTED_SAMPLE_RATE,
            "model_type": "kokoro",
            "model_version": "v1.0",
            "language": "multi-lang, e.g., English, Chinese",
            "note": "From tts.num_speakers/sample_rate and the model's ONNX metadata "
            "(see .local/cpu/logs/smoke-debug.log); re-checked at runtime below.",
        },
        "lexicon_mode": lexicon_mode,
        "lexicon_files": [file_record(p) for p in lexicon_paths],
        "extra_lexicon": extra_lexicon_record,
        "lexicon_notes": [
            "sherpa-onnx v2.0.4 uses lexicon-only G2P for Kokoro: data_dir, lang and dict_dir "
            "are deprecated and ignored (see offline-tts-kokoro-model-config.cc).",
            "Language routing is therefore determined by the supplied lexicon files "
            "(lexicon-us-en.txt + lexicon-zh.txt), not by a per-call language parameter.",
            "OOV words are skipped (warning 'OOV word skipped: ...'), not sent to espeak-ng.",
            "No tts-rule-fsts were used: the six texts contain Chinese numeral characters and "
            "spelled-out English numbers, no Arabic digits or dates.",
        ],
        "release_manifest": release,
        "download": {
            "url": ASSET_URL,
            "local_path": rel_to_repo(archive_path),
            "command": f"curl -L --fail --retry 3 -o {ASSET_NAME} '{ASSET_URL}'",
        },
    }


# --------------------------------------------------------------------------- #
# generation helpers
# --------------------------------------------------------------------------- #
def call_capturing_stderr(fn):
    """Run fn() while redirecting OS-level fd 2 to a temp file.

    Returns (result, stderr_text, exception).  The exception is returned rather
    than raised so callers can record per-sentence failures.  C/C++ warnings
    from sherpa-onnx (e.g. OOV word skipped) are written directly to fd 2.
    """
    try:
        sys.stderr.flush()
        sys.stdout.flush()
    except Exception:
        pass
    saved_fd = os.dup(2)
    tmp = tempfile.TemporaryFile()
    result = None
    error: BaseException | None = None
    try:
        os.dup2(tmp.fileno(), 2)
        try:
            result = fn()
        except BaseException as exc:  # noqa: BLE001 - recorded in results.json
            error = exc
        finally:
            try:
                ctypes.CDLL(None).fflush(None)
            except Exception:
                pass
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
    tmp.seek(0)
    raw = tmp.read()
    tmp.close()
    return result, raw.decode("utf-8", errors="replace"), error


def parse_stderr(stderr_text: str) -> dict[str, Any]:
    oov_words: list[str] = []
    for m in OOV_RE.finditer(stderr_text):
        w = m.group(1)
        if w not in oov_words:
            oov_words.append(w)
    unknown_tokens: list[str] = []
    for m in UNKNOWN_TOKEN_RE.finditer(stderr_text):
        t = m.group(1)
        if t not in unknown_tokens:
            unknown_tokens.append(t)
    warning_lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    return {
        "oov_words": oov_words,
        "unknown_tokens": unknown_tokens,
        "warning_lines": warning_lines,
        "text_complete": not oov_words and not unknown_tokens,
    }


def samples_stats(samples) -> tuple[np.ndarray, dict[str, Any]]:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1:
        x = x.reshape(-1)
    if x.size:
        all_finite = bool(np.isfinite(x).all())
        absx = np.abs(x)
        peak = float(absx.max())
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        clipped = int(np.count_nonzero(absx > 1.0))
    else:
        all_finite = False
        peak = 0.0
        rms = 0.0
        clipped = 0
    rms_dbfs = round(20.0 * math.log10(rms), 3) if rms > 0 else None
    return x, {
        "peak_abs": round(peak, 6),
        "rms": round(rms, 6),
        "rms_dbfs": rms_dbfs,
        "clipped_samples": clipped,
        "all_finite": all_finite,
    }


def write_wav_verified(x: np.ndarray, sample_rate: int, path: Path) -> dict[str, Any]:
    """Write mono 16-bit PCM WAV from float32 samples and verify the header."""
    pcm = np.rint(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    with wave.open(str(path), "rb") as w:
        header = {
            "channels": w.getnchannels(),
            "sample_width_bytes": w.getsampwidth(),
            "sample_rate": w.getframerate(),
            "frames": w.getnframes(),
            "compression": w.getcomptype(),
        }
        frames = w.readframes(header["frames"])
    verified = bool(
        header["channels"] == 1
        and header["sample_width_bytes"] == 2
        and header["sample_rate"] == int(sample_rate)
        and header["frames"] == int(x.size)
        and header["compression"] == "NONE"
        and frames == pcm.tobytes()
    )
    return {
        "header": header,
        "verified": verified,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "format": (
            f"RIFF/WAVE PCM signed 16-bit little-endian, mono, {int(sample_rate)} Hz "
            "(model native rate; float32 samples -> clip [-1,1] -> rint(x*32767) -> int16)"
        ),
    }


def make_generation_config(sherpa_onnx_mod, sid: int, speed: float, silence_scale: float):
    gc = sherpa_onnx_mod.GenerationConfig()
    gc.sid = int(sid)
    gc.speed = float(speed)
    gc.silence_scale = float(silence_scale)
    return gc


# --------------------------------------------------------------------------- #
# README rendering
# --------------------------------------------------------------------------- #
def legend_label(lexicon_mode: str) -> str:
    if lexicon_mode == "supplemented":
        return "随包 lexicon + 补充 niner 词条（supplemented）"
    return "仅随包 lexicon（stock）"


def render_run_readme(
    run_id: str,
    provenance_doc: dict[str, Any],
    measurement_doc: dict[str, Any],
    entries: list[dict[str, Any]],
    summary: dict[str, Any],
    command_shell: str,
) -> str:
    model = provenance_doc["model"]
    asset = model["asset"]
    rt = provenance_doc["runtime"]
    speaker = provenance_doc["speaker"]
    gen = provenance_doc["generation"]
    corpus = provenance_doc["corpus"]
    lex = provenance_doc["lexicon"]
    warmup = measurement_doc.get("warmup") or {}
    host = provenance_doc["host"]

    ok = summary["generated_ok"]
    n = summary["requested"]
    complete = summary["text_complete_count"]
    oov_sentences = summary.get("oov_skipped_sentences", [])
    oov_words = summary.get("oov_words", [])

    text_note = ""
    if oov_sentences:
        text_note = f"；**OOV 跳过：{', '.join(oov_sentences)}（{', '.join(oov_words)}）**"
    elif lex["mode"] == "supplemented":
        text_note = "（已附加补充 lexicon；听辨仍未做）"

    lines: list[str] = []
    lines.append(f"# CPU 预筛（Python，非正式计时）：Kokoro-82M 多语言 v1.0 int8 / {gen['num_threads']} 线程 / {legend_label(lex['mode'])}")
    lines.append("")
    lines.append(
        "> **状态：这是 Python/sherpa-onnx 的 CPU 预筛，不是 Swift 正式计时，也不是正式成绩。**"
    )
    lines.append(
        "> **人工听辨未做、ASR 未做（未通过、未淘汰）；不得把本 run 记为“通过”。** "
        "WAV 仅通过格式/样本数/SHA-256 机器校验，不能证明可懂度、读法、数字读法或同声线听感。"
    )
    lines.append(
        f"> 本 run 生成 {ok}/{n} 句，文本完整 {complete}/{n} 句{text_note}。"
    )
    lines.append("")
    lines.append(f"- run-id：`{run_id}`")
    lines.append(
        f"- 时间（UTC）：`{provenance_doc['started_at']}` → `{provenance_doc['finished_at']}`"
    )
    lines.append(f"- 运行状态：`{provenance_doc['status']}`；文本完整性：`{summary.get('text_integrity')}`")
    lines.append(
        f"- 语料：`{corpus['path']}`（`{corpus['version']}`，sha256 `{corpus['sha256']}`），"
        f"顺序：{', '.join(e['id'] for e in entries)}"
    )
    lines.append("")

    lines.append("## 1. 配置摘要")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 模型 | {model['name']} |")
    lines.append(
        f"| 模型资产 | `{asset['asset_name']}`，{asset.get('bytes', 'missing')} bytes，SHA256 `{asset.get('sha256', 'missing')}` |"
    )
    lines.append(f"| 资产来源 | <{asset['source_url']}>（release <{asset['release_page']}>） |")
    lines.append(
        f"| 资产校验 | 与 `.local/cpu/releases.json` 清单一致："
        f"`sha256_matches_release_manifest={str(asset['sha256_matches_release_manifest']).lower()}`，"
        f"`size_matches_release_manifest={str(asset['size_matches_release_manifest']).lower()}` |"
    )
    lines.append(f"| 解压目录 | `{model['extracted_dir']}` |")
    lines.append(f"| 模型主文件 | `model.int8.onnx`，{model['files']['model.int8.onnx']['bytes']} bytes，SHA256 `{model['files']['model.int8.onnx']['sha256']}` |")
    lines.append(f"| 声线 | speaker_id **{speaker['id']}** / `{speaker['name']}`（{n} 句同一 sid，不按语种切换） |")
    lines.append(
        f"| 线程 / provider | `num_threads={gen['num_threads']}`，`provider='cpu'`（ONNX Runtime CPUExecutionProvider） |"
    )
    lines.append(
        f"| 生成参数 | `speed={gen['speed']}`，`length_scale={gen['length_scale']}`，"
        f"`silence_scale={gen['silence_scale']}`，`max_num_sentences={gen['max_num_sentences']}` |"
    )
    lines.append(f"| lexicon 模式 | `{lex['mode']}`：{', '.join('`' + Path(f['path']).name + '`' for f in lex['files'])} |")
    lines.append(f"| 许可证 | {model['license']}（模型包内 `LICENSE`；见 `results/licensing.md` §2.4） |")
    lines.append("")
    if lex["mode"] == "supplemented" and lex.get("extra_lexicon"):
        extra = lex["extra_lexicon"]
        lines.append(
            f"> 补充 lexicon：`{extra['input_path']}` → 复制为 `{extra['run_copy_path']}`"
            f"（sha256 `{extra['sha256']}`）。它只含一个手工词条 `niner n ˈ I n ə ɹ`，"
            "按随包 lexicon 中 `diner/liner/finer` 的规则类推得到，**并非模型资产自带**；"
            "该词条让 E1/E4 不再出现 OOV 跳过，但发音是否正确必须由人工听辨确认。"
        )
        lines.append("")

    lines.append("## 2. 逐句结果（预筛信息，非正式计时）")
    lines.append("")
    lines.append(
        "| 样句 | 语种 | status | wall_ms | audio_s | RTF | samples | 文本完整 | OOV | WAV |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |")
    for e in entries:
        wav_cell = f"[wav]({e['wav_path_relative_to_run']})" if e.get("wav_path_relative_to_run") else "—"
        oov_cell = ", ".join(e.get("oov_words") or []) or "—"
        complete_cell = "是" if e.get("text_complete") else "**否**"
        lines.append(
            f"| {e['id']} | {e.get('lang') or '—'} | {e['status']} | "
            f"{e.get('wall_ms') if e.get('wall_ms') is not None else '—'} | "
            f"{e.get('audio_s') if e.get('audio_s') is not None else '—'} | "
            f"{e.get('rtf') if e.get('rtf') is not None else '—'} | "
            f"{e.get('samples') if e.get('samples') is not None else '—'} | "
            f"{complete_cell} | {oov_cell} | {wav_cell} |"
        )
    lines.append("")
    lines.append(
        f"- {n} 句 `wall_ms` 合计 **{summary['wall_ms_total']} ms**；音频合计 **{summary['audio_s_total']} s**；"
        f"合计口径 RTF（总耗时/总音频）**{summary['rtf_aggregate']}**。"
    )
    lines.append(
        f"- 逐句 wall_ms 最小/最大：{summary['wall_ms_min']} / {summary['wall_ms_max']} ms；"
        f"RTF 最小/最大：{summary['rtf_min']} / {summary['rtf_max']}。单次运行、每句 1 次，未重复。"
    )
    lines.append(
        f"- 模型加载 `load_ms` = {measurement_doc['load_ms']} ms（config.validate + OfflineTts 构造，"
        "含读取 114 MB int8 ONNX 和 voices.bin）；不计入逐句 wall。"
    )
    if warmup.get("performed"):
        lines.append(
            f"- 预热：1 次于 {n} 句之前生成 `{warmup['text']}`（{warmup['status']}，"
            f"{warmup.get('wall_ms')} ms，{warmup.get('audio_s')} s 音频），不计入 {n} 句与上表；"
            "因此上表是**暖态**预筛耗时，不是冷启动成绩。"
        )
    lines.append("")

    lines.append("## 3. 文本完整性 / OOV")
    lines.append("")
    if oov_sentences:
        sent_list = "、".join(oov_sentences)
        word_list = "、".join(oov_words) if oov_words else "（没有解析到 OOV 词）"
        lines.append(
            f"- **OOV 跳过：{sent_list} 中的 `{word_list}` 被 sherpa-onnx 跳过**，stderr 出现 "
            "`OOV word skipped: ...`；生成音频里缺少该词，`text_complete=false`。"
            "机器校验仍会看到 status=ok、WAV 有效，但这代表**文本不完整**，"
            "不能据此认为这些句子的内容正确。"
        )
        if lex["mode"] == "stock":
            lines.append(
                "- 原因：随包 `lexicon-us-en.txt` / `lexicon-gb-en.txt` 均无 `niner` 词条"
                "（`grep -i '^niner '` 为 0 条）；sherpa-onnx v2.0.4 已移除 espeak-ng 回退，"
                "`data_dir` / `lang` / `dict_dir` 被弃用忽略，OOV 直接跳过。"
            )
            lines.append(
                "- 官方提示的补救方式是提供 lexicon 或 `GenerationConfig.phoneme_codepoints`"
                "（配外部 phonemizer）；本目录另有同一模型的 supplemented run 作对照。"
            )
        else:
            lines.append(
                "- 本 run 已附加补充 lexicon 仍有 OOV；需要检查补充词条覆盖。"
            )
    elif lex["mode"] == "supplemented":
        lines.append(
            "- 本 run 在随包 lexicon 之后附加了一个单行补充 lexicon：`niner n ˈ I n ə ɹ`。"
            f"{n} 句的 stderr 无 OOV / unknown-token 警告，{n} 句 `text_complete=true`。"
        )
        lines.append(
            "- **限制**：该词条不在模型资产中，是根据同 lexicon 的 `diner/liner/finer` 规则手写的；"
            "它只是消除了 OOV 跳过，并不能证明实际发音/重音/听感正确。未听辨、未 ASR，"
            "`text_complete` 仅表示 tokenization 没报 OOV。"
        )
    else:
        lines.append(f"- {n} 句 stderr 无 OOV / unknown-token 警告，`text_complete=true`（仅 tokenization 层面）。")
    lines.append(
        "- 机器校验：每句 WAV 回读 header 为 1 ch / 24000 Hz / 16-bit PCM，帧数等于样本数且 PCM 字节一致；"
        "全部样本有限、非全零；`clipped_samples` 见 results.csv。"
    )
    if any(e.get("stderr_log_path") for e in entries):
        lines.append(
            "- 逐句 stderr 原文保存在 `logs/<id>.stderr.log`；完整 warning 行也在 results.json 的 "
            "`stderr_warning_lines` 字段。"
        )
    lines.append("")

    lines.append("## 4. 同声线（中英）")
    lines.append("")
    lines.append(
        f"- {n} 句全部使用同一个 `sid={speaker['id']}`（`{speaker['name']}`），没有按语种切换声线，"
        "也没有改变 speed/seed（Kokoro 该路径无 seed）。"
    )
    lines.append(
        "- v1.0 的声线表中 45–48 为 `zf_*` 中文女声、49–52 为 `zm_*` 中文男声（0–44 为英/西/法/日/葡等）。"
        "官方 sherpa-onnx Kokoro 文档列出了 sid=52 的混读样例 `kokoro-1.0-sid-52-zh-en.wav`"
        "（中英混合文本），因此选中的 52 号中文男声有官方中英混读示例；"
        "sid=18（`am_puck`）也被官方用作 zh-en 示例。"
        if speaker["id"] == 52
        else f"- 本 run 固定的 `{speaker['name']}`（sid={speaker['id']}）也用于中英两种句子；"
        "请对照官方声线表确认其语言背景。"
    )
    lines.append(
        "- **限制与未证实项**：同一 speaker id 只保证使用同一组 voice style embedding；"
        "“中英切换听起来像同一位管制员/音色是否一致”**没有听辨证据**，"
        "本次不能声称同声线听感满足。中文声线读英文的口音、中文数字（幺/洞/拐/两）、"
        "`Niner` 读法也都需要人工听辨。"
    )
    lines.append(
        "- sherpa-onnx v2.0.4 的 Kokoro 配置没有 per-call language 参数；"
        "语种由所给 lexicon（us-en + zh）按文本匹配决定。`kokoro-lang` 已被弃用并忽略，"
        "所以本 run 未设置 lang（不是按语种分别设参数）。"
    )
    lines.append("")

    lines.append("## 5. 计时口径与限制")
    lines.append("")
    lines.append(
        "- **这是 Python/CPU 预筛，不是 Swift 正式计时。** 墙钟只用于判断轻量 CPU 路线是否值得继续；"
        "不能当作正式成绩，也不能与其他实现直接比较。"
    )
    lines.append(
        "- 逐句 `wall_ms`：`time.perf_counter()` 只包住一次 `tts.generate(text, gen_config)` 调用；"
        "不含模型加载/预热/写 WAV/哈希/校验/OOV 捕获设置。"
    )
    lines.append(
        "- `audio_s = samples / sample_rate`；`rtf = wall_s / audio_s`（耗时/音频时长，越低越快）。"
        "RTF 同样是预筛信息，不是正式 RTF。"
    )
    lines.append(
        "- WAV：原生 24 kHz、单声道、16-bit PCM（RIFF/WAVE），由模型返回的 float32 样本经 "
        "`clip([-1,1]) → rint(x*32767) → int16` 转换；无响度归一化、无裁切、无降噪、无电台效果。"
    )
    lines.append(
        "- **输出非确定性**：Kokoro ONNX 图内包含 `RandomNormalLike` / `RandomUniformLike` 源噪声算子，"
        "sherpa-onnx 的 Kokoro Python API 没有 seed 参数；同一文本/sid/speed 在独立进程中重复生成，"
        "样本数与哈希都不同（见 `results/screen/cpu/repeatability-probe.md`）。"
        "因此 WAV 不是逐位可复现的；1 线程与 4 线程的音频时长也略有差异，"
        "逐句耗时只代表这一次采样，线程对照只能看量级。"
    )
    lines.append(
        "- 单机单次、每配置只跑 1 轮，未做重复测量/ABBA 对照；运行时机器上可能仍有其他进程。"
        f"启动时 loadavg={host.get('loadavg_1_5_15_at_start')}。"
        "4 线程对照只用于粗略观察线程收益，不是正式扩展性结论。"
    )
    lines.append(
        "- 未做：人工听辨、ASR、20 句全表、长跑、声纹相似度、内存/包体正式测量、游戏端接入。"
        f"未启用 `tts-rule-fsts`（{n} 句无阿拉伯数字/日期，只有中文数字汉字与英文拼写数字）。"
    )
    lines.append("")

    lines.append("## 6. 复跑命令")
    lines.append("")
    lines.append("```sh")
    lines.append("cd " + shlex.quote(str(REPO_ROOT)))
    lines.append(command_shell)
    lines.append("```")
    lines.append("")
    lines.append("（已存在同名 run 目录时加 `--force` 覆盖；正常复跑请换 `--run-id`。）")
    lines.append("")

    lines.append("## 7. 环境与版本")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 主机 | {host.get('cpu_brand')}；{host.get('arch')}；{host.get('cpu_count')} 逻辑核；"
                 f"memory {host.get('memory_bytes')} bytes |")
    lines.append(
        f"| 系统 | {host.get('os')}；macOS {host.get('macos_version')} (build {host.get('macos_build')}) |"
    )
    lines.append(f"| Python | {rt['python']}（`{rt['python_executable']}`） |")
    lines.append(
        f"| sherpa-onnx / core | {rt['sherpa_onnx']['distribution_version']} / "
        f"{rt['sherpa_onnx']['core_distribution_version']}（git {rt['sherpa_onnx']['git_sha1']}，"
        f"{rt['sherpa_onnx']['git_date']}） |"
    )
    lines.append(
        f"| ONNX Runtime | {rt['sherpa_onnx']['onnxruntime_version']}（随 sherpa-onnx-core wheel 捆绑） |"
    )
    lines.append(f"| numpy | {rt['numpy']} |")
    lines.append(f"| 执行 provider | cpu（显式 `provider='cpu'`；见 `config.json` 的 execution_provider_evidence） |")
    lines.append("")

    lines.append("## 8. 文件与证据")
    lines.append("")
    lines.append("| 文件 | 内容 |")
    lines.append("| --- | --- |")
    lines.append("| [`config.json`](config.json) | 模型资产 SHA256/来源、版本、声线、lexicon、线程、生成参数、命令、计时口径 |")
    lines.append("| [`results.json`](results.json) | 逐句完整字段（wall_ms/audio_s/rtf/samples/sample_rate/wav_path/error、OOV、WAV SHA256、header 校验） |")
    lines.append("| [`results.csv`](results.csv) | 逐句表格（同一批字段的扁平导出） |")
    lines.append(f"| `wav/` | {n} 句原生 24 kHz mono PCM16 WAV（`{speaker['name']}_<id>.wav`） |")
    if warmup.get("performed"):
        lines.append(f"| `warmup/` | 预热 WAV（`{Path(warmup['wav_path']).name}`，不计入 {n} 句，不用于听辨） |")
    lines.append("| `logs/` | 逐句 stderr（OOV 等）与加载 stderr 原文；无警告时为空/仅记录路径 |")
    lines.append("| `lexicon-supplement.txt` | 仅 supplemented run：附加的补充 lexicon 副本 |" if lex["mode"] == "supplemented" else "| — | 本 run 为 stock，无补充 lexicon |")
    lines.append("")
    lines.append(
        "对本预筛的进一步说明、四个 run 的对照与结论见父目录 [`../README.md`](../README.md)；"
        "脚本与补充 lexicon 见仓库 `tools/cpu/`。"
    )
    lines.append("")
    lines.append(
        "**再次声明：本页是 Python/CPU 预筛记录；人工听辨未做，不得写“通过”。**"
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "ATC Voice CPU prescreen: sherpa-onnx Kokoro multi-lang int8, six fixed "
            "sentences, native 24 kHz PCM16 WAV. Python prescreen only, NOT Swift formal timing."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-id", default=None, help="Run directory name under --out-root (default: UTC timestamp + config suffix)")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Output root directory")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Extracted Kokoro model directory")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE), help="Downloaded model archive (.tar.bz2) for SHA256 provenance")
    parser.add_argument("--releases-json", default=str(DEFAULT_RELEASES), help="GitHub release asset manifest JSON")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="Corpus JSON (Resources/corpus.v1.json)")
    parser.add_argument("--sentence-ids", default=None, help="Comma-separated corpus ids (default: corpus prescreen list)")
    parser.add_argument("--num-threads", type=int, default=1, help="ONNX Runtime intra/inter-op threads")
    parser.add_argument("--speaker-id", type=int, default=52, help="Kokoro speaker id (same for all sentences)")
    parser.add_argument("--speed", type=float, default=1.0, help="GenerationConfig.speed")
    parser.add_argument("--length-scale", type=float, default=1.0, help="Kokoro model length_scale")
    parser.add_argument("--silence-scale", type=float, default=0.2, help="GenerationConfig.silence_scale")
    parser.add_argument("--max-num-sentences", type=int, default=1, help="OfflineTtsConfig.max_num_sentences")
    parser.add_argument("--extra-lexicon", default=None, help="Optional supplemental lexicon appended after shipped lexicons")
    parser.add_argument("--warmup-text", default=DEFAULT_WARMUP_TEXT, help="Non-corpus warmup text before the six measured sentences")
    parser.add_argument("--no-warmup", action="store_true", help="Disable the warmup generation")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing run directory")
    args = parser.parse_args()

    run_start_perf = time.perf_counter()
    started_at = utc_now_iso()

    model_dir = resolve_cli_path(args.model_dir)
    archive_path = resolve_cli_path(args.archive)
    releases_path = resolve_cli_path(args.releases_json)
    corpus_path = resolve_cli_path(args.corpus)
    out_root = resolve_cli_path(args.out_root)
    extra_lexicon_input = resolve_cli_path(args.extra_lexicon)

    assert model_dir is not None and archive_path is not None and releases_path is not None
    assert corpus_path is not None and out_root is not None

    if args.num_threads < 1:
        raise SystemExit("--num-threads must be >= 1")
    if args.speed <= 0:
        raise SystemExit("--speed must be > 0")
    if args.length_scale <= 0:
        raise SystemExit("--length-scale must be > 0")

    lexicon_mode = "supplemented" if extra_lexicon_input else "stock"
    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"-kokoro-t{args.num_threads}-{'supp' if extra_lexicon_input else 'stock'}"
    )
    if not RUN_ID_RE.match(run_id):
        raise SystemExit(f"invalid --run-id (allowed: letters, digits, . _ -): {run_id!r}")

    out_root.mkdir(parents=True, exist_ok=True)
    out_root = out_root.resolve()
    run_dir = (out_root / run_id).resolve()
    if run_dir.parent != out_root:
        raise SystemExit(f"run dir escapes out root: {run_dir}")
    if run_dir.exists():
        if not args.force:
            raise SystemExit(f"run dir already exists (use --force to overwrite): {run_dir}")
        shutil.rmtree(run_dir)
    wav_dir = run_dir / "wav"
    logs_dir = run_dir / "logs"
    warmup_dir = run_dir / "warmup"
    wav_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    if not args.no_warmup and args.warmup_text:
        warmup_dir.mkdir(parents=True)

    warnings: list[str] = []

    # --- validate model files -------------------------------------------------
    required = ["model.int8.onnx", "voices.bin", "tokens.txt", "lexicon-us-en.txt", "lexicon-zh.txt"]
    missing_files = [f for f in required if not (model_dir / f).is_file()]
    if missing_files:
        raise SystemExit(f"model dir missing files: {missing_files} (model_dir={model_dir})")

    corpus, sentences = load_corpus(corpus_path, args.sentence_ids)

    # --- prepare extra lexicon (copy into run dir for self-containedness) -----
    extra_lexicon_record: dict[str, Any] | None = None
    extra_lexicon_run_path: Path | None = None
    if extra_lexicon_input is not None:
        if not extra_lexicon_input.is_file():
            raise SystemExit(f"--extra-lexicon not found: {extra_lexicon_input}")
        extra_lexicon_run_path = run_dir / "lexicon-supplement.txt"
        shutil.copyfile(extra_lexicon_input, extra_lexicon_run_path)
        extra_lexicon_record = {
            **file_record(extra_lexicon_input),
            "role": "supplemental_lexicon",
            "input_path": rel_to_repo(extra_lexicon_input),
            "run_copy_path": rel_to_repo(extra_lexicon_run_path),
            "provenance": (
                "Hand-authored, NOT from the shipped model archive. Adds one entry "
                "'niner n ˈ I n ə ɹ' by analogy with shipped diner/liner/finer entries."
            ),
        }

    lexicon_paths = [model_dir / "lexicon-us-en.txt", model_dir / "lexicon-zh.txt"]
    if extra_lexicon_run_path is not None:
        lexicon_paths.append(extra_lexicon_run_path)

    # --- static provenance -----------------------------------------------------
    command = [sys.executable, rel_to_repo(Path(__file__)), *sys.argv[1:]]
    command_shell = shlex.join(command)
    speaker_name = SPEAKER_ID_TO_NAME.get(args.speaker_id, f"sid_{args.speaker_id}")
    speaker_slug = speaker_name

    generation_doc = {
        "api": "sherpa_onnx.OfflineTts.generate(text, GenerationConfig)",
        "sid": args.speaker_id,
        "speed": args.speed,
        "silence_scale": args.silence_scale,
        "length_scale": args.length_scale,
        "max_num_sentences": args.max_num_sentences,
        "num_threads": args.num_threads,
        "provider": "cpu",
        "rule_fsts": "",
        "data_dir_param": None,
        "lang_param": None,
        "dict_dir_param": None,
        "language_param": None,
        "language_routing": (
            "No per-call language parameter. sherpa-onnx v2.0.4 Kokoro selects pronunciations "
            "from the supplied lexicon list (lexicon-us-en.txt + lexicon-zh.txt; optional "
            "supplement appended). kokoro-lang is deprecated and ignored; language is determined "
            "by the lexicon files."
        ),
        "generation_config_note": (
            "A fresh GenerationConfig is created per sentence and assigned sid/speed/silence_scale. "
            "num_steps remains at its default 5 (Kokoro path does not use it)."
        ),
        "reproducibility": (
            "Not bit-reproducible: the Kokoro ONNX graph contains RandomNormalLike / "
            "RandomUniformLike source-noise ops and the sherpa-onnx Kokoro Python API exposes "
            "no seed parameter. An ad-hoc probe (results/screen/cpu/repeatability-probe.md) "
            "showed the same Z1 text/sid/speed giving 86599-86747 samples and different hashes "
            "across fresh processes; consecutive calls in one process also differ. WAV hashes "
            "and wall timings are one sampled run, not deterministic measurements."
        ),
        "output_nondeterminism_observed": True,
    }

    provenance: dict[str, Any] = {
        "kind": "python_prescreen",
        "formal_benchmark": False,
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": None,
        "status": "running",
        "command": command,
        "command_shell": command_shell,
        "cwd": str(Path.cwd()),
        "repo_git": git_info(),
        "host": host_info(),
        "runtime": runtime_info(),
        "corpus": {
            "path": rel_to_repo(corpus_path),
            "sha256": sha256_file(corpus_path),
            "version": corpus.get("version"),
            "source": corpus.get("source"),
            "source_sha256": corpus.get("source_sha256"),
            "prescreen": corpus.get("prescreen", []),
            "selected_ids": [s["id"] for s in sentences],
        },
        "model": build_model_provenance(
            model_dir=model_dir,
            archive_path=archive_path,
            releases_path=releases_path,
            extra_lexicon_record=extra_lexicon_record,
            lexicon_paths=lexicon_paths,
            lexicon_mode=lexicon_mode,
        ),
        "lexicon": {
            "mode": lexicon_mode,
            "files": [
                {
                    "path": rel_to_repo(p),
                    "role": ("us-en" if p.name == "lexicon-us-en.txt" else "zh" if p.name == "lexicon-zh.txt" else "supplement"),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
                for p in lexicon_paths
            ],
            "extra_lexicon": extra_lexicon_record,
            "comma_separated": ",".join(str(p) for p in lexicon_paths),
        },
        "speaker": {
            "id": args.speaker_id,
            "name": speaker_name,
            "same_sid_for_all_sentences": True,
            "language_switching": "none; one sid for Chinese and English sentences",
            "selection_reason": (
                "Chinese male voice from Kokoro multi-lang v1.0 (45-48 zf_*, 49-52 zm_*); "
                "official sherpa-onnx Kokoro docs list a mixed zh-en sample for sid=52 "
                "(kokoro-1.0-sid-52-zh-en.wav), so this Chinese voice is documented for "
                "mixed Chinese/English text. No listening has been done to verify perceived "
                "voice identity across languages."
            ),
            "speaker_map_source": KOKORO_DOC_URL + "#map-between-speaker-id-and-speaker-name",
        },
        "generation": generation_doc,
        "audio": {
            "sample_rate_expected": EXPECTED_SAMPLE_RATE,
            "channels": 1,
            "encoding": "PCM signed 16-bit little-endian (RIFF/WAVE)",
            "conversion": (
                "sherpa-onnx GeneratedAudio.samples (float32) -> np.clip(-1,1) -> "
                "np.rint(x*32767) -> int16 little-endian; written with Python stdlib wave"
            ),
            "file_naming": f"wav/{speaker_slug}_<id>.wav",
            "warmup_file_naming": f"warmup/{speaker_slug}_warmup.wav",
            "normalization": "none",
            "effects": "none",
        },
        "sentences": sentences,
        "prescreen_review": {
            "human_listening": "not_performed",
            "asr": "not_performed",
            "status": "pending_human_review",
            "passed": False,
            "note": (
                "Generated WAVs are not a pass. docs/benchmark.md §模型与声线预筛 requires "
                "human listening/transcription before any keep/drop decision; this prescreen "
                "performed neither listening nor ASR."
            ),
        },
    }

    print(
        f"[prescreen] run_id={run_id} threads={args.num_threads} speaker={args.speaker_id}:{speaker_name} "
        f"lexicon={lexicon_mode} sentences={','.join(s['id'] for s in sentences)}"
    )
    print(f"[prescreen] run_dir={run_dir}")
    print(
        f"[prescreen] asset sha256={provenance['model']['asset'].get('sha256')} "
        f"matches_manifest={provenance['model']['asset'].get('sha256_matches_release_manifest')}"
    )

    # --- build + load model ----------------------------------------------------
    def _load_model():
        t0 = time.perf_counter()
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(model_dir / "model.int8.onnx"),
                    voices=str(model_dir / "voices.bin"),
                    tokens=str(model_dir / "tokens.txt"),
                    lexicon=",".join(str(p) for p in lexicon_paths),
                    length_scale=float(args.length_scale),
                ),
                provider="cpu",
                num_threads=int(args.num_threads),
                debug=False,
            ),
            max_num_sentences=int(args.max_num_sentences),
            silence_scale=float(args.silence_scale),
        )
        ok = bool(cfg.validate())
        if not ok:
            raise RuntimeError("OfflineTtsConfig.validate() returned False")
        tts = sherpa_onnx.OfflineTts(cfg)
        return tts, time.perf_counter() - t0

    loaded, load_stderr, load_error = call_capturing_stderr(_load_model)
    load_log_path = None
    if load_stderr.strip():
        load_log_path = logs_dir / "load.stderr.log"
        load_log_path.write_text(load_stderr, encoding="utf-8")
    if load_error is not None:
        (logs_dir / "fatal.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"[prescreen] FATAL during model load: {load_error!r}", file=sys.stderr)
        return 2
    assert loaded is not None
    tts, load_s = loaded
    load_ms = round(load_s * 1000.0, 3)
    print(f"[prescreen] model loaded in {load_ms} ms (threads={args.num_threads})")

    runtime_observed = {
        "tts_num_speakers": int(tts.num_speakers),
        "tts_sample_rate": int(tts.sample_rate),
        "tts_lang_reported": tts.lang,
        "expected_num_speakers": EXPECTED_NUM_SPEAKERS,
        "expected_sample_rate": EXPECTED_SAMPLE_RATE,
        "num_speakers_matches_v1_0_table": int(tts.num_speakers) == EXPECTED_NUM_SPEAKERS,
        "sample_rate_matches_expected": int(tts.sample_rate) == EXPECTED_SAMPLE_RATE,
        "speaker_id_in_range": 0 <= args.speaker_id < int(tts.num_speakers),
        "speaker_name": speaker_name,
        "speaker_id_to_name_table_size": len(SPEAKER_ID_TO_NAME),
        "load_stderr_log_path": rel_to_repo(load_log_path) if load_log_path else None,
    }
    if int(tts.num_speakers) != EXPECTED_NUM_SPEAKERS:
        warnings.append(
            f"tts.num_speakers={tts.num_speakers} != expected {EXPECTED_NUM_SPEAKERS} for v1_0"
        )
    if int(tts.sample_rate) != EXPECTED_SAMPLE_RATE:
        warnings.append(f"tts.sample_rate={tts.sample_rate} != expected {EXPECTED_SAMPLE_RATE}")
    if not (0 <= args.speaker_id < int(tts.num_speakers)):
        raise SystemExit(
            f"--speaker-id {args.speaker_id} out of range for num_speakers={tts.num_speakers}"
        )

    # --- warmup ----------------------------------------------------------------
    warmup_doc: dict[str, Any] = {"performed": False}
    if not args.no_warmup and args.warmup_text:
        wg = make_generation_config(sherpa_onnx, args.speaker_id, args.speed, args.silence_scale)

        def _warm():
            t0 = time.perf_counter()
            a = tts.generate(args.warmup_text, wg)
            return a, time.perf_counter() - t0

        wres, wstderr, werr = call_capturing_stderr(_warm)
        wparsed = parse_stderr(wstderr)
        wlog = None
        if wstderr.strip():
            wlog = logs_dir / "warmup.stderr.log"
            wlog.write_text(wstderr, encoding="utf-8")
        warmup_doc = {
            "performed": True,
            "role": "warmup",
            "text": args.warmup_text,
            "text_sha256": sha256_text(args.warmup_text),
            "sid": args.speaker_id,
            "speed": args.speed,
            "oov_words": wparsed["oov_words"],
            "unknown_tokens": wparsed["unknown_tokens"],
            "warning_lines": wparsed["warning_lines"],
            "stderr_log_path": rel_to_repo(wlog) if wlog else None,
        }
        if werr is not None:
            warmup_doc.update({"status": "error", "error": f"{type(werr).__name__}: {werr}"})
            warmup_doc["traceback"] = "".join(traceback.format_exception(type(werr), werr, werr.__traceback__))
            warnings.append(f"warmup generation failed: {warmup_doc['error']}")
            print(f"[prescreen] WARNING warmup failed: {warmup_doc['error']}")
        elif wres is None:
            warmup_doc.update({"status": "error", "error": "no warmup result"})
            warnings.append("warmup returned no result")
            print("[prescreen] WARNING warmup returned no result")
        elif len(wres[0].samples) == 0:
            warmup_doc.update({"status": "error", "error": "empty audio samples"})
            warnings.append("warmup produced empty audio")
            print("[prescreen] WARNING warmup produced empty audio")
        else:
            wa, wwall = wres
            wx, wstats = samples_stats(wa.samples)
            wsr = int(wa.sample_rate)
            wpath = warmup_dir / f"{speaker_slug}_warmup.wav"
            wwav = write_wav_verified(wx, wsr, wpath)
            warmup_doc.update(
                {
                    "status": "ok",
                    "wall_ms": round(wwall * 1000.0, 3),
                    "audio_s": round(wx.size / wsr, 6) if wsr else None,
                    "rtf": round(wwall / (wx.size / wsr), 6) if wsr and wx.size else None,
                    "samples": int(wx.size),
                    "sample_rate": wsr,
                    "wav_path": rel_to_repo(wpath),
                    "wav_path_relative_to_run": wpath.relative_to(run_dir).as_posix(),
                    "wav_sha256": wwav["sha256"],
                    "wav_bytes": wwav["bytes"],
                    "wav_header_verified": wwav["verified"],
                    **wstats,
                }
            )
            print(
                f"[prescreen] warmup ok wall={warmup_doc['wall_ms']} ms "
                f"audio={warmup_doc['audio_s']} s"
            )

    # --- six measured sentences -----------------------------------------------
    entries: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for s in sentences:
        sid_ = s["id"]
        gc = make_generation_config(sherpa_onnx, args.speaker_id, args.speed, args.silence_scale)

        def _gen(text=s["text"], gcfg=gc):
            t0 = time.perf_counter()
            a = tts.generate(text, gcfg)
            return a, time.perf_counter() - t0

        gen_res, stderr_text, gen_error = call_capturing_stderr(_gen)
        parsed = parse_stderr(stderr_text)
        stderr_log = None
        if stderr_text.strip():
            stderr_log = logs_dir / f"{sid_}.stderr.log"
            stderr_log.write_text(stderr_text, encoding="utf-8")

        base: dict[str, Any] = {
            "role": "sentence",
            "id": sid_,
            "text": s["text"],
            "text_sha256": s["text_sha256"],
            "lang": s["lang"],
            "group": s["group"],
            "corpus_order": s["corpus_order"],
            "run_order": s["run_order"],
            "sid": args.speaker_id,
            "speaker_name": speaker_name,
            "status": "error",
            "error": None,
            "traceback": None,
            "wall_ms": None,
            "wall_s": None,
            "audio_s": None,
            "rtf": None,
            "samples": None,
            "sample_rate": None,
            "channels": None,
            "wav_path": None,
            "wav_path_relative_to_run": None,
            "wav_sha256": None,
            "wav_bytes": None,
            "wav_format": None,
            "wav_header_verified": False,
            "wav_header": None,
            "peak_abs": None,
            "rms": None,
            "rms_dbfs": None,
            "clipped_samples": None,
            "all_finite": None,
            "text_complete": parsed["text_complete"],
            "oov_words": parsed["oov_words"],
            "unknown_tokens": parsed["unknown_tokens"],
            "stderr_warning_lines": parsed["warning_lines"],
            "stderr_log_path": rel_to_repo(stderr_log) if stderr_log else None,
        }

        if gen_error is not None:
            base["error"] = f"{type(gen_error).__name__}: {gen_error}"
            base["traceback"] = "".join(
                traceback.format_exception(type(gen_error), gen_error, gen_error.__traceback__)
            )
            errors.append({"id": sid_, "error": base["error"]})
            entries.append(base)
            print(f"[prescreen] {sid_} ERROR {base['error']}")
            continue

        assert gen_res is not None
        audio, wall_s = gen_res
        samples_n = len(audio.samples)
        sr = int(audio.sample_rate)
        if samples_n == 0 or sr <= 0 or not np.isfinite(wall_s):
            base["error"] = (
                f"invalid generation result: samples={samples_n}, sample_rate={sr}, wall_s={wall_s}"
            )
            errors.append({"id": sid_, "error": base["error"]})
            entries.append(base)
            print(f"[prescreen] {sid_} ERROR {base['error']}")
            continue

        x, stats = samples_stats(audio.samples)
        wpath = wav_dir / f"{speaker_slug}_{sid_}.wav"
        wwav = write_wav_verified(x, sr, wpath)
        audio_s = samples_n / sr
        rtf = wall_s / audio_s
        base.update(
            {
                "status": "ok",
                "wall_ms": round(wall_s * 1000.0, 3),
                "wall_s": round(wall_s, 6),
                "audio_s": round(audio_s, 6),
                "rtf": round(rtf, 6),
                "samples": int(samples_n),
                "sample_rate": sr,
                "channels": 1,
                "wav_path": rel_to_repo(wpath),
                "wav_path_relative_to_run": wpath.relative_to(run_dir).as_posix(),
                "wav_sha256": wwav["sha256"],
                "wav_bytes": wwav["bytes"],
                "wav_format": wwav["format"],
                "wav_header_verified": wwav["verified"],
                "wav_header": wwav["header"],
                **stats,
                "text_complete": parsed["text_complete"],
            }
        )
        if not wwav["verified"]:
            base["status"] = "error"
            base["error"] = "WAV header/PCM verification failed"
            errors.append({"id": sid_, "error": base["error"]})
        entries.append(base)
        flags = ""
        if parsed["oov_words"]:
            flags = f" OOV_SKIPPED={parsed['oov_words']}"
        print(
            f"[prescreen] {sid_} {base['status']} wall={base['wall_ms']} ms "
            f"audio={base['audio_s']} s rtf={base['rtf']} samples={samples_n}{flags}"
        )

    # --- summary ---------------------------------------------------------------
    ok_entries = [e for e in entries if e["status"] == "ok"]
    failed_entries = [e for e in entries if e["status"] != "ok"]
    wall_vals = [e["wall_ms"] for e in ok_entries]
    rtf_vals = [e["rtf"] for e in ok_entries]
    wall_ms_total = round(float(sum(wall_vals)), 3) if wall_vals else 0.0
    audio_s_total = round(float(sum(e["audio_s"] for e in ok_entries)), 6) if ok_entries else 0.0
    rtf_aggregate = (
        round((wall_ms_total / 1000.0) / audio_s_total, 6) if audio_s_total > 0 else None
    )
    oov_sentences = [e["id"] for e in ok_entries if not e["text_complete"]]
    oov_words_all: list[str] = []
    for e in ok_entries:
        for w in e["oov_words"] or []:
            if w not in oov_words_all:
                oov_words_all.append(w)

    all_ok = len(ok_entries) == len(entries) and len(entries) > 0
    generated_status = "complete" if all_ok else ("partial" if ok_entries else "failed")
    if not all_ok:
        text_integrity = "incomplete"
    elif len(oov_sentences) == 0:
        text_integrity = "complete"
    else:
        text_integrity = "oov_skipped"

    summary = {
        "requested": len(entries),
        "generated_ok": len(ok_entries),
        "failed": len(failed_entries),
        "wav_verified": sum(1 for e in ok_entries if e.get("wav_header_verified")),
        "text_complete_count": sum(1 for e in ok_entries if e.get("text_complete")),
        "oov_skipped_sentences": oov_sentences,
        "oov_words": oov_words_all,
        "all_generated_ok": all_ok,
        "all_text_complete": len(oov_sentences) == 0 and all_ok,
        "text_integrity": text_integrity,
        "wall_ms_total": wall_ms_total,
        "audio_s_total": audio_s_total,
        "rtf_aggregate": rtf_aggregate,
        "wall_ms_mean": round(float(sum(wall_vals) / len(wall_vals)), 3) if wall_vals else None,
        "wall_ms_min": min(wall_vals) if wall_vals else None,
        "wall_ms_max": max(wall_vals) if wall_vals else None,
        "rtf_min": min(rtf_vals) if rtf_vals else None,
        "rtf_max": max(rtf_vals) if rtf_vals else None,
    }

    if oov_sentences:
        warnings.append(
            f"OOV words skipped in {oov_sentences}: {oov_words_all}; text_complete=false for those sentences"
        )

    finished_at = utc_now_iso()
    run_wall_s = round(time.perf_counter() - run_start_perf, 3)

    measurement_doc = {
        "wall_time_definition": (
            "Per sentence: time.perf_counter() around one tts.generate(text, GenerationConfig) "
            "call only. Excludes model load, warmup, OOV/stderr capture setup, WAV write, "
            "SHA256, header verification and artifact writing."
        ),
        "rtf_definition": "wall_s / audio_s = per-sentence generation wall time divided by audio duration (lower is faster); python prescreen information only, not a formal RTF result.",
        "load_ms": load_ms,
        "load_definition": (
            "Wall time of building OfflineTtsConfig, cfg.validate() and constructing "
            "sherpa_onnx.OfflineTts (reads model.int8.onnx + voices.bin). Separate from per-sentence wall."
        ),
        "load_stderr_warning_lines": [ln.strip() for ln in load_stderr.splitlines() if ln.strip()],
        "warmup": warmup_doc,
        "repetitions_per_sentence": 1,
        "run_wall_s_before_artifact_writes": run_wall_s,
        "cold_or_warm": (
            "Warm: one non-corpus warmup generation precedes the six measured sentences. "
            "load_ms is reported separately; not a cold-start measurement."
        ),
        "timing_notes": [
            "Single machine, single run per configuration; no repeats or interleaving; not formal timing.",
            "The machine may have other workloads (see host.loadavg_1_5_15_at_start).",
            "4-thread run is a limited control, not a scaling claim.",
        ],
    }

    provenance.update(
        {
            "finished_at": finished_at,
            "status": generated_status,
            "text_integrity": text_integrity,
            "runtime_observed": runtime_observed,
            "warnings": warnings,
        }
    )

    config_doc = {
        "schema": SCHEMA_CONFIG,
        **provenance,
        "measurement": measurement_doc,
    }
    results_doc = {
        "schema": SCHEMA_RESULTS,
        **provenance,
        "measurement": measurement_doc,
        "results": entries,
        "summary": summary,
        "errors": errors,
    }

    (run_dir / "config.json").write_text(
        json.dumps(config_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "results.json").write_text(
        json.dumps(results_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    csv_fields = [
        "run_id",
        "num_threads",
        "speaker_id",
        "speaker_name",
        "lexicon_mode",
        "id",
        "lang",
        "group",
        "status",
        "wall_ms",
        "audio_s",
        "rtf",
        "samples",
        "sample_rate",
        "wav_path",
        "wav_sha256",
        "wav_bytes",
        "peak_abs",
        "rms_dbfs",
        "clipped_samples",
        "text_complete",
        "oov_words",
        "error",
    ]
    with (run_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for e in entries:
            writer.writerow(
                {
                    "run_id": run_id,
                    "num_threads": args.num_threads,
                    "speaker_id": args.speaker_id,
                    "speaker_name": speaker_name,
                    "lexicon_mode": lexicon_mode,
                    "id": e["id"],
                    "lang": e.get("lang") or "",
                    "group": e.get("group") or "",
                    "status": e["status"],
                    "wall_ms": "" if e["wall_ms"] is None else e["wall_ms"],
                    "audio_s": "" if e["audio_s"] is None else e["audio_s"],
                    "rtf": "" if e["rtf"] is None else e["rtf"],
                    "samples": "" if e["samples"] is None else e["samples"],
                    "sample_rate": "" if e["sample_rate"] is None else e["sample_rate"],
                    "wav_path": e.get("wav_path") or "",
                    "wav_sha256": e.get("wav_sha256") or "",
                    "wav_bytes": "" if e.get("wav_bytes") is None else e["wav_bytes"],
                    "peak_abs": "" if e.get("peak_abs") is None else e["peak_abs"],
                    "rms_dbfs": "" if e.get("rms_dbfs") is None else e["rms_dbfs"],
                    "clipped_samples": "" if e.get("clipped_samples") is None else e["clipped_samples"],
                    "text_complete": str(bool(e.get("text_complete"))).lower(),
                    "oov_words": ";".join(e.get("oov_words") or []),
                    "error": e.get("error") or "",
                }
            )

    readme = render_run_readme(
        run_id=run_id,
        provenance_doc=config_doc,
        measurement_doc=measurement_doc,
        entries=entries,
        summary=summary,
        command_shell=command_shell,
    )
    (run_dir / "README.md").write_text(readme, encoding="utf-8")

    print("")
    print(f"[prescreen] run_id            : {run_id}")
    print(f"[prescreen] status            : {generated_status}")
    print(f"[prescreen] text_integrity    : {text_integrity}")
    print(f"[prescreen] generated_ok      : {summary['generated_ok']}/{summary['requested']}")
    print(
        f"[prescreen] wall_ms total     : {summary['wall_ms_total']} ms "
        f"(mean {summary['wall_ms_mean']} ms)"
    )
    print(f"[prescreen] audio_s total     : {summary['audio_s_total']} s")
    print(f"[prescreen] RTF aggregate     : {summary['rtf_aggregate']}")
    print(f"[prescreen] WAV verified      : {summary['wav_verified']}/{summary['requested']}")
    if oov_sentences:
        print(
            f"[prescreen] WARNING OOV words skipped in {oov_sentences}: {oov_words_all} "
            "-> text_complete=false for those sentences"
        )
    print(f"[prescreen] artifacts         : {run_dir}")
    print("[prescreen] NOTE: Python/CPU prescreen only, not Swift formal timing. "
          "Human listening not performed; generated WAVs are NOT a pass.")
    return 0 if all_ok else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("[prescreen] interrupted", file=sys.stderr)
        sys.exit(130)

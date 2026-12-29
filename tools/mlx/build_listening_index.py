#!/usr/bin/env python3
"""Build the anonymous listening index draft from MLX prescreen runs.

Reads one or more results.json files produced by tools/mlx/prescreen.py, copies
their OK WAVs into results/screen/mlx/listening/audio/L01.wav ... in a seeded
shuffled order, and writes:

  results/screen/mlx/listening.md        listener-facing draft (no voice/model mapping)
  results/screen/mlx/listening-key.json  host-only anonymous -> config/voice mapping
  results/screen/mlx/listening/audio/    anonymous copies of raw native WAVs

The files are raw dry prescreen audio at native 24 kHz mono: no loudness
matching, no radio effect, no trimming and no normalization. This tool does not
listen to or transcribe anything, and no listening conclusion is implied.

Usage (from the repository root):

    uv run --extra review python tools/mlx/build_listening_index.py \
        --run-id 20261224T162056Z-vivian 20261224T162121Z-ryan \
        --shuffle-seed 20261225 --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA_KEY = "atc-voice.mlx-prescreen.listening-key.v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = REPO_ROOT / "results" / "screen" / "mlx"
DEFAULT_CORPUS = REPO_ROOT / "docs" / "corpus.md"
ANSWER_ROW_RE = re.compile(
    r"^\|\s*([A-Z]\d+(?:[、,，/][A-Z]\d+)*)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$"
)


class ListeningIndexError(Exception):
    pass


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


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
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def parse_answer_rows(corpus_path: Path) -> list[dict[str, Any]]:
    raw = corpus_path.read_text(encoding="utf-8")
    m = re.search(r"^##\s+六句听辨答案\s*$", raw, flags=re.M)
    if not m:
        raise ListeningIndexError(f"{corpus_path} has no '## 六句听辨答案' section")
    rest = raw[m.end() :]
    nxt = re.search(r"^##\s+", rest, flags=re.M)
    section = rest[: nxt.start()] if nxt else rest
    rows: list[dict[str, Any]] = []
    for line in section.splitlines():
        hit = ANSWER_ROW_RE.match(line.strip())
        if not hit:
            continue
        ids = [
            x.strip()
            for x in re.split(r"[、,，/]", hit.group(1))
            if re.fullmatch(r"[A-Z]\d+", x.strip())
        ]
        rows.append(
            {"ids": ids, "expected": hit.group(2).strip(), "special_check": hit.group(3).strip()}
        )
    if not rows:
        raise ListeningIndexError(f"could not parse answer rows from {corpus_path}")
    return rows


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build anonymous listening index draft from MLX prescreen runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument(
        "--run-id",
        nargs="+",
        required=True,
        help="Prescreen run ids to include (subdirectories of --out-root); order is preserved before the seeded shuffle.",
    )
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    p.add_argument("--shuffle-seed", type=int, default=20261225)
    p.add_argument("--label-prefix", default="L", help="Anonymous label prefix (L01, L02, ...).")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing listening/ audio directory, listening-key.json and listening.md.",
    )
    return p.parse_args(argv)


def collect_items(out_root: Path, run_ids: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    runs_meta: list[dict[str, Any]] = []
    for order, run_id in enumerate(run_ids):
        run_dir = (out_root / run_id).resolve()
        if run_dir.parent != out_root:
            raise ListeningIndexError(f"run id {run_id!r} does not resolve to a child of {out_root}")
        results_path = run_dir / "results.json"
        if not results_path.is_file():
            raise ListeningIndexError(f"missing results.json for run {run_id!r}: {results_path}")
        results = json.loads(results_path.read_text(encoding="utf-8"))
        if results.get("kind") != "python_prescreen" or results.get("formal_benchmark") is not False:
            raise ListeningIndexError(f"run {run_id!r} is not a Python prescreen result")
        voice = results.get("voice")
        sentences = results.get("sentences") or []
        ok = [s for s in sentences if s.get("status") == "ok"]
        if not ok:
            raise ListeningIndexError(f"run {run_id!r} has no OK sentences")
        if len(ok) != len(sentences):
            raise ListeningIndexError(
                f"run {run_id!r} has failed sentences; fix or exclude before building the listening index"
            )
        for s in ok:
            if not s.get("wav_path") or not s.get("wav_sha256"):
                raise ListeningIndexError(f"run {run_id!r} sentence {s.get('id')} lacks wav_path/sha256")
            src = Path(s["wav_path"])
            if not src.is_absolute():
                src = REPO_ROOT / src
            src = src.resolve()
            if not src.is_file():
                raise ListeningIndexError(f"source WAV missing: {src}")
            actual_sha = sha256_file(src)
            if actual_sha != s["wav_sha256"]:
                raise ListeningIndexError(
                    f"source WAV sha256 mismatch for {run_id}/{s['id']}: {actual_sha} != {s['wav_sha256']}"
                )
            items.append(
                {
                    "order": order,
                    "seq": len(items),
                    "run_id": run_id,
                    "voice": voice,
                    "sentence_id": s["id"],
                    "language": s.get("language"),
                    "text": s.get("text"),
                    "duration_seconds": s.get("duration_seconds"),
                    "samples": s.get("samples"),
                    "sample_rate": s.get("sample_rate"),
                    "channels": s.get("channels"),
                    "source_wav": repo_relative(src),
                    "source_wav_sha256": actual_sha,
                    "seed": s.get("seed"),
                }
            )
        runs_meta.append(
            {
                "run_id": run_id,
                "voice": voice,
                "model_repo": (results.get("model") or {}).get("repo"),
                "model_revision": (results.get("model") or {}).get("revision"),
                "results_path": repo_relative(results_path),
                "results_sha256": sha256_file(results_path),
                "sentence_ids": [s["id"] for s in ok],
            }
        )
    return items, runs_meta


def build_listening_md(
    *,
    items: list[dict[str, Any]],
    shuffle_seed: int,
    answer_rows: list[dict[str, Any]],
    created_at: str,
) -> str:
    n = len(items)
    run_ids: list[str] = []
    for it in items:
        if it["run_id"] not in run_ids:
            run_ids.append(it["run_id"])
    n_runs = len(run_ids)

    L: list[str] = []
    L.append("# MLX Python 预筛 · 匿名听辨索引（草案）")
    L.append("")
    L.append("> **状态：待听辨（未听辨、未判定、不得计为通过）。** 本文件是复核组整合前的主持人/听者索引草案，")
    L.append("> 不是听辨结论，也不是正式成绩。未经人工听辨并记录听写结果，不得把任何配置当作通过预筛。")
    L.append("")
    L.append(f"- 生成时间（UTC）：`{created_at}`")
    L.append(f"- 样条数：{n}（{n_runs} 个固定声线配置 × 同一组核心样句）；匿名后按 `--shuffle-seed {shuffle_seed}` 打乱。")
    L.append("- 生成脚本：`tools/mlx/build_listening_index.py`；音频来源：`tools/mlx/prescreen.py` 的 Python 预筛运行。")
    L.append("")
    L.append("## 这些文件是什么")
    L.append("")
    L.append("- 原始、干声的 Python 预筛 WAV：**原生 24 kHz、单声道、16-bit PCM（RIFF/WAVE）**。")
    L.append("- 未做响度匹配、未做电台效果、未裁剪首尾静音、未做增益归一化；只做了 float → PCM16 量化。")
    L.append("- 正式盲听需要的统一电台效果副本与按整句匹配响度的试听副本**尚未制作**；复核组可按")
    L.append("  [docs/corpus.md](../../../docs/corpus.md) §正式盲听 与 [docs/benchmark.md](../../../docs/benchmark.md)")
    L.append("  继续整合。")
    L.append("- 文件名为匿名编号，不含模型名、声线名或样句编号；对应关系只在主持人文件")
    L.append("  [`listening-key.json`](listening-key.json) 中。")
    L.append("- 这是 Python/mlx-audio 预筛，不是 Swift 正式计时，也不是正式测量记录。")
    L.append("")
    L.append("## 给听者（交卷前）")
    L.append("")
    L.append("1. 先听写、后看答案。逐条试听 `listening/audio/` 下的 WAV，在下方“听辨记录表”写下听到的内容；")
    L.append("   提交前不要打开“主持人索引”“交卷后核对答案”或 `listening-key.json`。")
    L.append("2. 记录呼号、数字（尤其前导 0）、左右跑道方向、许可/等待动作、频率小数点、复飞、高度与单位；")
    L.append("   同时记录整句是否完整、是否有明显变声、断句或异常尾音。")
    L.append("3. 成对复听时，请明确记录中英切换是否仍像同一位管制员及判断理由。")
    L.append("4. **不得用 ASR 转写代替人工听辨**；本预筛也未做任何听辨结论。")
    L.append("")
    L.append("## 听者文件清单（匿名，交卷前可给听者）")
    L.append("")
    L.append("| 匿名编号 | WAV 文件 | 语种 | 时长 (s) |")
    L.append("| --- | --- | --- | --- |")
    for it in items:
        L.append(
            f"| {it['label']} | `listening/audio/{it['label']}.wav` | {it['language']} | {it['duration_seconds']} |"
        )
    L.append("")
    L.append("## 听辨记录表（听者填写；一位听者一份）")
    L.append("")
    L.append("| 匿名编号 | 听写原文（听到什么写什么） | 关键字段是否齐全 | 同一声线 / 割裂 | 异常尾音或备注 |")
    L.append("| --- | --- | --- | --- | --- |")
    for it in items:
        L.append(f"| {it['label']} |  |  |  |  |")
    L.append("")
    L.append("关键字段的对照口径（交卷后再看答案表）：呼号、航班号前导零、跑道编号与左右后缀、等待/许可动作、")
    L.append("频率小数点前后、复飞、高度数值与单位。")
    L.append("")
    L.append("## 主持人索引（含样句与合成文本；**听写前勿给听者**）")
    L.append("")
    L.append("| 匿名编号 | 样句 | 语种 | 合成用文本（docs/corpus.md 固定语料原文） |")
    L.append("| --- | --- | --- | --- |")
    for it in items:
        L.append(f"| {it['label']} | {it['sentence_id']} | {it['language']} | {it['text']} |")
    L.append("")
    L.append("## 交卷后核对答案（摘自 docs/corpus.md §六句听辨答案；**交卷前勿给听者**）")
    L.append("")
    L.append("| 样句 | 预期听清的内容 | 特别检查 |")
    L.append("| --- | --- | --- |")
    for row in answer_rows:
        label_ids = "、".join(row["ids"])
        L.append(f"| {label_ids} | {row['expected']} | {row['special_check']} |")
    L.append("")
    L.append("答案仅供交卷后核对；斜线只标记建议停顿，不输入合成器；未审校字段仍待定，不用模型输出反推正确答案。")
    L.append("")
    L.append("## 配置映射（仅主持人）")
    L.append("")
    L.append("- 匿名编号 ↔ 配置/声线 ↔ 样句 ↔ 源文件与 SHA256 的完整映射见 [`listening-key.json`](listening-key.json)。")
    L.append("  **该文件在听写交卷前不得给听者。**")
    L.append("- 每个配置的完整参数、版本、模型 revision、逐句时长与 SHA256 见同级各 `<run-id>/config.json` 与")
    L.append("  `<run-id>/results.json`；这些文件同样包含声线名，交卷前不要发给听者。")
    L.append("- 匿名音频是源 WAV 的逐字节副本（构建时校验 SHA256 一致）。")
    L.append("")
    L.append("## 状态与待核项")
    L.append("")
    L.append("- **尚未进行人工听辨**；没有听辨结论、没有评分、没有通过名单。生成成功 ≠ 预筛通过。")
    L.append("- 待复核组完成：独立听者盲听、回收听写、对照答案、记录复听与去留依据；按需制作电台效果与整句响度匹配副本。")
    L.append("- 本预筛未使用 ASR。ASR 只在正式长跑之后做批量筛查，且不能替代人工听辨。")
    L.append("- 正式原生测量（Swift 工具层）与 Python 预筛分开记录；本目录的墙钟耗时只作预筛信息。")
    L.append("- 复核组可将本草案合并进 `results/review/` 的正式盲听索引；合并时保留匿名编号与 `listening-key.json` 的对应关系。")
    L.append("")
    return "\n".join(L)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.out_root).expanduser().resolve()
    corpus_path = Path(args.corpus).expanduser().resolve()
    listening_dir = (out_root / "listening").resolve()
    audio_dir = listening_dir / "audio"
    key_path = out_root / "listening-key.json"
    md_path = out_root / "listening.md"

    if not out_root.is_dir():
        print(f"listening index error: out-root not found: {out_root}", file=sys.stderr)
        return 2
    if listening_dir.parent != out_root:
        print(f"listening index error: unsafe listening dir: {listening_dir}", file=sys.stderr)
        return 2
    if not corpus_path.is_file():
        print(f"listening index error: corpus not found: {corpus_path}", file=sys.stderr)
        return 2
    try:
        items, runs_meta = collect_items(out_root, list(args.run_id))
        answer_rows = parse_answer_rows(corpus_path)
    except ListeningIndexError as exc:
        print(f"listening index error: {exc}", file=sys.stderr)
        return 2

    if listening_dir.exists() or key_path.exists() or md_path.exists():
        if not args.overwrite:
            print(
                "listening index error: listening/ or listening-key.json/listening.md already exists; "
                "pass --overwrite to replace",
                file=sys.stderr,
            )
            return 2
        if listening_dir.exists():
            # Safety: only remove the verified direct child 'listening' directory.
            if listening_dir.parent != out_root or listening_dir.name != "listening":
                print(f"listening index error: refusing to remove {listening_dir}", file=sys.stderr)
                return 2
            shutil.rmtree(listening_dir)

    # Deterministic pre-shuffle ordering then seeded shuffle across all configs.
    items.sort(key=lambda it: (it["order"], it["seq"]))
    rng = random.Random(int(args.shuffle_seed))
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["label"] = f"{args.label_prefix}{i:02d}"

    audio_dir.mkdir(parents=True, exist_ok=False)
    labels: dict[str, Any] = {}
    for it in items:
        src = REPO_ROOT / it["source_wav"] if not Path(it["source_wav"]).is_absolute() else Path(it["source_wav"])
        dst = audio_dir / f"{it['label']}.wav"
        shutil.copyfile(src, dst)
        dst_sha = sha256_file(dst)
        if dst_sha != it["source_wav_sha256"]:
            print(f"listening index error: copy sha mismatch for {it['label']}", file=sys.stderr)
            return 1
        labels[it["label"]] = {
            "anon_wav": repo_relative(dst),
            "anon_wav_sha256": dst_sha,
            "language": it["language"],
            "duration_seconds": it["duration_seconds"],
            "samples": it["samples"],
            "sample_rate": it["sample_rate"],
            "channels": it["channels"],
            "sentence_id": it["sentence_id"],
            "text": it["text"],
            "run_id": it["run_id"],
            "voice": it["voice"],
            "seed": it["seed"],
            "source_wav": it["source_wav"],
            "source_wav_sha256": it["source_wav_sha256"],
        }

    created_at = utc_now_iso()
    key: dict[str, Any] = {
        "schema": SCHEMA_KEY,
        "created_at": created_at,
        "formal_benchmark": False,
        "warning": "HOST ONLY — contains voice/config mapping. Do not give to the listener before the transcript is submitted.",
        "shuffle_seed": int(args.shuffle_seed),
        "label_prefix": args.label_prefix,
        "label_order": [it["label"] for it in items],
        "runs": runs_meta,
        "labels": labels,
    }
    write_json_atomic(key_path, key)
    md_text = build_listening_md(
        items=items,
        shuffle_seed=int(args.shuffle_seed),
        answer_rows=answer_rows,
        created_at=created_at,
    )
    write_text_atomic(md_path, md_text)

    print(f"listening audio: {audio_dir} ({len(items)} files)")
    print(f"host key: {key_path}")
    print(f"draft md: {md_path}")
    for it in items:
        print(f"  {it['label']}  {it['language']:<7}  {it['duration_seconds']:>6}s  <- {it['run_id']} / {it['voice']} / {it['sentence_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

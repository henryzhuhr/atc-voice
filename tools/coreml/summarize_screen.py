#!/usr/bin/env python3
"""Render a human-readable Markdown summary for one `voice-bench-coreml` output directory.

Reads the harness artifacts only (config-*.json, sentences.csv, summary-*.json, startup.json)
and the backend metadata frozen in the config snapshot. Does not modify the run.

Usage:
  python3 tools/coreml/summarize_screen.py results/screen/coreml/<run-id> [--out summary.md]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path


def latest(pattern: str) -> Path | None:
    matches = sorted(glob.glob(pattern), key=lambda p: Path(p).stat().st_mtime)
    return Path(matches[-1]) if matches else None


def fmt(value, digits=1, dash="-"):
    if value in (None, ""):
        return dash
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="output directory of a voice-bench-coreml run")
    parser.add_argument("--out", help="write Markdown here instead of stdout")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_path = latest(str(run_dir / "config-*.json"))
    csv_path = run_dir / "sentences.csv"
    if config_path is None or not csv_path.is_file():
        print(f"missing config snapshot or sentences.csv in {run_dir}", file=sys.stderr)
        return 2
    snapshot = json.loads(config_path.read_text())
    meta = snapshot.get("backendMetadata", {})
    config = snapshot.get("config", {})
    startup = {}
    if (run_dir / "startup.json").is_file():
        startup = json.loads((run_dir / "startup.json").read_text())
    summary_path = latest(str(run_dir / "summary-*.json"))
    summary = json.loads(summary_path.read_text()) if summary_path else None

    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    lines: list[str] = []
    lines.append(f"# Core ML / TTSKit run summary — `{config.get('runID', run_dir.name)}`")
    lines.append("")
    lines.append("> 机器生成摘要（`tools/coreml/summarize_screen.py`）。**无人听辨；音频仅为待人工听辨的预筛样本，不构成预筛通过。**")
    lines.append("")
    lines.append("## 冻结配置")
    lines.append("")
    lines.append(f"- backend: `{meta.get('backend')}` (adapter `{meta.get('adapter_version')}`)")
    lines.append(f"- model: `{meta.get('model_id')}` @ revision `{meta.get('model_revision')}` (variant {meta.get('model_variant')})")
    lines.append(f"- voice: `{meta.get('voice')}`; language map: `{meta.get('language_map')}`")
    lines.append(f"- sample rate: {meta.get('sample_rate')} Hz, {meta.get('channels')} channel(s); streaming support: {meta.get('streaming')}")
    lines.append(f"- run mode: stream={config.get('stream')}, phase={config.get('phase')}, round={config.get('round')}, attempt={config.get('attempt')}, seed_group={config.get('seedGroup')}")
    lines.append(f"- compute: `{meta.get('compute_units')}` → {meta.get('compute_units_effective')}")
    lines.append(f"- decoder modes: speech_decoder={meta.get('speech_decoder_mode')}, multi_code_decoder={meta.get('multi_code_decoder_mode')}")
    lines.append(f"- generation: temperature={meta.get('generation.temperature')}, top_k={meta.get('generation.top_k')}, "
                 f"repetition_penalty={meta.get('generation.repetition_penalty')}, max_new_tokens={meta.get('generation.max_new_tokens')}, "
                 f"chunking={meta.get('generation.chunking_strategy')}")
    lines.append(f"- prompt cache: `{meta.get('prompt_cache_policy')}` (prebuilt={meta.get('prompt_cache_prebuilt')}; {meta.get('prompt_cache_note')})")
    lines.append(f"- seed: {meta.get('seed_policy')}")
    lines.append(f"- runtime: {meta.get('runtime')}; TTSKit `{meta.get('ttskit_revision_short')}` ({meta.get('ttskit_revision')}); {meta.get('os_version')}; {meta.get('machine')}")
    lines.append(f"- corpus: `{config.get('corpusPath')}`; ids: `{','.join(config.get('sampleIDs') or []) or '(all)'}`; timeout: {config.get('timeoutSeconds')} s")
    lines.append(f"- download_base: `{meta.get('download_base')}`; model_folder: `{meta.get('model_folder')}`")
    lines.append("")
    lines.append("## 启动/加载（不计入逐句 total_ms）")
    lines.append("")
    if startup:
        lines.append(f"- CLI 入口 → backend ready: **{fmt(startup.get('cli_to_backend_ready_seconds'), 3)} s**"
                     f"（进程启动 → backend ready 约 {fmt(startup.get('process_age_at_backend_ready_seconds'), 3)} s）")
        lines.append(f"- 整个 CLI 进程（含生成）: {fmt(startup.get('total_cli_seconds'), 3)} s；outcome={startup.get('outcome')}")
    lines.append(f"- cache verify: {fmt(meta.get('cache_resolve_seconds'), 3)} s; prewarm: {fmt(meta.get('prewarm_seconds'), 3)} s (prewarm={meta.get('prewarm')}); "
                 f"loadModels: {fmt(meta.get('load_seconds'), 3)} s (TTSKit modelLoad={fmt(meta.get('model_load_seconds_ttskit'), 3)} s, tokenizer={fmt(meta.get('tokenizer_load_seconds_ttskit'), 3)} s); "
                 f"prompt caches: {fmt(meta.get('prompt_cache_build_seconds'), 3)} s")
    lines.append("")
    lines.append("## 逐句结果")
    lines.append("")
    lines.append("| id | lang | status | total_ms | audio_s | RTF | samples | sr | chunks | first_chunk_ms | first_speech_ms | onset_ms | lead_silence_ms | buffer_ready_ms | underruns | rss_mb | peak_rss_mb | error |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in rows:
        total_ms = float(r["total_ms"]) if r.get("total_ms") else None
        samples = int(r["samples"]) if r.get("samples") else 0
        sr = int(r["sample_rate"]) if r.get("sample_rate") else 0
        audio_s = samples / sr if sr else None
        rtf = r.get("rtf") or None
        lines.append(
            "| " + " | ".join([
                r.get("sample_id", ""), r.get("lang", ""), r.get("status", ""),
                fmt(total_ms, 1), fmt(audio_s, 3), fmt(rtf, 3),
                str(samples), str(sr), r.get("chunk_count", ""),
                fmt(r.get("first_chunk_ms"), 1), fmt(r.get("first_speech_block_ms"), 1),
                fmt(r.get("speech_onset_ms"), 1), fmt(r.get("leading_silence_ms"), 1),
                fmt(r.get("buffer_ready_ms"), 1), r.get("underruns", "") or "-",
                fmt(r.get("rss_mb"), 1), fmt(r.get("peak_rss_mb"), 1),
                (r.get("error") or "").replace("|", "\\|"),
            ]) + " |")
    lines.append("")
    if summary and summary.get("groups"):
        lines.append("## 分组汇总（来自 harness summary；样本量小，仅观察）")
        lines.append("")
        lines.append("| phase | lang | group | streaming | total | ok | failed | p50_ms | p95_ms | max_ms | rtf_p50 | rtf_p95 | first_speech_p95_ms | underrun_total |")
        lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for g in summary["groups"]:
            lines.append("| " + " | ".join([
                g.get("phase", ""), g.get("lang", ""), g.get("group", ""), str(g.get("streaming")),
                str(g.get("total")), str(g.get("ok")), str(g.get("failed")),
                fmt(g.get("p50TotalMs")), fmt(g.get("p95TotalMs")), fmt(g.get("maxTotalMs")),
                fmt(g.get("rtfP50"), 3), fmt(g.get("rtfP95"), 3), fmt(g.get("firstSpeechBlockP95Ms")),
                str(g.get("underrunTotal")),
            ]) + " |")
        lines.append("")
    lines.append("## 待人工听辨")
    lines.append("")
    lines.append("- 尚无任何听辨结果：上述音频与逐句记录只证明推理链路、采样率、流式分块与计时可用。")
    lines.append("- 需要人工按 `docs/corpus.md#六句听辨答案` 听写并核对 Z1/E1（1234、09L）、Z4/E4（017、09R 外等待）、C1（滑行至 27R 外等待、118.1）、A3（8633、复飞、1200 米）及中英同一席位的音色一致性；未听辨前不写“通过”。")
    lines.append("")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

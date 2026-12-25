#!/usr/bin/env python3
"""Offline ASR alarm screening for the blind listening kit.

This tool is a screening aid only.  It does not replace human listening and it
must never be used to mark a sample as passing.  An ASR alarm can be caused by
the recognizer or by an overly narrow normalization rule, not only by a TTS
misreading.  An ASR no-alarm is not evidence that the audio is correct.

Typical run from the repository root:

    .local/mlx/venv/bin/python tools/review/asr_screen.py

The default run transcribes the 24 dry clips with the pinned local Whisper
large-v3-turbo MLX checkpoint, compares the transcript against structured
fields in Resources/answers.v1.json, and writes JSON/CSV/README files under
results/review/asr/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import time
import traceback
import unicodedata
import wave
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "asr-screen-v1"

DISCLAIMER = (
    "仅作计时结束后的离线 ASR 报警筛查，不能替代人工听辨。"
    "ASR 未报警 ≠ 正确；ASR 报警 ≠ TTS 错读；"
    "未做人工听辨，不得判定通过，结论一律待人工复核。"
)

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "Qwen3-ASR-0.6B-8bit": {
        "repo": "mlx-community/Qwen3-ASR-0.6B-8bit",
        "revision": "89e96d92ba34aca20b3e29fb10cc284097d1219f",
        "weights_file": "model.safetensors",
        "weights_size_bytes": 1006229426,
        "weights_sha256": "b5bfe4abc1b4c6e58b633096682ec2b6297298add1527119936107d211adf0e8",
        "download_notes": (
            "HF API model.sha 固定到上述 revision；权重以并发 HTTP Range 下载到 "
            ".local/mlx/models/Qwen3-ASR-0.6B-8bit，并校验字节数与 SHA-256。"
        ),
        "selection_notes": (
            "最终主筛查模型。先下载并试跑 mlx-community/whisper-small-mlx，随后升级到 "
            "mlx-community/whisper-large-v3-turbo；两者在中文干声 smoke test 中都有较多同音字替换"
            "（如 跑道↔跑到、洞↔动、幺↔妖、米↔迷、川航↔穿航），会把 ASR 的用字选择大量报成 alarm。"
            "因此改用中文/英文都更强的 Qwen3-ASR-0.6B-8bit 做主筛查。Whisper large-v3-turbo "
            "的完整对照输出保留在 results/review/asr/whisper_large_v3_turbo_crosscheck/，"
            "其 alarm 不作为 TTS 错读证据。主筛查仍只做规则比对，未做人工听辨。"
        ),
    },
    "whisper-large-v3-turbo": {
        "repo": "mlx-community/whisper-large-v3-turbo",
        "revision": "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
        "weights_file": "weights.safetensors",
        "weights_size_bytes": 1613977612,
        "weights_sha256": "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6",
        "download_notes": (
            "HF API model.sha was pinned to the revision above. The weights were "
            "downloaded to .local/mlx/models/whisper-large-v3-turbo with parallel "
            "HTTP Range requests (24 workers) after a single-stream Hugging Face "
            "Hub download was too slow; byte size and SHA-256 were verified."
        ),
        "selection_notes": (
            "Whisper 对照模型。先试跑 whisper-small-mlx 后升级到此模型；完整独立输出保留在 "
            "results/review/asr/whisper_large_v3_turbo_crosscheck/（如存在）。"
            "其中文同音字误识别会触发 alarm，只作 ASR 敏感性对照，不直接判为 TTS 错读。"
        ),
    },
    "whisper-small-mlx": {
        "repo": "mlx-community/whisper-small-mlx",
        "revision": "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e",
        "weights_file": "weights.npz",
        "weights_size_bytes": 481307592,
        "weights_sha256": "55b6674c9b339702d486e2b1573839a66f8ec8f821ed2886993ef717a86b09f5",
        "download_notes": "Downloaded for smoke testing only; parallel HTTP Range download verified by size and SHA-256.",
        "selection_notes": "只用于中文 smoke test；中文同音字替换明显，未作为最终主筛查模型。",
    },
}

MODEL_SOURCE_DIR = Path(".local/mlx/models")
DEFAULT_MODEL = MODEL_SOURCE_DIR / "Qwen3-ASR-0.6B-8bit"

CONFIG_SHORT = {
    "mlx-python-vivian-customvoice-8bit": "MLX Python Vivian",
    "mlx-python-ryan-customvoice-8bit": "MLX Python Ryan",
    "mlx-swift-06b-vivian-whole": "MLX Swift Vivian",
    "coreml-06b-vivian-all-whole": "CoreML Vivian",
}


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

ZH_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "洞": 0,
    "幺": 1,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "拐": 7,
    "八": 8,
    "九": 9,
}
ZH_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1000, "万": 10000}
ZH_NUMBER_CHARS = "".join(ZH_DIGITS) + "".join(ZH_UNITS)
_ZH_NUMBER_RUN_RE = re.compile(
    rf"[{re.escape(ZH_NUMBER_CHARS)}]+(?:点[{re.escape(ZH_NUMBER_CHARS)}]+)?"
)

EN_DIGIT_WORDS: dict[str, int] = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "niner": 9,
}
EN_TEENS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
EN_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
EN_MAGNITUDES: dict[str, int] = {"hundred": 100, "thousand": 1000, "million": 1000000}
EN_DECIMAL_WORDS = {"decimal", "point", "dot"}
EN_CARDINAL_TRIGGERS = set(EN_TEENS) | set(EN_TENS) | set(EN_MAGNITUDES)
_EN_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+|[\u4e00-\u9fff]+|[^\s]")


def _load_opencc():
    try:
        from opencc import OpenCC  # type: ignore

        return OpenCC("t2s")
    except Exception:
        return None


def _zh_units_to_number(run: str) -> str:
    """Convert a Chinese spoken-number run to a digit string.

    A run containing 十/百/千/万 is parsed as a Chinese numeral (三千米 ->
    3000米, 一千二百 -> 1200). A run without those units is digit-by-digit
    (洞幺拐 -> 017, 幺两洞洞 -> 1200), preserving leading zeroes.
    """

    if "点" in run:
        left, right = run.split("点", 1)
        return f"{_zh_units_to_number(left)}.{_zh_units_to_number(right)}"
    if not any(ch in ZH_UNITS for ch in run):
        return "".join(str(ZH_DIGITS[ch]) for ch in run if ch in ZH_DIGITS)

    total = 0
    section = 0
    number = 0
    for ch in run:
        if ch in ZH_DIGITS:
            number = ZH_DIGITS[ch]
        elif ch == "万":
            section += number
            total += (section or 1) * 10000
            section = 0
            number = 0
        elif ch in ZH_UNITS:
            unit = ZH_UNITS[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
    value = total + section + number

    # Common colloquial shorthand: 一千二 -> 1200, 一百二 -> 120, 一万二 -> 12000.
    # Only apply when there is no 零 (which marks an explicit non-shorthand gap)
    # and the run ends with a digit directly after a 百/千/万 unit.
    if (
        len(run) >= 2
        and "零" not in run
        and run[-1] in ZH_DIGITS
        and run[-2] in ("百", "千", "万")
    ):
        base = int(_zh_units_to_number(run[:-1]))
        value = base + ZH_DIGITS[run[-1]] * (ZH_UNITS[run[-2]] // 10)
    return str(value)


def _parse_en_cardinal(tokens: list[str]) -> int:
    total = 0
    current = 0
    for word in tokens:
        if word == "and":
            continue
        if word in EN_DIGIT_WORDS:
            current += EN_DIGIT_WORDS[word]
        elif word in EN_TEENS:
            current += EN_TEENS[word]
        elif word in EN_TENS:
            current += EN_TENS[word]
        elif word == "hundred":
            current = (current or 1) * 100
        elif word == "thousand":
            total += (current or 1) * 1000
            current = 0
        elif word == "million":
            total = (total + (current or 1)) * 1000000
            current = 0
        else:
            raise ValueError(f"not an English number word: {word!r}")
    return total + current


def _en_chunk_to_number(tokens: list[str]) -> str | None:
    tokens = [t for t in tokens if t != "and" or len(tokens) > 1]
    if not tokens:
        return None
    if len(tokens) == 1 and re.fullmatch(r"\d+(?:\.\d+)?", tokens[0]):
        return tokens[0]
    if all(re.fullmatch(r"\d+", t) for t in tokens):
        return "".join(tokens)
    if any(t in EN_CARDINAL_TRIGGERS for t in tokens):
        if any(re.fullmatch(r"\d+(?:\.\d+)?", t) for t in tokens):
            return None
        try:
            return str(_parse_en_cardinal(tokens))
        except ValueError:
            return None
    # Only zero..nine / niner / oh: aviation style digit-by-digit, keep zeroes.
    out: list[str] = []
    for token in tokens:
        if token in EN_DIGIT_WORDS:
            out.append(str(EN_DIGIT_WORDS[token]))
        elif re.fullmatch(r"\d+", token):
            out.append(token)
        else:
            return None
    return "".join(out)


def _en_group_to_number(group: list[str]) -> str | None:
    parts: list[list[str]] = [[]]
    for token in group:
        if token in EN_DECIMAL_WORDS:
            parts.append([])
        else:
            parts[-1].append(token)
    while parts and not parts[-1]:
        parts.pop()
    if not parts or any(not part for part in parts):
        return None
    if len(parts) == 1:
        return _en_chunk_to_number(parts[0])
    if len(parts) == 2:
        left = _en_chunk_to_number(parts[0])
        right = _en_chunk_to_number(parts[1])
        if left is not None and right is not None:
            return f"{left}.{right}"
    return None


def _is_en_number_token(token: str) -> bool:
    return bool(
        re.fullmatch(r"\d+(?:\.\d+)?", token)
        or token in EN_DIGIT_WORDS
        or token in EN_TEENS
        or token in EN_TENS
        or token in EN_MAGNITUDES
        or token in EN_DECIMAL_WORDS
        or token == "and"
    )


def _is_en_number_start(token: str) -> bool:
    return bool(
        re.fullmatch(r"\d+(?:\.\d+)?", token)
        or token in EN_DIGIT_WORDS
        or token in EN_TEENS
        or token in EN_TENS
        or token in EN_MAGNITUDES
    )


def _convert_en_number_words(text: str) -> str:
    tokens = _EN_TOKEN_RE.findall(text)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not _is_en_number_start(token):
            out.append(token)
            i += 1
            continue
        j = i
        group: list[str] = []
        while j < len(tokens) and _is_en_number_token(tokens[j]):
            group.append(tokens[j])
            j += 1
        while group and group[-1] == "and":
            group.pop()
            j -= 1
        converted = _en_group_to_number(group)
        if converted is None:
            out.extend(group)
        else:
            out.append(converted)
        i = j
    return " ".join(out)


def normalize_transcript(raw_text: str, opencc_converter=None) -> tuple[str, list[str]]:
    """Return (normalized_text, applied_step_ids).

    The normalizer only canonicalizes surface forms that are documented below.
    It does not inject expected words or fuzzy-correct ASR homophones.
    """

    applied = ["nfkc"]
    text = unicodedata.normalize("NFKC", raw_text or "")
    if opencc_converter is not None:
        text = opencc_converter.convert(text)
        applied.append("opencc_t2s")
    text = text.lower()
    applied.append("lowercase")

    # Drop thousands separators so 1,200 becomes 1200 before punctuation cleanup.
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    # Keep a dot only when it sits between two digits (a decimal point).
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    # Punctuation/symbols become separators; letters, digits and CJK remain.
    text = re.sub(r"[^\w\s.]|_", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    applied.append("punctuation_to_spaces")

    text = _ZH_NUMBER_RUN_RE.sub(lambda m: _zh_units_to_number(m.group(0)), text)
    applied.append("zh_number_words")
    text = _convert_en_number_words(text)
    applied.append("en_number_words")
    text = re.sub(r"\s+", " ", text).strip()
    applied.append("collapse_whitespace")
    return text, applied


def compact_text(normalized_text: str) -> str:
    return re.sub(r"\s+", "", normalized_text)


def numeric_tokens(normalized_text: str) -> list[str]:
    return re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", normalized_text)


def _num_equal(left: Any, right: Any) -> bool:
    try:
        return Decimal(str(left)) == Decimal(str(right))
    except (InvalidOperation, ValueError):
        return str(left) == str(right)


def _number_status(expected: str, observed: str | None) -> str:
    if observed is None:
        return "missing"
    if observed == expected:
        return "match"
    if observed.lstrip("0") == expected.lstrip("0"):
        return "leading_zero_mismatch"
    return "mismatch"


def _normalize_side(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in ("l", "left", "左"):
        return "L"
    if value in ("r", "right", "右"):
        return "R"
    return None


NORMALIZATION_RULES = [
    {
        "id": "nfkc",
        "rule": "Unicode NFKC：统一全角/半角数字、字母与标点。",
    },
    {
        "id": "opencc_t2s",
        "rule": "OpenCC t2s（如 venv 中有 opencc-python-reimplemented 0.1.7）把繁体中文转为简体；仅在安装时执行，并在运行元数据中记录。",
    },
    {
        "id": "lowercase",
        "rule": "英文转小写；大小写不参与字段比较。",
    },
    {
        "id": "punctuation_to_spaces",
        "rule": "标点转空格；千位逗号删除；小数点保留；原文 raw text 不修改。",
    },
    {
        "id": "zh_number_words",
        "rule": "按空管读法把中文数字字词归一成阿拉伯数字串：洞/零/〇→0、幺/一→1、两/二→2、拐/七→7 等；无十百千万时逐位拼接并保留前导零（洞幺拐→017，幺两洞洞→1200）；有十百千万时按中文数词求值（三千米→3000米，一千二百米→1200米）；点作小数点（幺幺八点幺→118.1）。",
    },
    {
        "id": "en_number_words",
        "rule": "英文数字词归一：zero/oh→0、one→1 … nine/niner→9；连续的纯数字词逐位拼接并保留前导零（Zero Niner→09，Zero One Seven→017，One Two Three Four→1234）；含 ten…ninety/hundred/thousand/million 的数字短语按英文数词求值（three thousand→3000）；decimal/point/dot 在数字短语中作小数点（One One Eight Decimal One→118.1）。holding point 等普通词组中的 point 不作小数点。",
    },
    {
        "id": "leading_zero_comparison",
        "rule": "数字比较先看逐位字符串是否相等；若仅前导零不同（017 vs 17、09 vs 9）单独报 *_leading_zero_mismatch，不误报为任意数字错误；前导零不补全。",
    },
    {
        "id": "no_expected_text_injection",
        "rule": "不使用期望文本、期望呼号、期望跑道号或 hotwords 作为转写提示；不从期望值补写缺失内容；不做模糊编辑距离纠错；不做 ASR 同音错字纠正（如 动→洞、久→九、酒→九、阻→左、跑刀→跑道 均按原样保留并触发人工复核）。",
    },
]

NORMALIZATION_NOT_PERFORMED = [
    "不把非规范同音字（动/久/酒/阻/跑刀 等）改成期望用字；这些更可能是 ASR 误识别，必须由人工听辨判断。",
    "不把 nine 与 niner 的发音选择分开判错：两者都归一为数字 9；本筛查不判断 TTS 是否读了 Niner 而非 Nine。",
    "不把 to/too/for/ate 等英语同音词当作数字 2/4；仅识别规范的数字词。",
    "不做语义改写或语序重排；字段抽取依赖可识别的关键词/单位（如 跑道/Runway、塔台/Tower、米/feet）。",
    "不判断语气、停顿、发音清晰度、音质或说话人相似度；未使用 token 置信度，因为当前 mlx-audio STT 高层输出未暴露 avg_logprob。",
]

EXTRACTION_TOLERANCES = [
    "跑道号与左右标记之间允许最多 2 个短 ASR 插入词/字（例如 `09A left`、`09 or left`、`zero nine the left`、`09R right`）；这些插入词记录在 `observed.runway.mentions[].intervening_tokens`，不单独报警，但仍保留原始转写供回听核对。",
    "同一次跑道提及附近若同时出现左和右（如 `09R left`），保留首个左右作为主比较字段并报 `runway_side_conflict`；这通常提示明显异常或 ASR 冲突，需人工复核。",
    "中文“跑道”与数字之间若出现未归一化的字（如“跑道动九”中的“动”），仍按可识别数字解析，但记录 `prefix_tokens` 并报 `runway_number_prefix_unparsed`；不猜测“动=0”。",
    "呼号数字在整个归一化转写中查找逐位数字串与前导零等价串；不要求紧邻航司名后，也不从期望补零；因为本盲听包的 6 个样句中呼号数字与其他数字字段不冲突，这一简化在本批数据上可核对（observed.callsign.integer_runs 已保留）。",
]


FLAG_DEFINITIONS = {
    "missing_callsign": "呼号航司名和呼号数字都未检出。",
    "callsign_airline_mismatch": "呼号数字有检出，但期望航司名未检出。",
    "callsign_number_mismatch": "航司名有检出，但期望呼号数字串（逐位）未检出。",
    "callsign_leading_zero_mismatch": "呼号数字数值部分相同，但前导零与期望不一致（例如期望 017、转写为 17）。",
    "missing_runway": "未检出跑道号及左右后缀（无 Runway/跑道 上下文，也无数字+左右回退匹配）。",
    "missing_runway_number": "找到跑道上下文，但没有可比较的跑道号。",
    "runway_number_mismatch": "跑道号数值/数字与期望不一致。",
    "runway_leading_zero_mismatch": "跑道号仅前导零不同（例如期望 09、转写为 9）。",
    "missing_runway_side": "跑道号出现，但未检出左/右后缀。",
    "runway_side_mismatch": "跑道左右后缀与期望相反。",
    "runway_side_conflict": "同一次跑道提及附近同时出现左与右（如 09R left）；需人工核对。",
    "runway_number_prefix_unparsed": "跑道关键词和数字之间夹有未归一化的字/词（如“跑道动九”里的“动”）；不猜测其含义，按可识别数字比较并提示人工核对。",
    "runway_keyword_missing": "未发现 Runway/跑道 后紧跟数字的标准形态，改用“数字+左右”回退匹配；可能关键词被误识别、漏说或语序异常。",
    "multiple_runway_mentions": "归一化转写中出现多个不同的跑道“号+侧”组合；需人工核对。",
    "missing_frequency": "未检出期望频率。",
    "frequency_mismatch": "检出小数形式的频率，但数值与期望不一致。",
    "frequency_decimal_mismatch": "检出的数字串与期望频率数字相同，但小数点缺失或位置不同（例如 1181 / 11.81 vs 118.1）。",
    "missing_frequency_station": "期望频率有指定台站（如 塔台/Tower），但转写中未检出。",
    "missing_altitude": "未检出期望高度值。",
    "altitude_mismatch": "检出高度候选，但数值与期望不一致。",
    "altitude_unit_missing": "高度数值出现，但未检出单位（如 米/feet）。",
    "altitude_unit_mismatch": "高度数值出现，但单位类别与期望不一致（m / ft / FL）。",
    "missing_hold_intent": "期望“外等待 / hold short”意图，但转写中未检出。",
    "unexpected_hold_intent": "期望没有等待意图，但转写中检出“外等待 / hold short”。",
    "asr_failed": "该条 ASR 调用失败，未产生可比较转写；不是内容报警，必须人工听。",
}


def _flag_explanation(flag: str) -> str:
    if flag in FLAG_DEFINITIONS:
        return FLAG_DEFINITIONS[flag]
    if flag.startswith("missing_action:"):
        return f"未检出期望动作短语：{flag.split(':', 1)[1]}。"
    return "未登记的筛查 flag。"


def _append_check(
    checks: list[dict[str, Any]],
    flags: list[str],
    field: str,
    status: str,
    expected: Any,
    observed: Any,
    flag_list: Iterable[str] = (),
    note: str | None = None,
) -> None:
    item: dict[str, Any] = {
        "field": field,
        "status": status,
        "expected": expected,
        "observed": observed,
    }
    item_flags = list(flag_list)
    if item_flags:
        item["flags"] = item_flags
        flags.extend(item_flags)
    if note:
        item["note"] = note
    checks.append(item)


# ---------------------------------------------------------------------------
# Field extraction and rule-based comparison
# ---------------------------------------------------------------------------


def _extract_runway_mentions(text: str) -> list[dict[str, Any]]:
    """Extract runway mentions with a small, audited tolerance for ASR noise.

    The runway number and its side may be separated by up to two short ASR
    fillers (e.g. "09A left", "09 or left", "09R right", "zero nine the left").
    Those fillers are recorded in ``intervening_tokens``; they are not a field
    mismatch by themselves.  A conflicting R/L in the same mention is recorded
    separately and flagged.  A Chinese numeral homophone before the digit (e.g.
    "动九" in "跑道动九") is kept as a prefix and flagged, not guessed.
    """

    mentions: list[dict[str, Any]] = []
    token_re = re.compile(r"[a-z]+|\d+(?:\.\d+)?|[\u4e00-\u9fff]+")

    # English: runway + (up to 3 look-ahead tokens) -> first 1-3 digit number,
    # then a side token among the next three tokens.
    for match in re.finditer(r"\brunway\b", text, flags=re.I):
        tail_tokens = token_re.findall(text[match.end() :])[:7]
        num_idx = next(
            (
                i
                for i, token in enumerate(tail_tokens[:4])
                if re.fullmatch(r"\d{1,3}", token)
            ),
            None,
        )
        if num_idx is None:
            continue
        number = tail_tokens[num_idx]
        num_token = tail_tokens[num_idx + 1 : num_idx + 5]
        all_sides: list[str] = []
        side = None
        side_text = None
        side_index = None
        for i, token in enumerate(num_token[:4]):
            if re.fullmatch(r"\d+(?:\.\d+)?", token) and i > 0:
                break
            side_norm = _normalize_side(token) if token.lower() in ("left", "right", "l", "r") else None
            if side_norm:
                all_sides.append(side_norm)
                if side is None:
                    side = side_norm
                    side_text = token
                    side_index = i
        intervening = num_token[:side_index] if side_index is not None else []
        used_len = num_idx + 1 + (side_index + 1 if side_index is not None else 0)
        mentions.append(
            {
                "number": number,
                "side": side,
                "side_text": side_text,
                "side_conflict": len(set(all_sides)) > 1,
                "all_sides": all_sides,
                "keyword_present": True,
                "prefix_tokens": tail_tokens[:num_idx],
                "intervening_tokens": intervening,
                "match_text": " ".join(["runway"] + tail_tokens[:used_len]),
            }
        )

    # Chinese: 跑道 + optional short noise (e.g. 动) + 1-3 digit number + optional side.
    for match in re.finditer(r"跑道", text):
        tail_tokens = token_re.findall(text[match.end() :])[:7]
        num_idx = next(
            (
                i
                for i, token in enumerate(tail_tokens[:4])
                if re.fullmatch(r"\d{1,3}", token)
            ),
            None,
        )
        if num_idx is None:
            continue
        number = tail_tokens[num_idx]
        num_token = tail_tokens[num_idx + 1 : num_idx + 5]
        all_sides: list[str] = []
        side = None
        side_text = None
        side_index = None
        for i, token in enumerate(num_token[:4]):
            if re.fullmatch(r"\d+(?:\.\d+)?", token) and i > 0:
                break
            side_norm = _normalize_side(token[0]) if token and token[0] in "左右" else None
            if side_norm:
                all_sides.append(side_norm)
                if side is None:
                    side = side_norm
                    side_text = token[0]
                    side_index = i
        intervening = num_token[:side_index] if side_index is not None else []
        used_len = num_idx + 1 + (side_index + 1 if side_index is not None else 0)
        mentions.append(
            {
                "number": number,
                "side": side,
                "side_text": side_text,
                "side_conflict": len(set(all_sides)) > 1,
                "all_sides": all_sides,
                "keyword_present": True,
                "prefix_tokens": tail_tokens[:num_idx],
                "intervening_tokens": intervening,
                "match_text": "".join(["跑道"] + tail_tokens[:used_len]),
            }
        )
    return mentions


def _fallback_runway_mentions(text: str) -> list[dict[str, Any]]:
    """Find number+side without the runway keyword (keeps a keyword flag)."""

    mentions: list[dict[str, Any]] = []
    for match in re.finditer(
        r"(?<![\d.])(\d{1,3})(?:\s+(?!(?:left|right|l|r)\b)[a-z0-9]+){0,2}\s+(left|right|l|r)\b",
        text,
        flags=re.I,
    ):
        side_raw = match.group(2)
        mentions.append(
            {
                "number": match.group(1),
                "side": _normalize_side(side_raw),
                "side_text": side_raw,
                "side_conflict": False,
                "all_sides": [_normalize_side(side_raw)] if _normalize_side(side_raw) else [],
                "keyword_present": False,
                "prefix_tokens": [],
                "intervening_tokens": [],
                "match_text": match.group(0),
            }
        )
    for match in re.finditer(r"(?<![\d.])(\d{1,3})\s*(左|右)", text):
        side_raw = match.group(2)
        mentions.append(
            {
                "number": match.group(1),
                "side": _normalize_side(side_raw),
                "side_text": side_raw,
                "side_conflict": False,
                "all_sides": [_normalize_side(side_raw)] if _normalize_side(side_raw) else [],
                "keyword_present": False,
                "prefix_tokens": [],
                "intervening_tokens": [],
                "match_text": match.group(0),
            }
        )
    return mentions


def _runway_rank(expected_num: str, expected_side: str, mention: dict[str, Any]) -> tuple:
    num_status = _number_status(expected_num, mention["number"])
    num_rank = {
        "match": 3,
        "leading_zero_mismatch": 2,
        "mismatch": 1,
        "missing": 0,
    }[num_status]
    side = mention.get("side")
    side_rank = 3 if side == expected_side else (1 if side is None else 0)
    return (num_rank, side_rank, 1 if mention.get("keyword_present") else 0)


def compare_fields(
    norm_text: str,
    expected_entry: dict[str, Any],
    answers_doc: dict[str, Any],
) -> dict[str, Any]:
    """Compare one transcript against structured draft-answer fields.

    All observations come from ``norm_text``; expected values are used only on
    the comparison side and are never inserted into observations.
    """

    text = norm_text
    compact = compact_text(text)
    numeric = numeric_tokens(text)
    integer_runs = [t for t in numeric if "." not in t]
    decimal_runs = [t for t in numeric if "." in t]
    checks: list[dict[str, Any]] = []
    flags: list[str] = []

    sample_id = expected_entry["id"]
    language = expected_entry["lang"]
    callsign = expected_entry["callsign"]
    fields = expected_entry.get("fields", {})
    actions = expected_entry.get("action_sequence", [])

    # --- callsign: airline + number (leading-zero sensitive) ---------------
    exp_air = callsign["airline"]["spoken"]
    exp_num = callsign["number"]["display"]
    exp_air_compact = compact_text(normalize_transcript(exp_air)[0])
    air_found = bool(exp_air_compact) and exp_air_compact in compact

    matched_run = None
    num_status = "missing"
    exact = [r for r in integer_runs if r == exp_num]
    lz_runs = [
        r
        for r in integer_runs
        if r != exp_num and r.lstrip("0") == exp_num.lstrip("0")
    ]
    if exact:
        matched_run = exact[0]
        num_status = "match"
    elif lz_runs:
        matched_run = lz_runs[0]
        num_status = "leading_zero_mismatch"

    callsign_flags: list[str] = []
    if not air_found and num_status == "missing":
        callsign_flags = ["missing_callsign"]
    else:
        if not air_found:
            callsign_flags.append("callsign_airline_mismatch")
        if num_status == "missing":
            callsign_flags.append("callsign_number_mismatch")
        elif num_status == "leading_zero_mismatch":
            callsign_flags.append("callsign_leading_zero_mismatch")

    _append_check(
        checks,
        flags,
        "callsign.airline",
        "match" if air_found else "missing",
        exp_air,
        exp_air if air_found else None,
        callsign_flags if not air_found else [],
    )
    _append_check(
        checks,
        flags,
        "callsign.number",
        num_status,
        exp_num,
        matched_run,
        callsign_flags if not air_found or num_status != "match" else [],
        note="呼号数字按逐位字符串比较；前导零单独标记。" if num_status == "leading_zero_mismatch" else None,
    )

    # --- runway: number + side ---------------------------------------------
    runway = fields.get("runway")
    observed_runway: dict[str, Any] | None = None
    if runway:
        exp_rw_num = runway["number_display"]
        exp_rw_side = runway["side"]
        mentions = _extract_runway_mentions(text)
        used_fallback = False
        if not mentions:
            mentions = _fallback_runway_mentions(text)
            used_fallback = bool(mentions)
        observed_runway = {
            "expected": {
                "number": exp_rw_num,
                "side": exp_rw_side,
                "leading_zero": bool(runway.get("leading_zero")),
                "spoken": runway.get("spoken"),
            },
            "mentions": mentions,
        }
        if not mentions:
            _append_check(checks, flags, "runway.number", "missing", exp_rw_num, None, ["missing_runway"])
            _append_check(checks, flags, "runway.side", "missing", exp_rw_side, None, [])
        else:
            best = max(mentions, key=lambda m: _runway_rank(exp_rw_num, exp_rw_side, m))
            obs_rw_num = best.get("number")
            obs_rw_side = best.get("side")
            rw_num_status = _number_status(exp_rw_num, obs_rw_num)
            rw_side_status = (
                "missing"
                if obs_rw_side is None
                else ("match" if obs_rw_side == exp_rw_side else "mismatch")
            )
            rw_num_flags: list[str] = []
            rw_side_flags: list[str] = []
            if used_fallback and not best.get("keyword_present"):
                rw_num_flags.append("runway_keyword_missing")
            if best.get("prefix_tokens"):
                rw_num_flags.append("runway_number_prefix_unparsed")
            if rw_num_status == "missing":
                rw_num_flags.append("missing_runway_number")
            elif rw_num_status == "mismatch":
                rw_num_flags.append("runway_number_mismatch")
            elif rw_num_status == "leading_zero_mismatch":
                rw_num_flags.append("runway_leading_zero_mismatch")
            if rw_side_status == "missing":
                rw_side_flags.append("missing_runway_side")
            elif rw_side_status == "mismatch":
                rw_side_flags.append("runway_side_mismatch")
            if best.get("side_conflict"):
                rw_side_flags.append("runway_side_conflict")
            distinct_mentions = {
                (m.get("number"), m.get("side")) for m in mentions
            }
            if len(distinct_mentions) > 1:
                rw_num_flags.append("multiple_runway_mentions")
            _append_check(checks, flags, "runway.number", rw_num_status, exp_rw_num, obs_rw_num, rw_num_flags)
            _append_check(checks, flags, "runway.side", rw_side_status, exp_rw_side, obs_rw_side, rw_side_flags)
            observed_runway.update(
                {
                    "selected": {
                        "number": obs_rw_num,
                        "side": obs_rw_side,
                        "keyword_present": bool(best.get("keyword_present")),
                        "prefix_tokens": best.get("prefix_tokens", []),
                        "intervening_tokens": best.get("intervening_tokens", []),
                        "all_sides": best.get("all_sides", []),
                        "side_conflict": bool(best.get("side_conflict")),
                    },
                    "fallback_used": used_fallback,
                }
            )

    # --- frequency: value + station ----------------------------------------
    frequency = fields.get("frequency")
    observed_frequency: dict[str, Any] | None = None
    if frequency:
        exp_freq_display = str(frequency["display"])
        exp_freq_value = frequency.get("value", exp_freq_display)
        observed_frequency = {
            "expected": {
                "display": exp_freq_display,
                "value": exp_freq_value,
                "station": (frequency.get("station") or {}).get("spoken"),
                "unit_candidate": frequency.get("unit"),
                "unit_pending": frequency.get("unit_pending"),
            },
            "decimal_runs": decimal_runs,
            "integer_runs": integer_runs,
        }
        exact_decimals = [d for d in decimal_runs if _num_equal(d, exp_freq_value)]
        exp_digits = re.sub(r"\D", "", exp_freq_display)
        digit_equivalent = [d for d in decimal_runs if d.replace(".", "") == exp_digits]
        int_equivalent = [d for d in integer_runs if d == exp_digits]
        if exact_decimals:
            obs_freq = exact_decimals[0]
            status = "match"
            freq_flags: list[str] = []
        elif digit_equivalent:
            obs_freq = digit_equivalent[0]
            status = "decimal_mismatch"
            freq_flags = ["frequency_decimal_mismatch"]
        elif int_equivalent:
            obs_freq = int_equivalent[0]
            status = "decimal_missing"
            freq_flags = ["frequency_decimal_mismatch"]
        elif decimal_runs:
            obs_freq = decimal_runs[0]
            status = "mismatch"
            freq_flags = ["frequency_mismatch"]
        else:
            obs_freq = None
            status = "missing"
            freq_flags = ["missing_frequency"]
        _append_check(
            checks,
            flags,
            "frequency.value",
            status,
            exp_freq_display,
            obs_freq,
            freq_flags,
            note="按数值/数字串比较；118.1 与 118.10 视为同一数值。" if status == "match" else None,
        )
        observed_frequency["selected"] = obs_freq
        station = (frequency.get("station") or {}).get("spoken")
        if station:
            station_variants = {
                "塔台": ["塔台", "tower"],
                "tower": ["tower", "塔台"],
                "进近": ["进近", "approach"],
                "approach": ["approach", "进近"],
            }.get(station.lower(), [station])
            station_found = any(
                compact_text(normalize_transcript(v)[0]) in compact
                for v in station_variants
            )
            observed_frequency["station_found"] = station_found
            _append_check(
                checks,
                flags,
                "frequency.station",
                "match" if station_found else "missing",
                station,
                station if station_found else None,
                [] if station_found else ["missing_frequency_station"],
            )

    # --- altitude: numeric value + unit category ---------------------------
    altitude = fields.get("altitude")
    observed_altitude: dict[str, Any] | None = None
    if altitude:
        exp_alt_value = altitude.get("value")
        exp_alt_unit = {
            "m": "m",
            "ft": "ft",
            "FL": "FL",
        }.get(str(altitude.get("unit")), str(altitude.get("unit")))
        cands: list[dict[str, Any]] = []
        for match in re.finditer(
            r"(?<![\d.])(\d+(?:\.\d+)?)\s*(米|公尺|meters?|metres?|feet|foot|ft|m)(?![a-z])",
            text,
            flags=re.I,
        ):
            raw_unit = match.group(2).lower()
            if raw_unit in ("米", "公尺") or raw_unit.startswith(("meter", "metre")) or raw_unit == "m":
                unit = "m"
            else:
                unit = "ft"
            cands.append(
                {
                    "value": match.group(1),
                    "unit": unit,
                    "unit_raw": match.group(2),
                    "match_text": match.group(0),
                }
            )
        for match in re.finditer(
            r"\b(?:flight\s+level|fl)\s*(\d{1,3})\b", text, flags=re.I
        ):
            cands.append(
                {
                    "value": match.group(1),
                    "unit": "FL",
                    "unit_raw": "FL",
                    "match_text": match.group(0),
                }
            )
        observed_altitude = {
            "expected": {
                "display": altitude.get("display"),
                "value": exp_alt_value,
                "unit": exp_alt_unit,
                "spoken": altitude.get("spoken"),
                "pending": altitude.get("pending"),
            },
            "candidates": cands,
            "numeric_runs": numeric,
        }
        exact_alt = [
            c
            for c in cands
            if _num_equal(c["value"], exp_alt_value) and c["unit"] == exp_alt_unit
        ]
        same_value = [c for c in cands if _num_equal(c["value"], exp_alt_value)]
        bare_value = [t for t in numeric if _num_equal(t, exp_alt_value)]
        if exact_alt:
            obs_alt = exact_alt[0]
            alt_status = "match"
            alt_flags: list[str] = []
        elif same_value:
            obs_alt = same_value[0]
            alt_status = "unit_mismatch"
            alt_flags = ["altitude_unit_mismatch"]
        elif cands:
            obs_alt = cands[0]
            alt_status = "mismatch"
            alt_flags = ["altitude_mismatch"]
        elif bare_value:
            obs_alt = {"value": bare_value[0], "unit": None, "unit_raw": None}
            alt_status = "unit_missing"
            alt_flags = ["altitude_unit_missing"]
        else:
            obs_alt = None
            alt_status = "missing"
            alt_flags = ["missing_altitude"]
        observed_altitude["selected"] = obs_alt
        _append_check(
            checks,
            flags,
            "altitude",
            alt_status,
            f"{altitude.get('display')}（value={exp_alt_value}, unit={exp_alt_unit}）",
            obs_alt,
            alt_flags,
            note=(
                "参考字段仍为待定；本规则只比较归一化后的数值和单位，不判定“幺两洞洞米”等读法是否成立。"
                if altitude.get("pending")
                else None
            ),
        )

    # --- hold intent + expected action phrases ------------------------------
    hold_expected = any(
        a.get("type") in ("hold_short", "taxi_to_holding_point")
        or (a.get("params") or {}).get("hold_intent")
        for a in actions
    )
    hold_observed = ("外等待" in compact) or bool(
        re.search(r"\bhold\s+short\b", text, flags=re.I)
    ) or ("holdshort" in compact)
    observed_hold = {"expected": hold_expected, "detected": hold_observed}
    if hold_expected and not hold_observed:
        hold_status = "missing"
        hold_flags = ["missing_hold_intent"]
    elif not hold_expected and hold_observed:
        hold_status = "unexpected"
        hold_flags = ["unexpected_hold_intent"]
    else:
        hold_status = "match"
        hold_flags = []
    _append_check(
        checks,
        flags,
        "hold_intent",
        hold_status,
        "需检出 外等待 / hold short" if hold_expected else "不应出现 外等待 / hold short",
        hold_observed,
        hold_flags,
    )

    observed_actions: dict[str, bool] = {}

    def _detect_action(action_type: str) -> bool:
        if action_type == "hold_short":
            return hold_observed
        if action_type == "taxi_to_holding_point":
            taxi = ("滑行" in compact) or bool(re.search(r"\btaxi\b", text, flags=re.I))
            return taxi and hold_observed
        if action_type == "contact":
            return ("联系" in compact) or bool(re.search(r"\bcontact\b", text, flags=re.I))
        if action_type == "takeoff_clearance":
            return ("可以起飞" in compact) or bool(
                re.search(r"\bcleared\s+(?:for\s+)?take\s*off\b", text, flags=re.I)
            )
        if action_type == "landing_clearance":
            return ("可以落地" in compact) or bool(
                re.search(r"\bcleared\s+to\s+land\b", text, flags=re.I)
            )
        if action_type == "go_around":
            return ("复飞" in compact) or bool(
                re.search(r"\bgo\s+around\b", text, flags=re.I)
            )
        if action_type == "climb_and_maintain":
            return (
                ("爬升" in compact and "保持" in compact)
                or (bool(re.search(r"\bclimb\b", text, flags=re.I)) and bool(re.search(r"\bmaintain\b", text, flags=re.I)))
            )
        if action_type == "maintain_altitude":
            return ("保持高度" in compact) or (
                bool(re.search(r"\bmaintain\b", text, flags=re.I))
                and bool(re.search(r"\b(?:altitude|height|flight\s+level)\b", text, flags=re.I))
            )
        if action_type == "descend_and_maintain":
            return (
                ("下降" in compact and "保持" in compact)
                or (bool(re.search(r"\bdescend\b", text, flags=re.I)) and bool(re.search(r"\bmaintain\b", text, flags=re.I)))
            )
        if action_type == "turn":
            return (
                ("左转" in compact or "右转" in compact)
                or bool(re.search(r"\bturn\s+(?:left|right)\b", text, flags=re.I))
            )
        return False

    for action in actions:
        action_type = action["type"]
        detected = _detect_action(action_type)
        observed_actions[action_type] = detected
        _append_check(
            checks,
            flags,
            f"action.{action_type}",
            "match" if detected else "missing",
            action.get("spoken") or action.get("display") or action_type,
            {"detected": detected},
            [] if detected else [f"missing_action:{action_type}"],
            note="仅检查动作短语是否出现，不单独判定参数/顺序；参数由相应字段检查覆盖。",
        )

    # --- reference pending metadata ----------------------------------------
    pending_items = [
        {
            "field": item.get("field"),
            "item": item.get("item"),
            "status": item.get("status"),
        }
        for item in answers_doc.get("pending_items", [])
        if sample_id in item.get("ids", []) and item.get("status") == "pending"
    ]
    entry_pending_fields = [
        name
        for name, value in fields.items()
        if isinstance(value, dict) and value.get("pending")
    ]

    deduped_flags = list(dict.fromkeys(flags))
    expected_summary = {
        "text": expected_entry["text"],
        "subtitle": expected_entry.get("subtitle"),
        "language": language,
        "callsign": {
            "spoken": callsign["spoken"],
            "airline": exp_air,
            "number": exp_num,
            "leading_zero": bool(callsign["number"].get("leading_zero")),
        },
        "runway": (
            {
                "display": runway.get("display"),
                "number": runway.get("number_display"),
                "side": runway.get("side"),
                "spoken": runway.get("spoken"),
                "leading_zero": bool(runway.get("leading_zero")),
            }
            if runway
            else None
        ),
        "frequency": (
            {
                "display": frequency.get("display"),
                "value": frequency.get("value"),
                "station": (frequency.get("station") or {}).get("spoken"),
                "unit": frequency.get("unit"),
                "unit_pending": frequency.get("unit_pending"),
            }
            if frequency
            else None
        ),
        "altitude": (
            {
                "display": altitude.get("display"),
                "value": altitude.get("value"),
                "unit": altitude.get("unit"),
                "spoken": altitude.get("spoken"),
                "pending": altitude.get("pending"),
            }
            if altitude
            else None
        ),
        "actions": [
            {
                "order": a.get("order"),
                "type": a.get("type"),
                "spoken": a.get("spoken"),
                "hold_intent": bool((a.get("params") or {}).get("hold_intent")),
            }
            for a in actions
        ],
        "hold_intent": hold_expected,
    }
    observed = {
        "callsign": {
            "airline_found": air_found,
            "matched_number": matched_run,
            "integer_runs": integer_runs,
        },
        "runway": observed_runway,
        "frequency": observed_frequency,
        "altitude": observed_altitude,
        "hold_intent": observed_hold,
        "actions": observed_actions,
    }
    return {
        "expected": expected_summary,
        "observed": observed,
        "checks": checks,
        "flags": deduped_flags,
        "reference": {
            "answer_version": answers_doc.get("version"),
            "answer_status": answers_doc.get("status"),
            "answer_pending": bool(answers_doc.get("pending")),
            "entry_pending": bool(expected_entry.get("pending")),
            "entry_pending_fields": entry_pending_fields,
            "pending_items": pending_items,
        },
    }


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def _resolve(path_value: str | os.PathLike[str]) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(path)


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    if rate <= 0:
        raise ValueError(f"invalid WAV sample rate for {path}")
    return round(frames / rate, 4)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except Exception:
        return None


def _runtime_metadata() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mlx_audio": _version("mlx-audio"),
        "mlx": _version("mlx"),
        "numpy": _version("numpy"),
        "transformers": _version("transformers"),
        "tokenizers": _version("tokenizers"),
        "huggingface_hub": _version("huggingface-hub"),
        "opencc_python_reimplemented": _version("opencc-python-reimplemented"),
    }


def _load_answer_bundle(
    answer_key_path: Path, answers_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    answer_key = json.loads(answer_key_path.read_text(encoding="utf-8"))
    answers_doc = json.loads(answers_path.read_text(encoding="utf-8"))
    answers_by_id = {entry["id"]: entry for entry in answers_doc.get("entries", [])}
    if not answer_key.get("order"):
        raise ValueError("answer_key.json has no order list")
    meta = {
        "answer_key": {
            "path": _display_path(answer_key_path),
            "sha256": _sha256_file(answer_key_path),
            "title": answer_key.get("title"),
            "seed": answer_key.get("seed"),
        },
        "answers": {
            "path": _display_path(answers_path),
            "sha256": _sha256_file(answers_path),
            "version": answers_doc.get("version"),
            "status": answers_doc.get("status"),
            "frozen": answers_doc.get("frozen"),
            "pending": answers_doc.get("pending"),
            "notice": answers_doc.get("notice"),
        },
    }
    for blind in answer_key["order"]:
        sid = blind.get("sample_id")
        if sid not in answers_by_id:
            raise ValueError(f"sample_id {sid!r} from answer_key is missing in answers file")
        expected = answers_by_id[sid]
        if expected.get("lang") and blind.get("lang") and expected["lang"] != blind["lang"]:
            raise ValueError(f"language mismatch for {sid}: {expected['lang']} vs {blind['lang']}")
        if expected.get("text") and blind.get("text") and expected["text"] != blind["text"]:
            raise ValueError(f"text mismatch for {sid}")
    return answer_key, answers_doc, meta, answers_by_id


def _resolve_audio_path(
    entry: dict[str, Any], audio_root: Path, audio_variant: str
) -> tuple[Path, str]:
    rel = Path(entry["audio_file"])
    if audio_variant == "vhf":
        if rel.parts and rel.parts[0] == "audio":
            rel = Path("vhf") / Path(*rel.parts[1:])
        elif not rel.parts or rel.parts[0] != "vhf":
            rel = Path("vhf") / rel.name
    else:
        if not rel.parts or rel.parts[0] != "audio":
            rel = Path("audio") / rel.name
    return audio_root / rel, rel.as_posix()


def _select_model_metadata(
    model_path: Path,
    model_repo: str | None,
    model_revision: str | None,
) -> dict[str, Any]:
    preset = MODEL_PRESETS.get(model_path.name)
    model_kind = "unknown"
    config_path = model_path / "config.json"
    if config_path.exists():
        try:
            model_kind = str(json.loads(config_path.read_text(encoding="utf-8")).get("model_type", "unknown"))
        except Exception:
            model_kind = "unknown"
    repo = model_repo or (preset["repo"] if preset else model_path.name)
    revision = model_revision or (preset["revision"] if preset else "unknown")
    weights_file = preset["weights_file"] if preset else None
    if weights_file is None:
        candidates = sorted(model_path.glob("*.safetensors")) + sorted(model_path.glob("weights*.npz"))
        if not candidates:
            raise FileNotFoundError(f"no weights file found under {model_path}")
        weights_file = candidates[0].name
    weights_path = model_path / weights_file
    if not weights_path.exists():
        raise FileNotFoundError(f"model weights not found: {weights_path}")
    actual_size = weights_path.stat().st_size
    actual_sha = _sha256_file(weights_path)
    if preset and repo == preset["repo"] and revision == preset["revision"]:
        if actual_size != preset["weights_size_bytes"] or actual_sha != preset["weights_sha256"]:
            raise ValueError(
                f"model integrity mismatch for {weights_path}: got size={actual_size}, sha256={actual_sha}"
            )
    return {
        "repo": repo,
        "revision": revision,
        "model_type": model_kind,
        "revision_source": (
            "Pinned to the Hugging Face model API `sha` value (queried before download); "
            "the local weights were verified by byte size and SHA-256."
        ),
        "local_path": _display_path(model_path),
        "weights_file": weights_file,
        "weights_size_bytes": actual_size,
        "weights_sha256": actual_sha,
        "download_notes": preset.get("download_notes") if preset else None,
        "selection_notes": preset.get("selection_notes") if preset else None,
    }


def _trim_segments(segments: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for segment in segments or []:
        if not isinstance(segment, dict):
            continue
        result.append(
            {
                "start": segment.get("start"),
                "end": segment.get("end"),
                "text": segment.get("text"),
            }
        )
    return result


# ---------------------------------------------------------------------------
# ASR run
# ---------------------------------------------------------------------------


def transcribe_all(
    entries: list[dict[str, Any]],
    audio_root: Path,
    audio_variant: str,
    model_path: Path,
    model_meta: dict[str, Any],
    model_kind: str,
    initial_prompt_by_language: dict[str, str | None],
    temperature: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    from mlx_audio.stt.utils import load_model

    started = time.perf_counter()
    model = load_model(str(model_path))
    model_load_sec = round(time.perf_counter() - started, 3)

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for entry in entries:
        aid = entry["anonymous_id"]
        audio_path, audio_rel = _resolve_audio_path(entry, audio_root, audio_variant)
        lang_hint = entry["lang"]
        language = lang_hint.split("-", 1)[0].lower()
        base: dict[str, Any] = {
            "anonymous_id": aid,
            "sample_id": entry["sample_id"],
            "config_id": entry["config_id"],
            "model_id": entry.get("model_id"),
            "model_revision": entry.get("model_revision"),
            "voice": entry.get("voice"),
            "lang_hint": lang_hint,
            "language_requested": language,
        }
        prompt = initial_prompt_by_language.get(language) if model_kind == "whisper" else None
        try:
            if not audio_path.exists():
                raise FileNotFoundError(f"audio not found: {audio_path}")
            duration = _wav_duration(audio_path)
            if model_kind == "whisper":
                kwargs: dict[str, Any] = {
                    "language": language,
                    "task": "transcribe",
                    "temperature": temperature,
                    "return_timestamps": True,
                }
                if prompt:
                    kwargs["initial_prompt"] = prompt
            elif model_kind == "qwen3_asr":
                # Qwen3-ASR uses its own chat prompt and language mapping; no
                # text prompt/hotwords are supplied for this screening.
                kwargs = {"language": language, "temperature": temperature}
            else:
                kwargs = {"language": language, "temperature": temperature}
            t0 = time.perf_counter()
            output = model.generate(str(audio_path), **kwargs)
            elapsed = round(time.perf_counter() - t0, 3)
            text = getattr(output, "text", None)
            if text is None and isinstance(output, dict):
                text = output.get("text")
            if not isinstance(text, str):
                raise TypeError(f"unexpected ASR output type: {type(output).__name__}")
            segments = _trim_segments(getattr(output, "segments", None))
            language_reported = getattr(output, "language", None)
            row = dict(base)
            row.update(
                {
                    "status": "ok",
                    "text": text,
                    "text_stripped": text.strip(),
                    "language": language_reported,
                    "language_reported": language_reported,
                    "audio_file": audio_rel,
                    "audio_path": _display_path(audio_path),
                    "audio_duration_sec": duration,
                    "elapsed_sec": elapsed,
                    "segments": segments,
                    "model": model_meta["repo"],
                    "revision": model_meta["revision"],
                    "initial_prompt": prompt,
                }
            )
            rows.append(row)
            print(
                f"[asr] {aid} {entry['sample_id']} {entry['config_id']} "
                f"{duration:.2f}s audio -> {elapsed:.2f}s | {text.strip()!r}",
                flush=True,
            )
        except Exception as exc:  # leave evidence; never invent a transcript
            error_text = f"{type(exc).__name__}: {exc}"
            row = dict(base)
            row.update(
                {
                    "status": "error",
                    "text": None,
                    "text_stripped": None,
                    "language": None,
                    "language_reported": None,
                    "audio_file": audio_rel,
                    "audio_path": _display_path(audio_path),
                    "audio_duration_sec": None,
                    "elapsed_sec": None,
                    "segments": [],
                    "model": model_meta["repo"],
                    "revision": model_meta["revision"],
                    "initial_prompt": prompt,
                    "error": error_text,
                }
            )
            rows.append(row)
            failures.append(
                {
                    "anonymous_id": aid,
                    "sample_id": entry["sample_id"],
                    "error": error_text,
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"[asr:error] {aid} {error_text}", file=sys.stderr, flush=True)
    return rows, failures, model_load_sec


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _code_flags(flags: list[str]) -> str:
    if not flags:
        return "—"
    return " ".join(f"`{flag}`" for flag in flags)


def _format_check_observed(value: Any) -> str:
    if value is None:
        return "（未检出）"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _config_short(config_id: str) -> str:
    return CONFIG_SHORT.get(config_id, config_id)


def _pending_field_labels(row: dict[str, Any]) -> str:
    ref = row.get("reference", {})
    labels = []
    for item in ref.get("pending_items", []):
        field = item.get("field")
        if field and field != "*":
            labels.append(str(field))
    if "*" in labels:
        labels = ["*"] + [x for x in labels if x != "*"]
    labels = list(dict.fromkeys(labels))
    if not labels and ref.get("entry_pending"):
        labels = ["entry_pending"]
    return ", ".join(labels) if labels else "—"


def _human_review_todo(row: dict[str, Any]) -> str:
    todo = "回听原音频并人工记录实际可听内容；核对 ASR 是否误识别/漏识别、参考字段是否待定；不要以本 flag 直接判定 TTS 错读。"
    if row.get("flags"):
        return f"优先：{todo}"
    return f"常规：{todo} ASR 未报警也不能视为通过。"


def _write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "anonymous_id",
        "sample_id",
        "config_id",
        "voice",
        "language",
        "flags",
        "asr_status",
        "asr_text",
        "expected_text",
        "expected_subtitle",
        "reference_pending",
        "pending_fields",
        "manual_review_required",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "anonymous_id": row["anonymous_id"],
                    "sample_id": row["sample_id"],
                    "config_id": row["config_id"],
                    "voice": row.get("voice", ""),
                    "language": row["lang_hint"],
                    "flags": " ".join(row["flags"]),
                    "asr_status": row.get("asr_status", ""),
                    "asr_text": row.get("asr_text", ""),
                    "expected_text": row["expected"]["text"],
                    "expected_subtitle": row["expected"].get("subtitle", ""),
                    "reference_pending": (
                        "yes" if row["reference"].get("answer_pending") else "no"
                    ),
                    "pending_fields": _pending_field_labels(row),
                    "manual_review_required": "yes",
                }
            )


def _write_review_queue_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "priority",
        "anonymous_id",
        "sample_id",
        "config_id",
        "voice",
        "language",
        "audio_file",
        "asr_flags",
        "asr_text",
        "expected_text",
        "expected_subtitle",
        "pending_fields",
        "review_status",
        "manual_verdict",
        "review_notes",
        "reviewer",
        "review_date",
    ]
    ordered = sorted(rows, key=lambda r: (0 if r["flags"] else 1, r["anonymous_id"]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in ordered:
            writer.writerow(
                {
                    "priority": "flagged_by_asr" if row["flags"] else "routine_no_asr_alarm",
                    "anonymous_id": row["anonymous_id"],
                    "sample_id": row["sample_id"],
                    "config_id": row["config_id"],
                    "voice": row.get("voice", ""),
                    "language": row["lang_hint"],
                    "audio_file": row.get("audio_file", ""),
                    "asr_flags": " ".join(row["flags"]),
                    "asr_text": row.get("asr_text", ""),
                    "expected_text": row["expected"]["text"],
                    "expected_subtitle": row["expected"].get("subtitle", ""),
                    "pending_fields": _pending_field_labels(row),
                    "review_status": "",
                    "manual_verdict": "",
                    "review_notes": "",
                    "reviewer": "",
                    "review_date": "",
                }
            )


def build_readme(
    transcripts_payload: dict[str, Any],
    comparison_payload: dict[str, Any],
    *,
    audio_variant: str,
    out_dir: Path,
) -> str:
    asr = comparison_payload["asr"]
    summary = comparison_payload["summary"]
    rows = comparison_payload["rows"]
    flagged = [r for r in rows if r["flags"]]
    clean = [r for r in rows if not r["flags"]]
    model = asr["model"]
    runtime = asr["runtime"]
    flags_count = summary["flag_counts"]
    variant_label = "干声（dry）" if audio_variant == "dry" else "VHF 副本（vhf）"

    lines: list[str] = []
    lines.append(f"# 离线 ASR 报警筛查报告：{variant_label}")
    lines.append("")
    lines.append(f"> **边界声明：** {DISCLAIMER}")
    lines.append("")
    lines.append(
        "> 本文件是计时结束后的筛查记录，不是听辨记录，不是通过/失败判定。"
        "**未做人工听辨，不得判定通过；所有样本结论一律待人工复核。** "
        "ASR 未报警只表示该模型的转写在当前规则下没有触发明显字段不一致；"
        "ASR 报警也可能是识别错误、归一化覆盖不足，或参考字段尚未冻结。"
    )
    lines.append("")
    lines.append("## 快照")
    lines.append("")
    source = comparison_payload["source"]
    audio_location = (
        f"{source['audio_root']}/vhf"
        if source["audio_variant"] == "vhf"
        else f"{source['audio_root']}/audio"
    )
    lines.append(f"- 音频：`{source['audio_variant']}`，`{audio_location}`，共 {summary['total']} 条。")
    lines.append(f"- ASR 已完成：{summary['transcribed']} / {summary['total']} 条；失败：{summary['asr_failed']} 条。")
    lines.append(
        f"- **ASR 触发至少一个 flag：{summary['rows_with_flags']} 条**；"
        f"ASR 未报警：{summary['rows_without_flags']} 条（**未报警 ≠ 正确，仍待人工听辨**）。"
    )
    if flags_count:
        lines.append("- Flag 计数：" + "；".join(f"`{k}` × {v}" for k, v in flags_count.items()) + "。")
    lines.append("- 对应答案状态：`Resources/answers.v1.json` 顶层 `pending=true`，`frozen=false`（待审校初稿）；逐条 pending 字段见下方样本与 JSON。")
    lines.append("- 输出文件：`transcripts.json`（全部原始转写与运行元数据）、`field_comparison.json`（逐字段比对与 flags）、`field_comparison.csv`、`human_review_queue.csv`（人工复核表，全部样本，flag 优先）。")
    if audio_variant == "dry" and (out_dir / "vhf" / "README.md").exists():
        lines.append("- VHF 副本另有独立筛查报告：`vhf/README.md`（与干声分开计数，不混入本报告）。")
    lines.append("")
    lines.append("## 模型、环境与下载")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 模型 repo | `{model['repo']}` |")
    lines.append(f"| revision（HF API sha 固定） | `{model['revision']}` |")
    lines.append(f"| 模型类型 / 后端 | `{asr['decode'].get('model_type', model.get('model_type', 'unknown'))}` / {asr.get('backend', 'mlx-audio STT')} |")
    lines.append(f"| 本地路径 | `{model['local_path']}` |")
    lines.append(f"| 权重文件 / 字节数 | `{model['weights_file']}` / {model['weights_size_bytes']:,} bytes |")
    lines.append(f"| 权重 SHA-256（已校验） | `{model['weights_sha256']}` |")
    lines.append(f"| 推理后端 | mlx-audio `{runtime.get('mlx_audio')}`；MLX `{runtime.get('mlx')}`；Python `{runtime.get('python')}`；numpy `{runtime.get('numpy')}` |")
    lines.append(f"| OpenCC（繁体→简体） | `{runtime.get('opencc_python_reimplemented')}`（若未安装，运行元数据会标为 null） |")
    lines.append(f"| 生成时间（UTC） | `{transcripts_payload.get('generated_at_utc')}` |")
    lines.append("")
    if model.get("selection_notes"):
        lines.append(f"**模型选择说明：** {model['selection_notes']}")
        lines.append("")
    if model.get("download_notes"):
        lines.append(f"**下载说明：** {model['download_notes']}")
        lines.append("")
    decode_meta = asr.get("decode", {})
    if decode_meta.get("model_type") == "whisper":
        decode_text = (
            "解码设置：`task=transcribe`、`temperature=0.0`、`return_timestamps=true`、"
            "`condition_on_previous_text` 使用库默认值；`language` 由 answer_key 的 `lang` 指定"
            "（`en-US→en`、`zh-CN→zh`），不是自动语言检测。中文使用通用简体提示（不包含期望文本/"
            "呼号/跑道/数字），英文无提示；原始输出保存在 `transcripts.json`，其中记录每条实际 "
            "`initial_prompt` 与耗时。"
        )
    elif decode_meta.get("model_type") == "qwen3_asr":
        decode_text = (
            "解码设置：`temperature=0.0`，`language` 由 answer_key 的 `lang` 指定"
            "（`en-US→en`、`zh-CN→zh`），不是自动语言检测；不使用文本 prompt、system prompt 或 hotwords，"
            "其余 `max_tokens`/分块参数使用库默认值。原始模型输出的 text、segments、language、耗时与"
            "每条语言输入均保存在 `transcripts.json`。"
        )
    else:
        decode_text = (
            "解码设置：`temperature=0.0`，`language` 由 answer_key 的 `lang` 指定；"
            "未使用期望文本作为提示。原始输出与运行元数据见 `transcripts.json`。"
        )
    lines.append(decode_text)
    lines.append("")
    lines.append("## 复跑命令")
    lines.append("")
    lines.append("在仓库根目录执行（需使用 `.local/mlx/venv`）：")
    lines.append("")
    lines.append("```bash")
    if audio_variant == "dry":
        lines.append(".local/mlx/venv/bin/python tools/review/asr_screen.py")
    else:
        lines.append(
            ".local/mlx/venv/bin/python tools/review/asr_screen.py \\\n"
            "  --audio-variant vhf --out-dir results/review/asr/vhf"
        )
    lines.append("```")
    lines.append("")
    lines.append(
        "只复算比对、不重跑 ASR（用于审阅规则）："
        f"`--reuse-transcripts {_display_path(out_dir / 'transcripts.json')}`；"
        "脚本只从本地模型权重调用 `mlx_audio.stt.utils.load_model` 后的 `model.generate`，不访问期望文本作为提示。"
        "若需追溯单一文件的原始命令，可用 `mlx_audio.stt.generate --model ... --audio ... --output-path ... --format json --language en|zh`；本报告由脚本一次性加载模型后逐条运行同一后端。"
    )
    lines.append("")
    lines.append("## 归一化与比对规则")
    lines.append("")
    lines.append("归一化只作用于**转写**（`raw_text` 原样保存在 `transcripts.json`）；期望值来自 `Resources/answers.v1.json` 的字段，只用于比对，不写回转写。")
    lines.append("")
    lines.append("| 规则 | 说明 |")
    lines.append("| --- | --- |")
    for rule in NORMALIZATION_RULES:
        lines.append(f"| `{rule['id']}` | {_md_escape(rule['rule'])} |")
    lines.append("")
    lines.append("**未做的归一化/不做的推断：**")
    lines.append("")
    for item in NORMALIZATION_NOT_PERFORMED:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("**字段抽取的容错边界（显式记录，避免被误读为“补全”）：**")
    lines.append("")
    for item in EXTRACTION_TOLERANCES:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("**Flag 含义：**")
    lines.append("")
    lines.append("| flag | 含义 |")
    lines.append("| --- | --- |")
    flag_names = list(flags_count.keys())
    for flag in flag_names:
        lines.append(f"| `{flag}` | {_md_escape(_flag_explanation(flag))} |")
    if "missing_action:<type>" not in flags_count:
        lines.append("| `missing_action:<type>` | 未检出期望动作短语（`takeoff_clearance`、`go_around`、`climb_and_maintain`、`contact` 等）。 |")
    lines.append("")
    lines.append(
        "检查覆盖：呼号（航司名+数字，含前导零）、跑道（号+左右+前导零，标准 `Runway/跑道` 上下文，缺失时用数字+左右回退并标 `runway_keyword_missing`）、频率（数值/小数点+台站）、高度（数值+单位类别；含待定读法只比较数值/单位）、等待意图（`外等待`/`hold short`）与期望动作短语是否存在。"
        "**不做**数字读法的发音判断（如 nine/niner）、语气/停顿/音质判断；高层 mlx-audio STT 输出不含 avg_logprob，故**没有置信度 flag**。"
    )
    lines.append("")
    lines.append("## 全部样本（先看 flags）")
    lines.append("")
    lines.append("| ID | 样句 | 配置 | 语言 | 参考 pending | flags | 原始 ASR 转写 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        raw = row.get("asr_text") or "（ASR 失败，无转写）"
        lines.append(
            f"| {row['anonymous_id']} | {row['sample_id']} | {_config_short(row['config_id'])} | {row['lang_hint']} | {_pending_field_labels(row)} | {_code_flags(row['flags'])} | {_md_escape(raw)} |"
        )
    lines.append("")
    lines.append("配置简称：`MLX Python Vivian` = `mlx-python-vivian-customvoice-8bit`；`MLX Python Ryan` = `mlx-python-ryan-customvoice-8bit`；`MLX Swift Vivian` = `mlx-swift-06b-vivian-whole`；`CoreML Vivian` = `coreml-06b-vivian-all-whole`。完整值见 JSON/CSV。")
    lines.append("")
    lines.append("## 按样句聚合（只显示模式，不判定）")
    lines.append("")
    lines.append("| 样句 | flags 条数 / 该句总条数 | 触发 flag 的 ID | 该句的 flag 计数 |")
    lines.append("| --- | --- | --- | --- |")
    seen_samples: list[str] = []
    for row in rows:
        if row["sample_id"] not in seen_samples:
            seen_samples.append(row["sample_id"])
    for sample_id in seen_samples:
        sample_rows = [r for r in rows if r["sample_id"] == sample_id]
        flagged_ids = [r["anonymous_id"] for r in sample_rows if r["flags"]]
        sample_flag_counter = Counter(
            flag for r in sample_rows for flag in r["flags"]
        )
        flag_brief = "；".join(
            f"`{flag}`×{count}"
            for flag, count in sorted(
                sample_flag_counter.items(), key=lambda kv: (-kv[1], kv[0])
            )
        ) or "—"
        lines.append(
            f"| {sample_id} | {len(flagged_ids)} / {len(sample_rows)} | {', '.join(flagged_ids) or '—'} | {flag_brief} |"
        )
    lines.append("")
    lines.append(
        "**读法提醒：** 同一句在多个配置重复触发同类 flag 时，可能是 ASR 对同音字/数字读法（如 洞→动、幺→妖、复飞→腹飞）的转写偏差，也可能是多个配置共用同一 TTS 模型造成的系统性现象；仅凭本表不能区分，必须回听对应混合后音频。"
    )
    lines.append("")
    lines.append("## 异常清单（ASR 报警，仅作为人工复核线索）")
    lines.append("")
    if not flagged:
        lines.append("本次 ASR 规则未触发任何 flag。**这绝不等于正确或通过**；仍必须逐条人工听辨（ASR 可能误识别或漏掉内容）。")
        lines.append("")
    else:
        lines.append(
            f"共 {len(flagged)} 条。每条的原始转写、期望草稿字段与失败检查如下。"
            "**报警 ≠ TTS 错读**：必须回听原音频，先排除 ASR 误识别/漏识别与归一化规则边界。"
        )
        lines.append("")
        for row in flagged:
            lines.append(f"### {row['anonymous_id']} · {row['sample_id']} · {_config_short(row['config_id'])}")
            lines.append("")
            lines.append(f"- **flags：** {_code_flags(row['flags'])}")
            lines.append(f"- **ASR 原始转写：** {row.get('asr_text') or '（ASR 失败）'}")
            lines.append(f"- **归一化转写：** `{row.get('normalized_text') or ''}`")
            lines.append(f"- **期望原文（草稿答案）：** `{row['expected']['text']}`")
            lines.append(f"- **期望要点（草稿答案字幕）：** `{row['expected'].get('subtitle')}`")
            if row.get("audio_duration_sec") is not None:
                lines.append(f"- **音频 / 耗时：** {row['audio_duration_sec']:.4f} s / {row.get('elapsed_sec')} s")
            lines.append(f"- **参考 pending：** {_pending_field_labels(row)}")
            lines.append("- **未通过或带 flag 的检查：**")
            failing = [
                c
                for c in row.get("checks", [])
                if c["status"] != "match" or c.get("flags")
            ]
            if failing:
                for check in failing:
                    flag_note = ""
                    if check.get("flags"):
                        flag_note = " [" + ", ".join(f"`{f}`" for f in check["flags"]) + "]"
                    lines.append(
                        f"  - `{check['field']}`：{check['status']}；期望 `{_md_escape(check['expected'])}` → 观察 `{_md_escape(_format_check_observed(check['observed']))}`{flag_note}"
                    )
            else:
                lines.append("  - （无；说明：该条可能是 ASR 失败或仅有非字段级 flag。）")
            lines.append("- **人工复核待办：** " + _human_review_todo(row))
            lines.append("")
    lines.append("## ASR 未报警的样本（仍然不是通过）")
    lines.append("")
    if clean:
        lines.append("| ID | 样句 | 配置 | 原始 ASR 转写 |")
        lines.append("| --- | --- | --- | --- |")
        for row in clean:
            lines.append(
                f"| {row['anonymous_id']} | {row['sample_id']} | {_config_short(row['config_id'])} | {_md_escape(row.get('asr_text') or '')} |"
            )
        lines.append("")
    else:
        lines.append("无（所有已转写样本至少触发一个 flag）。")
        lines.append("")
    lines.append(
        "上表只表示“当前规则没有报警”，不表示语义正确、数字读法正确或音频合格；仍须全部人工听辨。"
    )
    lines.append("")
    lines.append("## 人工复核待办")
    lines.append("")
    lines.append("1. **逐条回听全部 24 条干声**，人工填写 `results/review/blind/listening_sheet.csv`；不要用本报告替代听辨，也不要把 ASR 未报警当作通过。")
    lines.append("2. **优先回听上面有 flag 的条目**：先确认是否为 ASR 误识别（例如中文同音字、数字读法、关键词漏识），再判断是否 TTS 实际读错；在 `human_review_queue.csv` 记录 `manual_verdict`/`review_notes`。")
    lines.append("3. **逐条核对参考 pending 项**：`Resources/answers.v1.json` 仍是待审校初稿；本报告比较使用的是该草稿字段。尤其注意 C1 频率单位、A3 高度读法（`幺两洞洞米`），以及答案顶层 `pending=true`；待定字段不能由 ASR 结果反推冻结。")
    lines.append("4. **按混合后 token 复核**：本报告按 `answer_key.json` 映射到样句/配置，仅辅助定位；最终以盲听时实际播放的混合音频 token 为准，不以本报告或映射代替听辨。")
    lines.append("5. 人工听辨完成前，**任何样本都不得判定通过**；本报告所有结论为“待人工复核”。")
    lines.append("")
    lines.append("## 限制与不要过度解读")
    lines.append("")
    lines.append(f"- 仅证据：{summary['total']} 条音频、{model['repo']} 的离线转写与规则比对；**未做人工听辨**。VHF 副本是独立可选的另一轮（若目录存在以 `vhf/README.md` 为准；本文件仅对应上方音频变体）。")
    lines.append("- 4 个配置 × 6 个样句（E1、Z1、Z4、C1、A3、E4）的 24 条干声，不是 24 个不同句子；统计“报警条数”不等于 24 个不同文本问题。")
    lines.append("- ASR 可能误识别、漏词、把数字写成汉字/阿拉伯数字/英文词；本规则已尽力归一化规范读法，但没有覆盖所有同音错字、口音、插入/删除或语序变化。未检出/报警都可能是 ASR 的问题。")
    lines.append("- 字段抽取依赖上下文关键词与规则；例如 `跑道`/`Runway` 被识别成其他词时会用“数字+左右”回退并仍报 `runway_keyword_missing`；参考字段为草稿且部分 pending。")
    lines.append("- 没有 token 置信度、音频质量、说话人相似度、停顿/语速/音色指标；不要用本报告作主观听感或模型质量排序。")
    lines.append("- 本报告不修改 `results/screen`、`results/runs` 或盲听包中已有证据。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline ASR alarm screening for the blind listening kit (screening only; not a pass/fail verdict)."
    )
    parser.add_argument("--answer-key", default="results/review/blind/answer_key.json")
    parser.add_argument("--answers", default="Resources/answers.v1.json")
    parser.add_argument("--audio-root", default="results/review/blind")
    parser.add_argument("--audio-variant", choices=["dry", "vhf"], default="dry")
    parser.add_argument("--out-dir", default="results/review/asr")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Local MLX ASR model directory. Default: pinned local Qwen3-ASR-0.6B-8bit checkpoint.",
    )
    parser.add_argument("--model-repo", default=None)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument(
        "--zh-initial-prompt",
        default="以下是普通话的句子，使用简体中文。",
        help="Generic Chinese-language prompt (no expected text). Empty string disables it.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--only", default="", help="Comma-separated anonymous IDs, e.g. B0001,B0002.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit after ID filtering (0 = all).")
    parser.add_argument("--reuse-transcripts", default=None, help="Use existing transcripts.json instead of running ASR.")
    parser.add_argument("--no-readme", action="store_true", help="Do not write README.md.")
    args = parser.parse_args(argv)

    answer_key_path = _resolve(args.answer_key)
    answers_path = _resolve(args.answers)
    audio_root = _resolve(args.audio_root)
    out_dir = _resolve(args.out_dir)
    model_path = _resolve(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    answer_key, answers_doc, source_meta, answers_by_id = _load_answer_bundle(
        answer_key_path, answers_path
    )
    all_entries = answer_key["order"]
    entries = list(all_entries)
    if args.only:
        allowed = {item.strip() for item in args.only.split(",") if item.strip()}
        unknown = allowed - {e["anonymous_id"] for e in all_entries}
        if unknown:
            raise SystemExit(f"unknown anonymous IDs in --only: {sorted(unknown)}")
        entries = [e for e in entries if e["anonymous_id"] in allowed]
    if args.limit and args.limit > 0:
        entries = entries[: args.limit]
    if not entries:
        raise SystemExit("no entries selected")

    opencc_converter = _load_opencc()
    runtime = _runtime_metadata()
    source_info = {
        "answer_key": source_meta["answer_key"],
        "answers": source_meta["answers"],
        "audio_variant": args.audio_variant,
        "audio_root": _display_path(audio_root),
    }

    if args.reuse_transcripts:
        reuse_path = _resolve(args.reuse_transcripts)
        previous = json.loads(reuse_path.read_text(encoding="utf-8"))
        previous_by_id = {
            row["anonymous_id"]: row for row in previous.get("transcripts", previous.get("rows", []))
        }
        missing = [e["anonymous_id"] for e in entries if e["anonymous_id"] not in previous_by_id]
        if missing:
            raise SystemExit(f"--reuse-transcripts is missing rows for: {missing}")
        transcripts_rows = [previous_by_id[e["anonymous_id"]] for e in entries]
        asr_meta = previous["asr"]
        failures = previous.get("failures", [])
        asr_meta.setdefault("reuse_note", f"Comparison-only rerun reused {_display_path(reuse_path)}")
        transcripts_payload = {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": previous.get("generated_at_utc", _utc_now()),
            "disclaimer": DISCLAIMER,
            "asr": asr_meta,
            "source": previous.get("source", source_info),
            "counts": previous.get("counts"),
            "transcripts": transcripts_rows,
            "failures": failures,
        }
        # Refresh only the counts that a subset could change.
        transcripts_payload["counts"] = {
            "total": len(transcripts_rows),
            "transcribed": sum(1 for r in transcripts_rows if r.get("status") == "ok"),
            "asr_failed": sum(1 for r in transcripts_rows if r.get("status") != "ok"),
            "model_load_sec": asr_meta.get("model_load_sec"),
        }
    else:
        model_meta = _select_model_metadata(model_path, args.model_repo, args.model_revision)
        model_kind = model_meta.get("model_type", "unknown")
        initial_prompts = {
            "zh": args.zh_initial_prompt.strip() if args.zh_initial_prompt else None,
            "en": None,
        } if model_kind == "whisper" else {"zh": None, "en": None}
        if model_kind == "whisper":
            decode_meta: dict[str, Any] = {
                "model_type": model_kind,
                "task": "transcribe",
                "temperature": args.temperature,
                "return_timestamps": True,
                "condition_on_previous_text": "library default (true)",
                "initial_prompt_by_language": initial_prompts,
                "prompt_contains_expected_text": False,
                "hotwords": None,
            }
        elif model_kind == "qwen3_asr":
            decode_meta = {
                "model_type": model_kind,
                "temperature": args.temperature,
                "language": "passed from answer_key hint (zh/en); no auto detection",
                "max_tokens": "library default (8192)",
                "chunk_duration": "library default (1200.0)",
                "min_chunk_duration": "library default (1.0)",
                "system_prompt": None,
                "hotwords": None,
                "initial_prompt": None,
                "prompt_contains_expected_text": False,
            }
        else:
            decode_meta = {
                "model_type": model_kind,
                "temperature": args.temperature,
                "language": "passed from answer_key hint (zh/en)",
                "prompt_contains_expected_text": False,
            }
        asr_meta = {
            "backend": f"mlx-audio STT {model_kind} (mlx_audio.stt.utils.load_model + model.generate)",
            "model": model_meta,
            "runtime": runtime,
            "language_mode": "answer_key_hint (en-US->en, zh-CN->zh); not auto-detected",
            "decode": decode_meta,
        }
        print(
            f"[setup] model={model_meta['repo']} revision={model_meta['revision']} "
            f"weights_sha256={model_meta['weights_sha256']}",
            flush=True,
        )
        rows, failures, model_load_sec = transcribe_all(
            entries,
            audio_root,
            args.audio_variant,
            model_path,
            model_meta,
            model_kind,
            initial_prompts,
            args.temperature,
        )
        asr_meta["model_load_sec"] = model_load_sec
        transcripts_payload = {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": _utc_now(),
            "disclaimer": DISCLAIMER,
            "asr": asr_meta,
            "source": source_info,
            "counts": {
                "total": len(rows),
                "transcribed": sum(1 for r in rows if r.get("status") == "ok"),
                "asr_failed": sum(1 for r in rows if r.get("status") != "ok"),
                "model_load_sec": model_load_sec,
            },
            "transcripts": rows,
            "failures": failures,
        }

    # A reused subset may not include all entries; map by anonymous_id.
    trans_by_id = {r["anonymous_id"]: r for r in transcripts_payload["transcripts"]}
    comparison_rows: list[dict[str, Any]] = []
    for entry in entries:
        aid = entry["anonymous_id"]
        row = trans_by_id[aid]
        expected_entry = answers_by_id[entry["sample_id"]]
        base = {
            "anonymous_id": aid,
            "sample_id": entry["sample_id"],
            "config_id": entry["config_id"],
            "model_id": entry.get("model_id"),
            "voice": entry.get("voice"),
            "lang_hint": entry["lang"],
            "audio_file": row.get("audio_file"),
            "audio_path": row.get("audio_path"),
            "audio_duration_sec": row.get("audio_duration_sec"),
            "elapsed_sec": row.get("elapsed_sec"),
            "asr_status": row.get("status"),
        }
        if row.get("status") != "ok" or not isinstance(row.get("text"), str):
            base.update(
                {
                    "raw_text": row.get("text"),
                    "asr_text": row.get("text"),
                    "normalized_text": None,
                    "applied_normalization_steps": [],
                    "expected": {
                        "text": expected_entry["text"],
                        "subtitle": expected_entry.get("subtitle"),
                        "language": expected_entry["lang"],
                    },
                    "reference": {
                        "answer_version": answers_doc.get("version"),
                        "answer_status": answers_doc.get("status"),
                        "answer_pending": bool(answers_doc.get("pending")),
                        "entry_pending": bool(expected_entry.get("pending")),
                        "entry_pending_fields": [],
                        "pending_items": [],
                    },
                    "observed": None,
                    "checks": [],
                    "flags": ["asr_failed"],
                    "alarm": True,
                    "screening_status": "alarm",
                    "manual_review_required": True,
                    "review_todo": "ASR 失败：必须人工回听；不得把失败当作内容报警或通过。",
                }
            )
        else:
            raw_text = row["text"]
            norm_text, applied = normalize_transcript(raw_text, opencc_converter)
            comparison = compare_fields(norm_text, expected_entry, answers_doc)
            flags = comparison["flags"]
            base.update(
                {
                    "raw_text": raw_text,
                    "asr_text": raw_text.strip(),
                    "normalized_text": norm_text,
                    "applied_normalization_steps": applied,
                    "expected": comparison["expected"],
                    "reference": comparison["reference"],
                    "observed": comparison["observed"],
                    "checks": comparison["checks"],
                    "flags": flags,
                    "alarm": bool(flags),
                    "screening_status": "alarm" if flags else "no_asr_alarm",
                    "manual_review_required": True,
                    "review_todo": _human_review_todo({"flags": flags}),
                }
            )
        comparison_rows.append(base)

    flag_counter = Counter(flag for r in comparison_rows for flag in r["flags"])
    flag_counts = dict(sorted(flag_counter.items(), key=lambda kv: (-kv[1], kv[0])))
    alarm_rows = [
        {
            "anonymous_id": r["anonymous_id"],
            "sample_id": r["sample_id"],
            "config_id": r["config_id"],
            "voice": r.get("voice"),
            "lang": r["lang_hint"],
            "flags": r["flags"],
            "asr_text": r.get("asr_text"),
            "expected_text": r["expected"].get("text"),
            "expected_subtitle": r["expected"].get("subtitle"),
            "reference_pending_fields": _pending_field_labels(r),
            "review_todo": r.get("review_todo"),
        }
        for r in comparison_rows
        if r["flags"]
    ]
    comparison_payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": transcripts_payload["generated_at_utc"],
        "disclaimer": DISCLAIMER,
        "boundary": {
            "human_listening_done": False,
            "can_judge_pass": False,
            "alarm_means_tts_error": False,
            "no_alarm_means_correct": False,
            "verdict": "待人工复核（screening only）",
        },
        "asr": transcripts_payload["asr"],
        "source": transcripts_payload["source"],
        "reference": {
            "answers_path": source_meta["answers"]["path"],
            "answers_sha256": source_meta["answers"]["sha256"],
            "answers_status": answers_doc.get("status"),
            "answers_frozen": answers_doc.get("frozen"),
            "answers_pending": answers_doc.get("pending"),
            "notice": answers_doc.get("notice"),
        },
        "normalization": {
            "applied_to": "ASR transcript only (raw_text is preserved unchanged)",
            "opencc_available": opencc_converter is not None,
            "rules": NORMALIZATION_RULES,
            "not_performed": NORMALIZATION_NOT_PERFORMED,
            "extraction_tolerances": EXTRACTION_TOLERANCES,
        },
        "flag_definitions": {
            **FLAG_DEFINITIONS,
            "missing_action:<type>": "未检出期望动作短语（<type> 为答案 action_sequence 中的 type）。",
        },
        "summary": {
            "total": len(comparison_rows),
            "transcribed": sum(1 for r in comparison_rows if r.get("asr_status") == "ok"),
            "asr_failed": sum(1 for r in comparison_rows if r.get("asr_status") != "ok"),
            "rows_with_flags": sum(1 for r in comparison_rows if r["flags"]),
            "rows_without_flags": sum(1 for r in comparison_rows if not r["flags"]),
            "flag_counts": flag_counts,
            "alarm_ids": [r["anonymous_id"] for r in comparison_rows if r["flags"]],
            "no_asr_alarm_ids": [r["anonymous_id"] for r in comparison_rows if not r["flags"]],
            "manual_review_required": f"all rows ({len(comparison_rows)}/{len(comparison_rows)})",
            "verdict": "待人工复核（screening only）",
        },
        "alarm_list": alarm_rows,
        "rows": comparison_rows,
    }

    _write_json(out_dir / "transcripts.json", transcripts_payload)
    _write_json(out_dir / "field_comparison.json", comparison_payload)
    _write_comparison_csv(out_dir / "field_comparison.csv", comparison_rows)
    _write_review_queue_csv(out_dir / "human_review_queue.csv", comparison_rows)
    if not args.no_readme:
        readme = build_readme(
            transcripts_payload,
            comparison_payload,
            audio_variant=args.audio_variant,
            out_dir=out_dir,
        )
        (out_dir / "README.md").write_text(readme, encoding="utf-8")

    print(
        f"[done] {len(comparison_rows)} rows, "
        f"{comparison_payload['summary']['rows_with_flags']} flagged, "
        f"{comparison_payload['summary']['rows_without_flags']} no ASR alarm (not a pass); "
        f"outputs -> {_display_path(out_dir)}",
        flush=True,
    )
    if comparison_payload["summary"]["asr_failed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

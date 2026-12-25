#!/usr/bin/env python3
"""Build Resources/corpus.v1.json from the fixed corpus table in docs/corpus.md.

docs/corpus.md is the single source of truth. Sentence text is copied verbatim
from the table under "## 固定语料" (including full-width punctuation); the
language/group split and the two playback orders are fixed by the experiment
plan and cross-checked against the same document. Re-running this script on an
unchanged document produces byte-identical output.

Usage:
    python3 tools/corpus/build_corpus.py            # write Resources/corpus.v1.json
    python3 tools/corpus/build_corpus.py --check    # verify output is up to date
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "docs" / "corpus.md"
DEFAULT_OUTPUT = ROOT / "Resources" / "corpus.v1.json"

VERSION = "corpus-v1"
SOURCE_LABEL = "docs/corpus.md"

# Fixed by the task/experiment plan; each mapping is also cross-checked below.
EXPECTED_IDS = [
    "Z1", "Z2", "Z3", "Z4", "Z5",
    "E1", "E2", "E3", "E4", "E5",
    "C1", "C2", "C3", "C4", "C5",
    "A1", "A2", "A3", "A4", "A5",
]

# id -> (group, lang)
GROUP_AND_LANG = {
    **{f"Z{i}": ("short-zh", "zh-CN") for i in range(1, 6)},
    **{f"E{i}": ("short-en", "en-US") for i in range(1, 6)},
    "C1": ("compound-zh", "zh-CN"),
    "C2": ("compound-en", "en-US"),
    "C3": ("compound-zh", "zh-CN"),
    "C4": ("compound-en", "en-US"),
    "C5": ("compound-en", "en-US"),
    "A1": ("switch", "zh-CN"),
    "A2": ("switch", "en-US"),
    "A3": ("switch", "zh-CN"),
    "A4": ("switch", "en-US"),
    "A5": ("switch", "zh-CN"),
}

# Initial six-sentence screen and same-seat alternating round, from docs/corpus.md.
PRESCREEN = ["Z1", "E1", "Z4", "E4", "C1", "A3"]
ALTERNATING_ORDER = ["A1", "A2", "A3", "A4", "A5", "E1", "Z4", "E4", "Z5", "E5"]

ID_RE = re.compile(r"[ZECA]\d+")


class CorpusError(ValueError):
    """Raised when docs/corpus.md no longer matches the fixed corpus contract."""


def _section(text: str, heading: str) -> str:
    """Return the body of a level-2 Markdown section, up to the next '## '."""
    marker = f"## {heading}"
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == marker:
            start = index + 1
            break
    if start is None:
        raise CorpusError(f"missing section: {marker!r}")
    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    return "\n".join(lines[start:end])


def _table_rows(section: str) -> list[list[str]]:
    """Return parsed Markdown table rows (cells stripped) inside a section."""
    rows: list[list[str]] = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [cell.strip() for cell in stripped[1:-1].split("|")]
        rows.append(cells)
    return rows


def parse_entries(text: str) -> list[dict]:
    """Parse the 20 fixed-corpus rows from '## 固定语料', preserving text verbatim."""
    section = _section(text, "固定语料")
    entries: list[dict] = []
    for cells in _table_rows(section):
        if len(cells) != 2:
            continue
        sample_id, sentence = cells
        if not re.fullmatch(r"[ZECA]\d+", sample_id) or not sentence:
            continue
        entries.append({"id": sample_id, "text": sentence})

    ids = [entry["id"] for entry in entries]
    if len(entries) != 20:
        raise CorpusError(f"expected 20 fixed-corpus rows, parsed {len(entries)}: {ids}")
    if ids != EXPECTED_IDS:
        raise CorpusError(f"fixed-corpus ids/order changed: {ids} != {EXPECTED_IDS}")
    for entry in entries:
        if "\n" in entry["text"] or "|" in entry["text"]:
            raise CorpusError(f"unexpected table delimiter in {entry['id']}: {entry['text']!r}")
        if not entry["text"].endswith(("。", ".")):
            raise CorpusError(f"sentence does not end with expected punctuation: {entry['id']}")
    return entries


def parse_prescreen(text: str) -> list[str]:
    # The 用途/取样 table sits before "## 固定语料", so scan all document tables.
    for cells in _table_rows(text):
        if len(cells) == 3 and cells[0] == "初选声线":
            found = ID_RE.findall(cells[1])
            if not found:
                raise CorpusError("could not read prescreen ids from the 初选声线 row")
            return found
    raise CorpusError("missing 初选声线 row in docs/corpus.md")


def parse_alternating_order(text: str) -> list[str]:
    for cells in _table_rows(text):
        if len(cells) == 3 and cells[0] == "同席位切换":
            found = ID_RE.findall(cells[2])
            if not found:
                raise CorpusError("could not read alternating order from the 同席位切换 row")
            return found
    raise CorpusError("missing 同席位切换 row in docs/corpus.md")


def build_payload(source_path: Path) -> tuple[dict, str]:
    raw = source_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:  # pragma: no cover - defensive
        raise CorpusError(f"{source_path} is not valid UTF-8: {exc}") from exc

    source_sha256 = hashlib.sha256(raw).hexdigest()
    parsed = parse_entries(text)
    prescreen = parse_prescreen(text)
    alternating = parse_alternating_order(text)

    if prescreen != PRESCREEN:
        raise CorpusError(f"prescreen list changed: {prescreen} != {PRESCREEN}")
    if alternating != ALTERNATING_ORDER:
        raise CorpusError(f"alternating order changed: {alternating} != {ALTERNATING_ORDER}")

    entries = []
    for order, item in enumerate(parsed, start=1):
        sample_id = item["id"]
        group, lang = GROUP_AND_LANG[sample_id]
        entries.append(
            {
                "id": sample_id,
                "text": item["text"],
                "lang": lang,
                "group": group,
                "order": order,
            }
        )

    # Independent post-conditions on the assembled payload.
    if [entry["id"] for entry in entries] != EXPECTED_IDS:
        raise CorpusError("assembled entries are not in table order")
    if [entry["order"] for entry in entries] != list(range(1, 21)):
        raise CorpusError("entry order is not 1..20")
    if len({entry["id"] for entry in entries}) != 20:
        raise CorpusError("duplicate entry ids")
    if len({entry["text"] for entry in entries}) != 20:
        raise CorpusError("duplicate sentence text")
    for entry in entries:
        expected_group, expected_lang = GROUP_AND_LANG[entry["id"]]
        if (entry["group"], entry["lang"]) != (expected_group, expected_lang):
            raise CorpusError(f"group/lang mismatch for {entry['id']}")
    for sample_id in prescreen + alternating:
        if sample_id not in EXPECTED_IDS:
            raise CorpusError(f"unknown id in ordering list: {sample_id}")

    payload = {
        "version": VERSION,
        "source": SOURCE_LABEL,
        "source_sha256": source_sha256,
        "entries": entries,
        "prescreen": prescreen,
        "alternatingOrder": alternating,
    }
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return payload, serialized


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        handle.write(data)
        temp_path = Path(handle.name)
    try:
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help=f"corpus document (default: {DEFAULT_SOURCE})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"JSON output (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit non-zero if output differs from generated JSON")
    args = parser.parse_args(argv)

    try:
        payload, serialized = build_payload(args.source)
    except (OSError, CorpusError) as exc:
        print(f"build_corpus: error: {exc}", file=sys.stderr)
        return 1

    data = serialized.encode("utf-8")
    relative_output = args.output
    try:
        relative_output = args.output.resolve().relative_to(ROOT)
    except ValueError:
        pass

    if args.check:
        if not args.output.exists():
            print(f"build_corpus: {relative_output} is missing", file=sys.stderr)
            return 1
        if args.output.read_bytes() != data:
            print(f"build_corpus: {relative_output} is stale; re-run without --check",
                  file=sys.stderr)
            return 1
        print(f"build_corpus: OK {relative_output} is current "
              f"(20 entries, source_sha256={payload['source_sha256']})")
        return 0

    old = args.output.read_bytes() if args.output.exists() else None
    if old == data:
        action = "unchanged"
    else:
        _write_atomic(args.output, data)
        action = "wrote" if old is None else "updated"
    print(
        f"build_corpus: {action} {relative_output} "
        f"(20 entries, source_sha256={payload['source_sha256']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

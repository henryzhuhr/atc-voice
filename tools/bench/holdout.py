"""Generate isolated callsign or instruction variants without modifying the fixed benchmark or its answers."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "Resources/corpus.v1.json"
ANSWERS = ROOT / "Resources/answers.v1.json"
# Preserve the original width and leading-zero category. Only vary the flight number.
VARIANTS = {"1234": "7028", "017": "074", "8633": "1750"}


def change_field(item):
    """Change one clearance field and keep its display, reading and answer in sync."""
    key = item["id"]
    if key in ("Z1", "E1"):
        edits = [("takeoff_clearance", "landing_clearance"), ("起飞", "落地"),
                 ("cleared for takeoff", "cleared to land")]
    elif key in ("Z4", "E4"):
        edits = [("09R", "09L"), ('"R"', '"L"'), ("Right", "Left"),
                 ('"right"', '"left"'), ("洞九右", "洞九左"), ('"右"', '"左"')]
    elif key == "C1":
        edits = [("118.1", "124.5"), ("幺幺八点幺", "幺两四点五")]
    elif key == "A3":
        edits = [("1200", "1800"), ("幺两洞洞", "幺八洞洞")]
    else:
        raise ValueError(f"Unexpected probe {key}")
    text = json.dumps(item, ensure_ascii=False)
    for old, new in edits:
        text = text.replace(old, new)
    revised = json.loads(text)
    if item["callsign"] != revised["callsign"] or item["text"] == revised["text"]:
        raise ValueError(f"{key}: expected only a clearance change")
    revised["documented_expected"] = None
    revised["review_status"] = "pending"
    revised["pending"] = True
    revised["pending_notes"] = ["仅用于字段替换对照，不能用于正式评测。"]
    if key == "A3":
        note = "实验用逐位读法，待审校。"
        revised["fields"]["altitude"]["pending_note"] = note
        revised["action_sequence"][1]["notes"] = [note]
    return revised


def make(out, fields=False):
    corpus = json.loads(CORPUS.read_bytes())
    answers = json.loads(ANSWERS.read_bytes())
    original = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    if original != answers["corpus"]["sha256"]:
        raise ValueError("Fixed corpus and answers differ")
    source = "tools/bench/holdout.py"
    version = "field-variants-v1" if fields else "callsign-variants-v1"
    corpus.update(version=version, source=source,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    entries = {r["id"]: r for r in corpus["entries"]}
    seen = {entry["callsign"]["number"]["display"] for entry in answers["entries"]}
    if seen.intersection(VARIANTS.values()):
        raise ValueError("A proposed flight number is already in the fixed set")
    for i, item in enumerate(answers["entries"]):
        name = item["id"]
        if name not in corpus["prescreen"]:
            continue
        if entries[name]["text"] != item["text"]:
            raise ValueError(f"{name}: answer and input differ")
        if fields:
            revised = change_field(item)
            answers["entries"][i] = revised
            entries[name]["text"] = revised["text"]
            continue
        number = item["callsign"]["number"]
        old = number["display"]
        new = VARIANTS[old]
        if len(old) != len(new) or old.startswith("0") != new.startswith("0"):
            raise ValueError("The callsign format must be preserved")
        zh = item["lang"] == "zh-CN"
        digits = "洞幺两三四五六拐八九" if zh else "Zero One Two Three Four Five Six Seven Eight Niner".split()
        spoken = ("" if zh else " ").join(digits[int(d)] for d in new)
        # The same flight number appears in the display, readout and per-field answer keys.
        serialized = json.dumps(item, ensure_ascii=False)
        revised = json.loads(serialized.replace(old, new).replace(number["spoken"], spoken))
        if revised["fields"] != item["fields"] or revised["action_sequence"] != item["action_sequence"]:
            raise ValueError(f"{name}: changed a non-callsign field")
        answers["entries"][i] = revised
        row = entries[name]
        row["text"] = revised["text"]
        if row["text"] != item["text"].replace(number["spoken"], spoken, 1):
            raise ValueError(f"{name}: changed more than the spoken callsign")
    output = out / "corpus.json"
    out.mkdir(parents=True, exist_ok=False)
    output.write_text(json.dumps(corpus, ensure_ascii=False, indent=2) + "\n")
    subject = "指令字段" if fields else "呼号"
    answers.update(status="pending", frozen=False, title=f"独立{subject}变化探测，限预筛六句，答案待审")
    answers["corpus"].update(
        version=corpus["version"], file=str(output),
        source=source, source_sha256=corpus["source_sha256"],
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    (out / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New standalone directory for the two inputs")
    parser.add_argument("--fields", action="store_true", help="Keep callsigns, change one instruction field each")
    args = parser.parse_args()
    make(args.out, args.fields)

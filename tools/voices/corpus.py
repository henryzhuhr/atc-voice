"""Seal separate development and technical holdout prompts before selecting voices."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from holdout import ANSWERS, CORPUS, make

DEV = {
    "Z1": "国航洞拐五，跑道两拐左，可以落地。",
    "E1": "Air China Zero Seven Five, Runway Two Seven Left, cleared to land.",
    "Z2": "东航四幺八，跑道洞九左外等待。",
    "E2": "China Eastern Four One Eight, hold short of Runway Zero Niner Left.",
    "Z3": "南航幺洞三，联系塔台幺两三点拐。",
    "E3": "United One Zero Three, contact Tower One Two Three Decimal Seven.",
    "Z4": "国航拐四洞，复飞，爬升保持高度三千米。",
    "E4": "Cathay Seven Four Zero, go around, climb and maintain three thousand feet.",
    "Z5": "川航六洞幺，左转航向洞拐洞。",
    "E5": "Singapore Six Zero One, turn left heading Zero Seven Zero.",
    "C1": "海航九两洞，右转航向幺八洞，保持高度三千米，联系进近幺两五点四。",
    "C2": "Speedbird Niner Two Zero, taxi to holding point Runway Zero Niner Right via Bravo Alpha, contact Tower One Two One Decimal Five.",
}
CALLS = dict(Z1="3047", E1="5802", Z4="062", E4="093", A3="3061", E3="642")
FIELDS = {
    "Z2": [("3000", "4000"), ("三千米", "四千米")],
    "E2": [("310", "280"), ("Three One Zero", "Two Eight Zero")],
    "Z5": [("118.1", "119.7"), ("幺幺八点幺", "幺幺九点拐")],
    "E5": [("118.1", "123.9"), ("One One Eight Decimal One", "One Two Three Decimal Niner")],
    "Z3": [("270", "150"), ("两拐洞", "幺五洞")],
    "A2": [("09L", "09R"), ('"L"', '"R"'), ("Left", "Right"), ('"left"', '"right"')],
}
ABX = ["Z1", "Z4", "Z2", "Z5", "E1", "E4", "E2", "A2"]
DIGITS = "zero one two three four five six seven eight niner".split()


def canon(text):
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.translate(str.maketrans("洞幺两三四五六拐八九零一二七", "01234567890127"))
    for i, d in enumerate(DIGITS):
        s = re.sub(r"\b" + d + r"\b", str(i), s)
    s = re.sub(r"\bnine\b", "9", s)
    for en, zh, ident in [("air china", "国航", "cca"), ("china eastern", "东航", "ces"),
                          ("china southern", "南航", "csn"), ("hainan", "海航", "chh"),
                          ("sichuan", "川航", "csc")]:
        s = s.replace(en, ident).replace(zh, ident)
    return re.sub(r"[\W_]+", "", s)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def revise(item):
    key = item["id"]
    if key in CALLS:
        old = item["callsign"]["number"]
        new = CALLS[key]
        zh = item["lang"] == "zh-CN"
        digits = "洞幺两三四五六拐八九" if zh else [d.title() for d in DIGITS]
        spoken = ("" if zh else " ").join(digits[int(d)] for d in new)
        assert len(new) == len(old["display"]) and new.startswith("0") == old["display"].startswith("0")
        edits = [(old["display"], new), (old["spoken"], spoken)]
    else:
        edits = FIELDS[key]
    raw = json.dumps(item, ensure_ascii=False)
    for before, after in edits:
        assert before in raw, (key, before)
        raw = raw.replace(before, after)
    out = json.loads(raw)
    if key in CALLS:
        assert out["fields"] == item["fields"] and out["action_sequence"] == item["action_sequence"]
        assert out["text"] == item["text"].replace(old["spoken"], spoken, 1)
    else:
        assert out["callsign"] == item["callsign"] and item["text"] != out["text"]
    out.update(review_status="pending", pending=True, documented_expected=None,
               pending_notes=["独立技术留出题，读法与数值均待人工审校。"])
    if key in ("Z2", "E2"):
        note = "独立留出题高度读法待审校。"
        out["fields"]["altitude"]["pending_note"] = note
        out["action_sequence"][0]["notes"] = [note]
    return out


def prepare(out):
    answers = json.loads(ANSWERS.read_bytes())
    if answers["corpus"]["sha256"] != sha(CORPUS):
        raise ValueError("corpus/answer hash mismatch")
    old = {canon(e["text"]) for e in answers["entries"]}
    with tempfile.TemporaryDirectory() as t:
        for fields in (True, False):
            dest = Path(t) / str(fields)
            make(dest, fields)
            old.update(canon(e["text"]) for e in json.loads((dest / "corpus.json").read_bytes())["entries"])
    answers["entries"] = [revise(item) if item["id"] in CALLS | FIELDS else item for item in answers["entries"]]
    changes = {e["id"]: e["text"] for e in answers["entries"] if e["id"] in CALLS | FIELDS}
    combined = {canon(t) for t in [*changes.values(), *DEV.values()]}
    if len(combined) != 24 or combined & old:
        raise ValueError("overlapping prompts")
    index = {"fixed": sha(CORPUS), "answers": sha(ANSWERS), "abx": ABX, "calls": list(CALLS),
             "fields": list(FIELDS), "seeds": [20261227, 1931, 7149], "rating_status": "pending"}
    for split, edits in (("dev", DEV), ("held", changes)):
        c = json.loads(CORPUS.read_bytes())
        c.update(version=f"voices-{split}-1", source="tools/voices/corpus.py",
                 source_sha256=sha(Path(__file__)), prescreen=list(edits))
        for e in c["entries"]:
            if e["id"] in edits:
                e["text"] = edits[e["id"]]
        # Unselected rows preserve the 20-row benchmark schema. Never score them.
        dest = out / split / "corpus.json"
        save(dest, c)
        index[split] = {"ids": list(edits), "sha256": sha(dest)}
        if split == "held":
            answers.update(status="pending", frozen=False, version="voices-held-1", pending=True,
                           title="音色独立留出题（待审校）", pending_items=list(edits),
                           notice="只用 prescreen 指定的 12 题。其余行仅用于兼容固定语料结构。")
            answers["corpus"].update(file=str(dest), sha256=sha(dest),
                                     **{k: c[k] for k in ("version", "source", "source_sha256")})
            save(dest.with_name("answers.json"), answers)
            index["held"]["answers"] = sha(dest.with_name("answers.json"))
    save(out / "sealed.json", index)
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    prepare(ap.parse_args().out)

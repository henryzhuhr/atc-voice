"""Build non-overlapping prompts for synthetic known-speaker recovery only."""
import argparse
import json
import random
import tempfile
from pathlib import Path

from assets import RESULTS
from corpus import CORPUS, DEV, canon, make, save, sha


def build(count):
    seed = 20261227
    rng = random.Random(seed)
    out = RESULTS / "inputs"
    previous = set()
    def collect(path):
        for e in json.loads(path.read_bytes())["entries"]:
            previous.add(canon(e["text"]))
    for path in (CORPUS, out / "dev/corpus.json", out / "held/corpus.json"):
        collect(path)
    with tempfile.TemporaryDirectory() as tmp:
        for fields in (True, False):
            path = Path(tmp) / str(fields)
            make(path, fields)
            collect(path / "corpus.json")
    zh = "洞幺两三四五六拐八九"
    en = "Zero One Two Three Four Five Six Seven Eight Niner".split()
    airlines = [("国航", "Air China"), ("东航", "China Eastern"), ("南航", "United"),
                ("川航", "Singapore"), ("海航", "Cathay")]
    short = [("复飞", "go around"), ("保持高度三千米", "maintain three thousand feet"),
             ("跑道洞九左外等待", "hold short of Runway Zero Niner Left"),
             ("联系塔台幺幺八点幺", "contact Tower One One Eight Decimal One"),
             ("左转航向三六洞", "turn left heading Three Six Zero"),
             ("跑道两拐右，可以起飞", "Runway Two Seven Right, cleared for takeoff"),
             ("右转航向幺两洞", "turn right heading One Two Zero"),
             ("跑道洞九右，可以落地", "Runway Zero Niner Right, cleared to land"),
             ("爬升保持高度四千米", "climb and maintain four thousand feet")]
    # Disjoint callsign pools. The final reference set is never used in early stopping.
    calls = rng.sample([n for n in range(1000, 10000) if str(n) not in
                        {"1234", "2378", "6600", "8633", "7321", "7028", "1750", "3047", "5802", "3061"}],
                       2 * (count + 8))
    rows = {}
    for part, size in (("val", 4), ("ref", 4), ("fit", count)):
        for i in range(size):
            for lang in (0, 1):
                designation = str(calls.pop())
                digits = ("" if not lang else " ").join((zh, en)[lang][int(d)] for d in designation)
                airline = airlines[(i + lang) % len(airlines)][lang]
                command = short[i % len(short)][lang]
                text = (f"{airline} {digits}, {command}." if lang else f"{airline}{digits}，{command}。")
                identity = canon(text)
                if identity in previous:
                    raise ValueError(text)
                previous.add(identity)
                uid = f"{part}{'ZE'[lang]}{i:04}"
                rows[uid] = dict(id=uid, text=text, lang=("zh-CN", "en-US")[lang], partition=part)
    assert not set(map(canon, DEV.values())) & {canon(x["text"]) for x in rows.values()}
    save(out / "fit.json", rows)
    save(out / "fit-groups.json", {"seed": seed, "per_language": {"fit": count, "val": 4, "ref": 4},
                                   "synthetic_only": True, "sha256": sha(out / "fit.json")})
    print("Disjoint synthetic prompts:", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=650)
    build(ap.parse_args().count)

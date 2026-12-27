"""Materialize project G2P, native preset and A/B/A controls without touching timing runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from assets import LOCAL, RESULTS, WEIGHTS, digest, read_table
from corpus import CORPUS, save


def prompts(split):
    sealed = json.loads((RESULTS / "inputs/sealed.json").read_bytes())
    if split == "fixed":
        if digest(CORPUS) != sealed["fixed"]:
            raise ValueError("Fixed corpus changed")
        return {e["id"]: e for e in json.loads(CORPUS.read_bytes())["entries"]}
    if split == "held" and not (RESULTS / "inputs/selection.json").exists():
        raise ValueError("Record the voice selection before unsealing")
    if split == "fit":
        return json.loads((RESULTS / "inputs/fit.json").read_bytes())
    path = RESULTS / "inputs" / split / "corpus.json"
    if digest(path) != sealed[split]["sha256"]:
        raise ValueError("Prompt hash changed")
    lookup = {e["id"]: e for e in json.loads(path.read_bytes())["entries"]}
    return {key: lookup[key] for key in sealed[split]["ids"]}


def verify(root):
    info = json.loads((root / "assets.json").read_bytes())
    if info["weights"] != digest(root / WEIGHTS[info["version"]]):
        raise ValueError("Weight digest changed")
    if any(digest(root / name) != sha for name, sha in info["resources"].items()):
        raise ValueError("Mismatched lexicon, graph or configuration")
    return info


def run(version, split, name, voices, ids=None, switch=False):
    root = LOCAL / version
    info = verify(root)
    if voices == ["all"]:
        voices = list(info["voices"])
    if switch:
        if len(voices) != 2:
            raise ValueError("A/B/A requires two voices")
        voices = [voices[0], voices[1], voices[0]]
    items = prompts(split)
    selected = ids or list(items)
    records, tables = [], {}
    for i, voice in enumerate(voices or [None]):
        if voice:
            tables[voice] = read_table(root, voice)
            if voice in info["voices"] and digest(root / "kokoro_voices" / (voice + ".bin")) != info["voices"][voice]["sha256"]:
                raise ValueError("Changed preset")
        for key in selected:
            uid = (f"{i:02}-" if switch else "") + (voice + "-" if voice else "") + key
            records.append(dict(id=uid, lang=items[key]["lang"], text=items[key]["text"], voice=voice))
    out = RESULTS / "voice" / name
    path = out.with_suffix(".json")
    save(path, records)
    proc = subprocess.run([".build/release/voice-bench-coreai", "--kokoro-scan", root, path, out])
    if not out.exists():
        raise RuntimeError("Core AI scan failed")
    vocab = json.loads((root / "kokoro_vocab.json").read_bytes())
    rows = []
    for entry in records:
        uid = entry["id"]
        error = out / f"{uid}.error"
        if error.exists():
            rows.append(dict(id=uid, error=error.read_text()))
            continue
        data = json.loads((out / f"{uid}.json").read_bytes())
        if not entry["voice"]:
            continue
        phones = data["phonetics"]["phonemes"]
        index = len(phones) - 1
        assert data["styleRow"] == index and data["tokenIDs"] == [vocab[t] for t in phones]
        style = tables[entry["voice"]][index].astype("<f4")
        assert data["styleSHA256"] == hashlib.sha256(style.tobytes()).hexdigest()
        assert data["sampleCount"] == sum(data["tokenDurations"]) * 600 == data["frameCount"] * 600
        wav = out / (uid + ".wav")
        rows.append({**entry, "wav": digest(wav),
                     **{k: data[k] for k in ("styleRow", "styleSHA256", "tokenCount", "frameCount",
                                            "sampleCount", "peakAbs", "audioSec", "prepareMs", "totalMs")}})
    if switch:
        for j in range(len(selected)):
            assert rows[j]["wav"] == rows[j + 2 * len(selected)]["wav"]
            assert rows[j]["styleSHA256"] != rows[j + len(selected)]["styleSHA256"]
    save(out / "index.json", dict(version=version, assets=digest(root / "assets.json"), split=split, rows=rows))
    if proc.returncode:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("version")
    cli.add_argument("split", choices=["dev", "fixed", "held", "fit"])
    cli.add_argument("name")
    cli.add_argument("--voices", nargs="+", default=[])
    cli.add_argument("--ids", nargs="+")
    cli.add_argument("--switch", action="store_true")
    run(**vars(cli.parse_args()))

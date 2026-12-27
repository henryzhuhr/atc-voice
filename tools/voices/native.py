"""Run existing MLX Kokoro on official, blended or adapted voices. No network or new checkpoint."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np

from assets import LOCAL, RESULTS, check, digest, read_table, save_table
from blend import interpolate
from corpus import save
from scan import prompts, verify


def sha(table):
    return hashlib.sha256(table.astype("<f4", copy=False).tobytes()).hexdigest()


def expand(base, mode, vector):
    if vector.dtype != np.float32 or vector.shape != ((128,) if mode == "acoustic" else (256,)):
        raise ValueError("Unexpected vector shape or type")
    if not np.isfinite(vector).all():
        raise ValueError("Non-finite vector")
    out = base.copy()
    if mode == "shared":
        out[:] = vector
    elif mode in ("acoustic", "delta"):
        out[:, :len(vector)] += vector
    else:
        raise ValueError(mode)
    return out


def resolve(root, name, manifest):
    check(name)
    if name in manifest["voices"]:
        table = read_table(root, name)
        if sha(table) != manifest["voices"][name]["sha256"]:
            raise ValueError("Changed official preset")
        return table
    prefix = name.rsplit("_", 2)[0]
    blend = RESULTS / "voice" / (prefix + "-blend.json")
    if blend.is_file():
        recipe = json.loads(blend.read_bytes())
        data = recipe["entries"][name]
        a, b = [read_table(root, key) for key in recipe["order"]]
        table = interpolate(a, b, data["alpha"], data["width"])
        expected = data["sha256"]
    else:
        folder = RESULTS / "adapt" / name
        recipe = json.loads((folder / "result.json").read_bytes())
        vector = np.load(folder / "vector.npy", allow_pickle=False)
        table = expand(read_table(root, recipe["base"]), recipe["mode"], vector)
        expected = recipe["table_sha"]
    if manifest["weights"] != recipe["weights"] or sha(table) != expected:
        raise ValueError("Recipe/table mismatch")
    return table


def inspect(run, table, voice, entries, vocab):
    with (run / "sentences.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [r["sample_id"] for r in rows] != list(entries):
        raise ValueError("Incomplete or reordered run")
    for r in rows:
        key = r["sample_id"]
        m = json.loads((run / r["chunks_path"]).with_suffix(".metrics.json").read_bytes())
        phones = m["phonetics"]["phonemes"]
        idx = len(phones) - 1
        if not (r["status"] == "ok" and m["voice"] == voice and idx == m["styleRow"]
                and m["phonetics"]["text"] == entries[key]["text"]
                and m["tokenIDs"] == [vocab[ch] for ch in phones]
                and m["styleSHA256"] == sha(table[idx])
                and sum(m["tokenDurations"]) * 600 == m["sampleCount"] == int(r["samples"])):
            raise ValueError(f"Mismatch at {run}/{key}")
        path = run / r["audio_path"]
        with wave.open(str(path)) as wav:
            if (wav.getsampwidth(), wav.getnchannels(), wav.getframerate(), wav.getnframes()) != (
                    2, 1, 24000, m["sampleCount"]):
                raise ValueError(f"Bad PCM at {path}")
        yield dict(id=voice+"-"+key, voice=voice, lang=r["lang"], text=entries[key]["text"],
                   wav=digest(path), source=str(path), sampleCount=m["sampleCount"],
                   audioSec=m["sampleCount"]/24000, styleRow=idx, styleSHA256=m["styleSHA256"])


def run(label, voices, ids):
    check(label)
    root = LOCAL / "v11"
    manifest = verify(root)
    vocab = json.loads((root / "kokoro_vocab.json").read_bytes())
    dev = prompts("dev")
    entries = {key: dev[key] for key in ids.split(",")} if ids else dev
    results = []
    for voice in voices:
        table = resolve(root, voice, manifest)
        name = f"{label}-{voice}"
        bench = RESULTS / "bench" / name
        with tempfile.TemporaryDirectory() as tmp:
            params = ["model_path="+str(root), "voice="+voice, "style_row=official",
                      "pronunciation=sandhi", "cache_limit_mb=64"]
            if voice not in manifest["voices"]:
                dest = Path(tmp)
                (dest / "voices").mkdir()
                save_table(dest, voice, table)
                params.append("voices_dir=" + str(dest / "voices"))
            subprocess.run([sys.executable, "tools/bench/compare.py", "kokoro-mlx", name,
                            "--root", RESULTS / "bench", "--corpus", RESULTS / "inputs/dev/corpus.json",
                            "--no-warmup", "--ids", ",".join(entries),
                            *(arg for p in params for arg in ("-p", p))], check=True)
        results.extend(inspect(bench, table, voice, entries, vocab))
    save(RESULTS / "quality" / (label + ".json"),
         dict(version="v11", weights=manifest["weights"], rows=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("voices", nargs="+")
    p.add_argument("--ids")
    run(**vars(p.parse_args()))

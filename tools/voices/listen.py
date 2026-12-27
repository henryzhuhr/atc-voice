"""Make an offline audition page from completed two-prompt scans. Never loads a model."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import wave

from corpus import save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "review"))


def audio_pair(path, out, stem):
    import numpy as np
    import vhf_effect as vhf
    audio, rate = vhf.read_wav(str(path))
    if rate != 24000 or not len(audio):
        raise ValueError(f"Unexpected audio in {path}")
    variants = {"dry": audio, "vhf": vhf.vhf_samples(audio, rate)}
    measures = {}
    for key, x in variants.items():
        # Active-window RMS normalization for audition, not calibrated broadcast loudness.
        n = rate // 50
        frames = np.pad(x.astype(np.float64), (0, -len(x) % n)).reshape(-1, n)
        ms = np.mean(frames**2, axis=1)
        active = ms[ms > 1e-5]
        if not len(active):
            raise ValueError(f"Silent sample {path}")
        rms = np.sqrt(active.mean())
        gain = min(10**(-22 / 20) / rms, .96 / max(abs(x.min()), abs(x.max())))
        pcm = (x * gain).astype(np.float32)
        dest = out / (stem + "-" + key + ".wav")
        vhf.write_wav(str(dest), pcm, rate)
        measures[key] = {"gain_db": float(20 * np.log10(gain)), "rms_db": float(20 * np.log10(rms * gain)),
                         "peak": float(np.max(np.abs(pcm))), "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    return measures


def build(root, name, scans, seed, raw_only=False):
    rows = []
    for scan in scans:
        path = root / "voice" / scan
        index = json.loads((path / "index.json").read_bytes())
        grouped = {}
        for r in index["rows"]:
            if "error" in r:
                raise ValueError(r)
            wav = path / (r["id"] + ".wav")
            if hashlib.sha256(wav.read_bytes()).hexdigest() != r["wav"]:
                raise ValueError(f"Changed source: {wav}")
            with wave.open(str(wav), "rb") as f:
                if (f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getnframes()) != (1, 24000, 2, r["sampleCount"]):
                    raise ValueError(f"Unexpected PCM format: {wav}")
            lang = r["lang"][:2]
            row = grouped.setdefault(r["voice"], {})
            if lang in row:
                raise ValueError("Use one pair per voice")
            row[lang] = {**r, "source": wav.relative_to(root).as_posix()}
        for key, pair in sorted(grouped.items()):
            if set(pair) != {"zh", "en"}:
                raise ValueError(f"Incomplete pair: {key}")
            rows.append(dict(scan=scan, version=index["version"], voice=key, **pair))
    rng = random.Random(seed)
    rng.shuffle(rows)
    dest = root / name
    dest.mkdir(exist_ok=False)
    if not raw_only:
        (dest / "audio").mkdir()
    manifest = []
    for i, row in enumerate(rows, 1):
        anonymous = f"{i:03d}"
        info = dict(code=anonymous, voice=row["voice"], version=row["version"])
        for lang in ["zh", "en"]:
            r = row[lang]
            stem = f"{anonymous}-{lang}"
            if raw_only:
                info[lang] = {"dry": "../" + r["source"]}
            else:
                r["audition"] = audio_pair(root / r["source"], dest / "audio", stem)
                info[lang] = {k: f"audio/{stem}-{k}.wav" for k in ("dry", "vhf")}
            info[lang]["sec"] = round(r["audioSec"], 3)
        manifest.append(info)
    save(root / "quality" / (name + "-sources.json"), {"rows": rows, "seed": seed, "raw_only": raw_only})
    template = Path(__file__).with_name("listen.html").read_text()
    data = json.dumps(manifest, ensure_ascii=False).replace("<", "\\u003c")
    (dest / "index.html").write_text(template.replace("/*AUDITION_DATA*/[]", data))
    print(dest / "index.html", len(rows), "pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("scans", nargs="+")
    p.add_argument("--root", type=Path, default=Path("results/kokoro-voices"))
    p.add_argument("--seed", type=int, default=1931)
    p.add_argument("--raw-only", action="store_true")
    build(**vars(p.parse_args()))

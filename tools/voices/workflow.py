"""Serial operations for the two-model Mac workspace. Invoked through guard.py."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import corpus
import prompts
import scan
from assets import RESULTS, LOCAL, check, digest
from rebuild import KOKORO, QWEN, LOCK, verify_kokoro, verify_qwen


def build():
    for product in ("voice-bench-mlx", "voice-bench-coreai", "voice-demo"):
        subprocess.run(["swift", "build", "--build-system", "swiftbuild", "-c", "release",
                        "--disable-automatic-resolution", "-j", "1", "--product", product], check=True)
    subprocess.run(["tools/voices/setup.sh", "metal"], check=True)


def prepare_text():
    """Regenerate deterministic inputs separately. Refuse to replace edited answers."""
    folder = RESULTS / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        relative = Path("results/kokoro-voices/inputs")
        stage = Path(work) / relative
        # The seal includes the relative path of the held corpus.
        subprocess.run([sys.executable, Path(corpus.__file__).resolve(), relative],
                       cwd=work, check=True)
        prompts.build(650, out=stage)
        files = [(p, folder/p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()]
        for src, dst in files:
            if dst.exists() and digest(src) != digest(dst):
                raise ValueError(f"Conflicting corpus input, preserve and review first: {dst}")
        for src, dst in files:
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)


def phonemes(split):
    items = scan.prompts(split)
    directory = RESULTS / "voice"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"v11-{split}-phones"
    vocab = json.loads((KOKORO / "kokoro_vocab.json").read_bytes())

    def verify(path):
        for key, row in items.items():
            data = json.loads((path / f"{key}.json").read_bytes())
            phones = data["phonemes"]
            if (data["text"] != row["text"] or data["unknownWords"] or data["unknownPhonemes"]
                    or not 0 < len(phones) <= 254 or set(phones) - vocab.keys()):
                raise ValueError(f"Invalid G2P at {path}/{key}")

    if dest.exists():
        verify(dest)
    else:
        with tempfile.TemporaryDirectory(dir=directory) as work:
            tmp = Path(work)
            request = tmp / "requests.json"
            corpus.save(request, [dict(id=k, lang=v["lang"], text=v["text"]) for k,v in items.items()])
            subprocess.run([".build/release/voice-bench-coreai", "--kokoro-scan",
                            KOKORO, request, tmp / "output"], check=True)
            verify(tmp / "output")
            (tmp / "output").rename(dest)
    print(split, len(items), "verified pronunciations")


def export_coreai():
    """Optional masked graph pair, isolated from the retained MLX assets."""
    from export_kokoro import export_voices_and_vocab
    dest = LOCAL / "v11-coreai"
    if dest.exists():
        raise FileExistsError(f"Preserve existing export at {dest}, choose a fresh workspace")
    with tempfile.TemporaryDirectory(dir=LOCAL) as work:
        tmp = Path(work)
        for part in ("encoder", "decoder"):
            output = tmp / part
            subprocess.run([sys.executable, "tools/coreai/export_kokoro.py", "--model-dir", KOKORO,
                            f"--masked-{part}", "--out-dir", output], check=True)
            graph = output / f"kokoro_{part}.aimodel"
            if not (graph / "main.hash").is_file():
                raise ValueError(f"Missing graph seal: {graph}")
            graph.rename(tmp / graph.name)
        export_voices_and_vocab(KOKORO, tmp)
        for voice, expected in LOCK["kokoro"]["tables"].items():
            if digest(tmp / "kokoro_voices" / f"{voice}.bin") != expected:
                raise ValueError(f"Bad Core AI voice: {voice}")
        for path in KOKORO.glob("lexicon*.txt"):
            shutil.copyfile(path, tmp / path.name)
        if digest(tmp/"kokoro_vocab.json") != LOCK["kokoro"]["resources"]["kokoro_vocab.json"]:
            raise ValueError("Core AI vocabulary mismatch")
        corpus.save(tmp / "export.json", dict(weights=LOCK["kokoro"]["weights"],
                    files={str(p.relative_to(tmp)): digest(p) for p in tmp.rglob("*") if p.is_file()}))
        tmp.rename(dest)


def benchmark(model, label):
    check(label)
    configs = {
        "kokoro": ["kokoro-mlx", "-p", f"model_path={KOKORO}", "-p", "voice=zf_001",
                   "-p", "style_row=official", "-p", "pronunciation=sandhi"],
        "qwen": ["mlx", "-p", f"model_path={QWEN}", "-p", "voice=Vivian", "-p", "engine=fast",
                 "--stream", "-p", "streaming_interval=0.16", "-p", "fast_initial_frames=12",
                 "-p", "fast_steady_frames=6", "-p", "fast_compact_prefix=true",
                 "-p", "fast_frame_multiplier=12", "-p", "compile=false"],
    }
    for key, (backend, *params) in configs.items():
        if model not in (key, "both"):
            continue
        subprocess.run([sys.executable, "tools/bench/compare.py", backend, f"{label}-{key}",
                        "--root", RESULTS/"bench", *params, "-p", "cache_limit_mb=64",
                        "--no-warmup", "--ids", "Z1,E1"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "benchmark", "corpus", "coreai"])
    parser.add_argument("--model", choices=["both", "kokoro", "qwen"], default="both")
    parser.add_argument("--run")
    args = parser.parse_args()
    if args.action == "build":
        build()
    elif args.action == "benchmark":
        if not args.run:
            parser.error("Supply --run")
        if args.model != "qwen":
            verify_kokoro(KOKORO)
        if args.model != "kokoro":
            verify_qwen(QWEN)
        benchmark(args.model, args.run)
    elif args.action == "corpus":
        verify_kokoro(KOKORO)
        prepare_text()
        for group in ("dev", "fit"):
            phonemes(group)
    else:
        verify_kokoro(KOKORO)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"coreai"))
        export_coreai()

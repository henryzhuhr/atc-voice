"""Rebuild only the two retained MLX assets. Run from the repository root."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from assets import LOCK, LOCAL, ROOT, WEIGHTS, digest, prepare, read_table

KOKORO = LOCAL / "v11"
STAGING = LOCAL / "import-v11"
QWEN = Path(".local/mlxswift/models") / LOCK["qwen"]["repo"].replace("/", "_")


def matches(path, record):
    return (path.is_file() and path.stat().st_size == record["size"]
            and digest(path) == record["sha256"])


def download(url, path, record):
    """Keep resumable partial files and publish only verified bytes."""
    if path.exists() or path.is_symlink():
        if matches(path, record):
            return
        raise ValueError(f"Existing file differs from lock, move it aside first: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if part.is_symlink():
        raise ValueError(f"Unexpected symlink: {part}")
    if shutil.disk_usage(path.parent).free < 8 * 2**30 + record["size"]:
        raise OSError(f"Insufficient free disk for {path}")
    for attempt in range(3):
        if matches(part, record):
            break
        if part.exists() and part.stat().st_size >= record["size"]:
            part.unlink()
        print("Fetching", path, flush=True)
        cmd = ["curl", "--disable", "--fail", "--location", "--silent", "--show-error",
               "--proto", "=https", "--connect-timeout", "15", "--speed-limit", "512",
               "--speed-time", "45", "--continue-at", "-", "--output", str(part), url]
        rc = subprocess.run(cmd).returncode
        if matches(part, record):
            break
        if rc == 33:  # Server declined ranges.
            part.unlink(missing_ok=True)
        if attempt < 2:
            time.sleep(2**attempt)
    else:
        raise ValueError(f"Download failed or checksum mismatch: {path} (curl {rc})")
    part.rename(path)


def cached(spec, name):
    home = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home/"hub"))
    return hub / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"] / name


def fetch(group, dest):
    spec = LOCK[group]
    for name, record in spec["files"].items():
        path = dest / name
        if not (path.exists() or path.is_symlink()):
            sources = [cached(spec, name)]
            if group == "kokoro":
                sources.append(ROOT / "kokoro" / name)
            for source in sources:
                if matches(source, record):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.symlink_to(source.resolve())
                    break
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
        download(url, path, record)


def check_inputs(group, folder):
    for filename, expected in LOCK[group]["files"].items():
        if not matches(folder / filename, expected):
            raise ValueError(f"Missing or corrupt input: {folder / filename}")


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def tokenizer(folder):
    """Match the pinned mlx-audio-swift Qwen3TTS.generateTokenizerJson preprocessing."""
    spec = LOCK["qwen"]
    target = folder / "tokenizer.json"
    tok = json.loads(canonical(spec["tokenizer"]))
    tok["model"]["vocab"] = json.loads((folder / "vocab.json").read_bytes())
    tok["model"]["merges"] = [s for s in (folder / "merges.txt").read_text().splitlines()
                               if s and not s.startswith("#")]
    added = json.loads((folder / "tokenizer_config.json").read_bytes())["added_tokens_decoder"]
    tok["added_tokens"] = [dict(added[n], id=int(n)) for n in sorted(added, key=int)]
    if hashlib.sha256(canonical(tok)).hexdigest() != spec["tokenizer_canonical_sha256"]:
        raise ValueError("Generated Qwen tokenizer does not match the pinned Swift tokenizer")
    if target.exists() or target.is_symlink():
        if json.loads(target.read_bytes()) != tok:
            raise ValueError(f"Existing tokenizer differs: {target}")
    else:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(canonical(tok))
        Path(tmp.name).rename(target)


def snapshot(folder, spec, *, create=False):
    """Swift reads snapshot.json for local directories outside the HF cache."""
    manifest = folder / "snapshot.json"
    if not manifest.exists() and not manifest.is_symlink():
        if not create:
            raise ValueError(f"Missing {manifest}, run atc models convert")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(canonical(dict(id=spec["repo"], sha=spec["revision"])))
        Path(tmp.name).rename(manifest)
    record = json.loads(manifest.read_bytes())
    if record.get("id") != spec["repo"] or record.get("sha") != spec["revision"]:
        raise ValueError(f"Unexpected model snapshot: {manifest}")


def verify_qwen(folder):
    check_inputs("qwen", folder)
    spec = LOCK["qwen"]
    token = json.loads((folder / "tokenizer.json").read_bytes())
    if hashlib.sha256(canonical(token)).hexdigest() != spec["tokenizer_canonical_sha256"]:
        raise ValueError("Qwen tokenizer mismatch")
    snapshot(folder, spec)
    index = json.loads((folder / "model.safetensors.index.json").read_bytes())
    if set(index["weight_map"].values()) != {"model.safetensors"}:
        raise ValueError("Unexpected Qwen shard layout")
    print("Qwen CustomVoice 8-bit: weights, codec and text tokenizer verified")


def verify_kokoro(folder, *, converting=False):
    spec = LOCK["kokoro"]
    meta = json.loads((folder / "assets.json").read_bytes())
    if (meta["version"] != "v11" or meta["revision"] != spec["revision"] or
            meta["weights"] != spec["weights"] or digest(folder / WEIGHTS["v11"]) != spec["weights"]
            or meta["original"] != spec["files"]["kokoro-v1_1-zh.pth"]["sha256"]):
        raise ValueError(f"Kokoro identity mismatch: {folder}")
    for name, expected in spec["resources"].items():
        if meta["resources"].get(name) != expected or digest(folder / name) != expected:
            raise ValueError(f"Kokoro resource mismatch: {name}")
    names = {p.stem for p in (folder / "voices").glob("*.safetensors")}
    if names != set(spec["tables"]) or names != set(meta["voices"]) or len(names) != 103:
        raise ValueError("Expected exactly the pinned 103 Kokoro voices")
    for name in sorted(names):
        table = read_table(folder, name)
        expected = spec["tables"][name]
        if (meta["voices"][name]["sha256"] != expected or
                hashlib.sha256(table.tobytes()).hexdigest() != expected):
            raise ValueError(f"Kokoro table mismatch: {name}")
    snapshot(folder, spec, create=converting)
    print("Kokoro v1.1-zh: weights, lexicons and 103 FP32 tables verified")


def convert_kokoro():
    if KOKORO.exists():
        verify_kokoro(KOKORO, converting=True)
        return
    check_inputs("english", STAGING)
    check_inputs("kokoro", STAGING)
    with tempfile.TemporaryDirectory(dir=LOCAL) as work:
        out = Path(work) / "v11"
        prepare("v11", mlx_only=True, output=out, inputs=STAGING)
        verify_kokoro(out, converting=True)
        out.rename(KOKORO)
    # Only remove import files belonging to this run, never shared cache targets.
    for group in ("kokoro", "english"):
        for name in LOCK[group]["files"]:
            (STAGING / name).unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["models", "convert", "verify"])
    p.add_argument("--model", choices=["kokoro", "qwen", "both"], default="both")
    args = p.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / "rebuild.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.model in ("kokoro", "both"):
            if STAGING.is_symlink() or (STAGING / "voices").is_symlink():
                raise ValueError("Kokoro import directories cannot be symlinks")
            if args.action == "models" and not KOKORO.exists():
                fetch("english", STAGING)
                fetch("kokoro", STAGING)
            elif args.action == "convert":
                convert_kokoro()
            else:
                verify_kokoro(KOKORO)
        if args.model in ("qwen", "both"):
            if args.action == "models":
                fetch("qwen", QWEN)
            elif args.action == "convert":
                check_inputs("qwen", QWEN)
                tokenizer(QWEN)
                snapshot(QWEN, LOCK["qwen"], create=True)
                verify_qwen(QWEN)
            else:
                verify_qwen(QWEN)


if __name__ == "__main__":
    main()

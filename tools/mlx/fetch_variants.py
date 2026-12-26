"""Fetch Qwen3-TTS MLX variants by pinned snapshot and verify the large files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from huggingface_hub import HfApi, hf_hub_download

PREFIX = "mlx-community/Qwen3-TTS-12Hz-"
ROOT = Path(".local/three-models/mlx")
PIN = "0.6B-CustomVoice-8bit"
CACHE = (
    Path.home()
    / ".cache/huggingface/hub"
    / ("models--" + (PREFIX + PIN).replace("/", "--"))
    / "snapshots"
)


REVISIONS = {
    "0.6B-Base-8bit": "50f45ef0047cde7e84c2ef04326acb8ada2436a7",
    "0.6B-CustomVoice-4bit": "08c72cad5e2fd0f41730c8bd1f28149585e46361",
    "1.7B-Base-8bit": "e7dd0585652209fa0d7783659aad4e8a324de11c",
    "1.7B-CustomVoice-4bit": "f35faf19b0cc2160865af64ecf0f22f83d335135",
    "1.7B-CustomVoice-8bit": "41d3337e8b7f2843a75841595fc14e4b9a7a4b96",
    "0.6B-CustomVoice-8bit": "049ef77fe8816b536193c0c25f9a214d17921282",
}


def fetch(variant, dry):
    api = HfApi(token=False)
    dest = ROOT / variant
    record = dest / "snapshot.json"
    rev = REVISIONS.get(variant)
    if record.exists():
        existing = json.loads(record.read_text())["sha"]
        if rev and existing != rev:
            raise ValueError(f"Existing snapshot {existing} differs from pin {rev}")
        rev = existing
    info = api.model_info(PREFIX + variant, files_metadata=True, revision=rev)
    files = {}
    for item in info.siblings:
        name = item.rfilename
        if name.endswith((".safetensors", ".json", ".txt", ".md", ".model")):
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(name)
            files[name] = {
                "bytes": item.size,
                "sha256": item.lfs.sha256 if item.lfs else None,
            }
    print(info.id, info.sha, sum(m["bytes"] for m in files.values()), flush=True)
    if dry:
        return
    dest.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps({"id": info.id, "sha": info.sha, "files": files}, indent=2)
    )
    for name, meta in files.items():
        path = dest / name
        expected = meta["sha256"]
        if not path.exists() and expected:
            for src in [*CACHE.glob("*/" + name), *ROOT.glob("*/" + name)]:
                if (
                    src.exists()
                    and src.stat().st_size == meta["bytes"]
                    and digest(src) == expected
                ):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.symlink_to(os.path.relpath(src.resolve(), path.parent))
                    print("Reusing", name, flush=True)
                    break
        if not path.is_file():
            if shutil.disk_usage(ROOT).free < 11 * 1024**3 + meta["bytes"]:
                raise OSError(
                    "Not enough space for this weight and the experiment outputs"
                )
            hf_hub_download(
                info.id, name, revision=info.sha, local_dir=dest, token=False
            )
        if path.stat().st_size != meta["bytes"] or (
            expected and digest(path) != expected
        ):
            raise ValueError("Integrity check failed: " + str(path))
    print("Verified", variant, flush=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variants",
        nargs="+",
        choices=[
            f"{size}B-{kind}-{bits}bit"
            for size in ["0.6", "1.7"]
            for kind in ["CustomVoice", "Base"]
            for bits in [4, 8]
        ],
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for variant in args.variants:
        fetch(variant, args.dry_run)

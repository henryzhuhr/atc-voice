#!/usr/bin/env python3
"""Verify a `voice-bench-coreml --download-only` receipt against the local cache and,
optionally, against the Hugging Face tree for the pinned revision.

Checks per file: size and SHA-256 of the local model/tokenizer files.
With `--check-hf` it additionally compares each file to the Hugging Face API tree at the
recorded revision:
  * LFS files: local SHA-256 == tree lfs.oid (SHA-256).
  * regular git files: git blob SHA-1 ("blob <size>\\0" + bytes) == tree oid.
It also checks that the manifest covers exactly the files the six component globs select
for the configured variant, so a partial download is visible.

Usage:
  python3 tools/coreml/verify_manifest.py --manifest results/screen/coreml/model-manifest-0.6b.json
  python3 tools/coreml/verify_manifest.py --manifest results/screen/coreml/model-manifest-0.6b.json --check-hf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

CHUNK = 4 * 1024 * 1024


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def git_blob_sha1(path: Path) -> str:
    h = hashlib.sha1()
    size = path.stat().st_size
    h.update(f"blob {size}\0".encode())
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "atc-voice-coreml-verify/1"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="JSON receipt written by --download-only")
    parser.add_argument("--check-hf", action="store_true", help="also verify content against the HF API tree at the recorded revision")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    model_root = Path(manifest["model_folder"])
    tokenizer_root = Path(manifest["tokenizer_folder"])
    failures: list[str] = []
    checked = {"model": 0, "tokenizer": 0}
    bytes_verified = 0
    hf_checked = 0

    # --- Local file sizes + SHA-256 ---
    model_paths: set[str] = set()
    for item in manifest["model_files"]:
        path = model_root / item["path"]
        model_paths.add(item["path"])
        if not path.is_file():
            failures.append(f"missing model file: {path}")
            continue
        digest, size = sha256_file(path)
        if size != item["size_bytes"]:
            failures.append(f"size mismatch {item['path']}: {size} != {item['size_bytes']}")
        if digest != item["sha256"]:
            failures.append(f"sha256 mismatch {item['path']}: {digest} != {item['sha256']}")
        checked["model"] += 1
        bytes_verified += size

    tokenizer_paths: set[str] = set()
    for item in manifest["tokenizer_files"]:
        name = item["path"].removeprefix("tokenizer/")
        path = tokenizer_root / name
        tokenizer_paths.add(name)
        if not path.is_file():
            failures.append(f"missing tokenizer file: {path}")
            continue
        digest, size = sha256_file(path)
        if size != item["size_bytes"]:
            failures.append(f"size mismatch tokenizer/{name}: {size} != {item['size_bytes']}")
        if digest != item["sha256"]:
            failures.append(f"sha256 mismatch tokenizer/{name}: {digest} != {item['sha256']}")
        checked["tokenizer"] += 1
        bytes_verified += size

    print(f"local manifest check: model={checked['model']}/{len(manifest['model_files'])} "
          f"tokenizer={checked['tokenizer']}/{len(manifest['tokenizer_files'])} "
          f"bytes={bytes_verified} ({bytes_verified / 2**30:.3f} GiB)")

    # --- Manifest digest ---
    lines = []
    for item in sorted(manifest["model_files"], key=lambda x: x["path"]):
        lines.append(f"{item['sha256']}  {item['path']}\n")
    digest = hashlib.sha256("".join(lines).encode()).hexdigest()
    if digest != manifest["model_manifest_sha256"]:
        failures.append(f"manifest_sha256 mismatch: recomputed {digest} != {manifest['model_manifest_sha256']}")
    else:
        print(f"model manifest digest verified: {digest}")

    # --- Optional HF cross-check at the recorded revisions ---
    if args.check_hf:
        repo = manifest["model_repo"]
        revision = manifest["model_revision"]
        url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
        tree = fetch_json(url, args.timeout)
        tree_files = {entry["path"]: entry for entry in tree if entry.get("type") == "file"}
        component_variants = manifest["component_variants"]
        version_dir = manifest["model_version_dir"]
        prefixes = [f"qwen3_tts/{component}/{version_dir}/{variant}/" for component, variant in component_variants.items()]
        expected = {p for p in tree_files if any(p.startswith(prefix) for prefix in prefixes)}
        missing = sorted(expected - model_paths)
        extra = sorted(model_paths - expected)
        if missing:
            failures.append(f"HF revision {revision} has {len(missing)} model files not in the manifest: {missing[:5]}")
        if extra:
            failures.append(f"manifest lists {len(extra)} model files absent from HF revision {revision}: {extra[:5]}")

        def check_tree_entry(path: str, entry: dict, local: Path) -> None:
            nonlocal hf_checked
            if entry.get("size") is not None and local.stat().st_size != entry["size"]:
                failures.append(f"HF size mismatch {path}: local {local.stat().st_size} != {entry['size']}")
                return
            lfs = entry.get("lfs")
            if lfs and "oid" in lfs:
                if sha256_file(local)[0] != lfs["oid"]:
                    failures.append(f"HF LFS sha256 mismatch {path}")
                    return
            else:
                oid = entry.get("oid")
                if oid and git_blob_sha1(local) != oid:
                    failures.append(f"HF git blob sha1 mismatch {path}: {git_blob_sha1(local)} != {oid}")
                    return
            hf_checked += 1

        for item in manifest["model_files"]:
            entry = tree_files.get(item["path"])
            if entry is None:
                continue  # already reported as extra/coverage failure
            check_tree_entry(item["path"], entry, model_root / item["path"])

        tok_repo = manifest["tokenizer_repo"]
        tok_rev = manifest["tokenizer_revision"]
        tok_url = f"https://huggingface.co/api/models/{tok_repo}/tree/{tok_rev}?recursive=true"
        tok_tree = fetch_json(tok_url, args.timeout)
        tok_files = {entry["path"]: entry for entry in tok_tree if entry.get("type") == "file"}
        for name in sorted(tokenizer_paths):
            entry = tok_files.get(name)
            if entry is None:
                failures.append(f"tokenizer file {name} not found in {tok_repo}@{tok_rev}")
                continue
            check_tree_entry(f"tokenizer/{name}", entry, tokenizer_root / name)
        print(f"HF cross-check: model {repo}@{revision}, tokenizer {tok_repo}@{tok_rev}, files verified={hf_checked}")

    if failures:
        print(f"\nFAILED: {len(failures)} problem(s)")
        for item in failures[:50]:
            print(f"  - {item}")
        return 1
    print("\nOK: manifest, local files" + (" and HF revision content" if args.check_hf else "") + " all match")
    return 0


if __name__ == "__main__":
    sys.exit(main())

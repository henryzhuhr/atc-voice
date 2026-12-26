#!/usr/bin/env python3
"""Fast parallel ModelScope downloader for local voice-demo models."""
import concurrent.futures
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


MODELS = [
    ("mlx-community/Kokoro-82M-bf16", ".local/demo-models/kokoro-82m-bf16", [".pt"]),
    ("mlx-community/OmniVoice-bf16", ".local/demo-models/omnivoice-bf16", []),
    ("mlx-community/VoxCPM2-8bit", ".local/demo-models/voxcpm2-8bit", []),
    ("mlx-community/Chatterbox-TTS-fp16", ".local/demo-models/chatterbox-tts-fp16", []),
    ("mlx-community/orpheus-3b-0.1-ft-4bit", ".local/demo-models/orpheus-3b-0.1-ft-4bit", []),
    (
        "mlx-community/snac_24khz",
        os.path.expanduser("~/.cache/huggingface/hub/mlx-audio/mlx-community_snac_24khz"),
        [],
    ),
    ("mlx-community/fish-audio-s2-pro-8bit", ".local/demo-models/fish-audio-s2-pro-8bit", []),
]

UA = "Mozilla/5.0"


def list_repo_files(repo: str):
    url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=True&PageSize=300"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    data = json.loads(urllib.request.urlopen(req, timeout=20).read())
    return [f for f in data.get("Data", {}).get("Files", []) if f.get("Type") == "blob"]


def download_range(url: str, start: int, end: int, part_path: Path, offset: int):
    last_err = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            with open(part_path, "r+b") as f:
                f.seek(offset)
                f.write(data)
            return
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


def download_file(repo: str, rel_path: str, size: int, dest_root: Path):
    dest = dest_root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and size > 0 and dest.stat().st_size == size:
        return False

    encoded = urllib.parse.quote(rel_path, safe="/")
    url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{encoded}"
    part = dest.with_name(dest.name + ".part")

    if size <= 16 * 1024 * 1024:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as f:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(part, dest)
        return True

    # Parallel 8-chunk Range download for large weight files
    with open(part, "wb") as f:
        f.truncate(size)
    chunk_size = 8 * 1024 * 1024
    ranges = []
    pos = 0
    while pos < size:
        end = min(size - 1, pos + chunk_size - 1)
        ranges.append((pos, end))
        pos = end + 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_range, url, s, e, part, s) for s, e in ranges]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if part.stat().st_size != size:
        raise RuntimeError(f"Size mismatch for {dest}: {part.stat().st_size} != {size}")
    os.replace(part, dest)
    return True


def main():
    for repo, dest_str, ignore_suffixes in MODELS:
        t0 = time.time()
        dest_root = Path(dest_str)
        dest_root.mkdir(parents=True, exist_ok=True)
        files = list_repo_files(repo)
        downloaded = 0
        total_bytes = 0
        for f in files:
            rel = f["Path"]
            sz = int(f.get("Size", 0) or 0)
            if any(rel.endswith(suf) for suf in ignore_suffixes):
                continue
            total_bytes += sz
            if download_file(repo, rel, sz, dest_root):
                downloaded += 1
        print(
            f"DONE {repo} -> {dest_root} ({total_bytes/1e9:.2f} GB, {downloaded} new files) in {time.time()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

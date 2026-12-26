#!/usr/bin/env python3
"""Download minimal inference files for CosyVoice2-0.5B and Fun-CosyVoice3-0.5B-2512 from ModelScope."""
import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path

CV2_FILES = [
    "cosyvoice2.yaml",
    "llm.pt",
    "flow.pt",
    "hift.pt",
    "campplus.onnx",
    "speech_tokenizer_v2.onnx",
    "CosyVoice-BlankEN/config.json",
    "CosyVoice-BlankEN/tokenizer_config.json",
    "CosyVoice-BlankEN/vocab.json",
    "CosyVoice-BlankEN/merges.txt",
]

CV3_FILES = [
    "cosyvoice3.yaml",
    "llm.rl.pt",
    "flow.pt",
    "hift.pt",
    "speech_tokenizer_v3.onnx",
]

SHARED_FROM_CV2 = [
    "campplus.onnx",
    "CosyVoice-BlankEN/config.json",
    "CosyVoice-BlankEN/tokenizer_config.json",
    "CosyVoice-BlankEN/vocab.json",
    "CosyVoice-BlankEN/merges.txt",
]


def download_file(repo: str, rel_path: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[SKIP] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{rel_path}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length", "0"))
                done = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
            tmp.rename(dst)
            print(f"[OK] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as e:
            print(f"[WARN] {rel_path} attempt {attempt} failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}")


def main():
    cv2_dir = Path(".local/demo-models/cosyvoice2-0.5b")
    cv3_dir = Path(".local/demo-models/cosyvoice3-0.5b")

    tasks = [("iic/CosyVoice2-0.5B", p, cv2_dir / p) for p in CV2_FILES]
    tasks += [("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", p, cv3_dir / p) for p in CV3_FILES]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(download_file, r, p, d) for r, p, d in tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    for rel in SHARED_FROM_CV2:
        src = cv2_dir / rel
        dst = cv3_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            print(f"[LINK] {dst} -> {src}")


if __name__ == "__main__":
    main()

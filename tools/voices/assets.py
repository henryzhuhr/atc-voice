"""Create a matched Kokoro asset folder from local, pinned source files.

No training code or source .pt file is needed by the native runners.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

PINS = {
    "kokoro": ("hexgrad/Kokoro-82M-v1.1-zh", "01e7505bd6a7a2ac4975463114c3a7650a9f7218", "kokoro-v1_1-zh.pth"),
}
ROOT = Path(".local/kokoro-voices/upstream")

LOCAL = ROOT.parent
OLD = Path(".local/demo-models/kokoro-82m-bf16")
WORDS = Path(".local/cpu/models/kokoro-int8-multi-lang-v1_0")
RESULTS = Path("results/kokoro-voices")
WEIGHTS = {"v10": "kokoro-v1_0.safetensors", "v11": "kokoro-v1_1-zh.safetensors"}
# Recorded from the verified v1.0 / v1.1-zh pair. Do not require a second
# checkpoint just to compare the names and dimensions of the 548 tensors.
LAYOUT = "c1f19b558fc08d9490a83637f3164dc1dccc305a63371a40a77f4535b5361ec9"
VOCAB = """国航 东航 南航 海航 川航 跑道 可以 起飞 复飞 落地 进近 海压 保持 爬升 航向 右转 左转
外等待 等待 地面风 每秒 联系 塔台 地面 滑行 高度 收到 前方 飞行 离场 下降 到达 塔台 机场
风速 风向 标准 立即 脱离 左 右 中 至 米 千 每 秒 点 洞 幺 两 三 四 五 六 拐 八 九 零 一 二 七"""


def valid(path, record):
    if not path.is_file() or path.stat().st_size != record["size"]:
        return False
    if "lfs" in record:
        with path.open("rb") as fp:
            return hashlib.file_digest(fp, "sha256").hexdigest() == record["lfs"]["sha256"]
    # Git blob identity for small metadata files.
    return hashlib.sha1(f"blob {record['size']}\0".encode() + path.read_bytes()).hexdigest() == record["blobId"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link(source, target):
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if not source.exists():
        raise FileNotFoundError(source)
    target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def zh_lexicon(dest, vocab):
    sys.path.insert(0, str(LOCAL / "g2p"))
    from misaki.zh import ZHG2P
    g2p = ZHG2P(version="1.1")
    words = set(VOCAB.split()) | set("".join(VOCAB.split()))
    lexicon = {}
    for word in sorted(words):
        reading = g2p(word)[0].replace(" ", "")
        if not reading or set(reading) - vocab.keys():
            raise ValueError((word, reading))
        lexicon[word] = reading
    (dest / "lexicon-zh.txt").write_text("".join(f"{w} {r}\n" for w, r in lexicon.items()))


def check(voice):
    if not re.fullmatch("[a-zA-Z0-9_]+", voice):
        raise ValueError(f"Unsupported voice name {voice}")


def read_table(root, voice):
    check(voice)
    with safe_open(root / "voices" / f"{voice}.safetensors", framework="np") as f:
        table = f.get_tensor("voice")
    if table.dtype != np.float32 or table.shape not in ((510, 1, 256), (510, 256)) or not np.isfinite(table).all():
        raise ValueError(f"Invalid voice {voice}")
    raw = root / "kokoro_voices" / f"{voice}.bin"
    if raw.parent.is_dir() and raw.read_bytes() != table.astype("<f4").tobytes():
        raise ValueError(f"Conflicting Core AI / MLX voice {voice}")
    return table.reshape(510, 256)


def save_table(root, name, table):
    check(name)
    table = np.asarray(table, dtype="<f4", order="C")
    if table.shape not in ((510, 1, 256), (510, 256)) or not np.isfinite(table).all():
        raise ValueError((name, table.shape))
    path = root / "voices" / f"{name}.safetensors"
    raw = root / "kokoro_voices" / f"{name}.bin"
    if not (raw.exists() or path.exists()):
        save_file({"voice": table.reshape(510, 1, 256)}, path)
        if raw.parent.is_dir():
            raw.write_bytes(table.tobytes())
    if not np.array_equal(read_table(root, name), table.reshape(510, 256)):
        raise ValueError(f"Cannot replace different voice {name}")
    return dict(sha256=hashlib.sha256(table.tobytes()).hexdigest(), safetensors=digest(path), bytes=table.nbytes,
                distinct_rows=len(np.unique(table.reshape(510, 256), axis=0)))


def convert(source, dest):
    import torch
    from safetensors.torch import save_file as save_tensors
    torch.set_num_threads(2)
    grouped = torch.load(source, map_location="cpu", weights_only=True)
    weights = {f"{group}.{k.removeprefix('module.')}": v for group, layer in grouped.items()
               for k, v in layer.items()}
    # Compare all 548 names and shapes with the existing architecture. A change
    # to any predictor, generator or embedding requires an explicit remapping.
    layout = json.dumps({k: list(v.shape) for k, v in weights.items()}, sort_keys=True)
    if len(weights) != 548 or hashlib.sha256(layout.encode()).hexdigest() != LAYOUT:
        raise ValueError("Incompatible tensor names or shapes")
    for key, value in weights.items():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError((key, value.shape, value.dtype))
    if not dest.exists():
        save_tensors(weights, dest)
    with safe_open(dest, framework="pt") as f:
        if set(f.keys()) != set(weights) or not all(torch.equal(f.get_tensor(k), v) for k, v in weights.items()):
            raise ValueError("weight round trip failed")
    print(f"Verified {len(weights)} tensors")


def prepare(version, graph_only=False, partial=False, mlx_only=False):
    root = LOCAL / version
    if mlx_only and (graph_only or partial or version != "v11"):
        raise ValueError("Use --mlx-only on a complete v11 source")
    for sub in (["voices"] if mlx_only else ["voices", "kokoro_voices"]):
        (root / sub).mkdir(exist_ok=True, parents=True)
    new = version == "v11"
    src = ROOT / "kokoro" if new else OLD
    weights = root / WEIGHTS[version]
    if new:
        import torch
        torch.set_num_threads(2)
        meta = json.loads((ROOT / "Kokoro-82M-v1.1-zh.json").read_bytes())
        if meta["sha"] != PINS["kokoro"][1]:
            raise ValueError("revision changed")
        records = {e["rfilename"]: e for e in meta["siblings"]}
        def checked(name):
            p = src / name
            if not valid(p, records[name]):
                raise ValueError(f"Unverified upstream asset {name}")
            return p
        source = checked(PINS["kokoro"][2])
        checked("config.json")
        convert(source, weights)
        voice_files = sorted((src / "voices").glob("*.pt"))
        if len(voice_files) != 103 and not (graph_only or partial):
            raise ValueError("Incomplete voice set")
        if not graph_only and not mlx_only:
            for part in ("encoder", "decoder"):
                filename = f"kokoro_{part}.aimodel"
                link(LOCAL / "graphs" / f"{version}-{part}" / filename, root / filename)
    else:
        source = OLD / WEIGHTS[version]
        link(source, weights)
        voice_files = sorted((src / "voices").glob("z*.safetensors"))
        if len(voice_files) != 8:
            raise ValueError("Incomplete v1.0 Chinese voice set")
        for part in ("encoder", "decoder"):
            suffix = "-decoder" if part == "decoder" else ""
            fname = f"kokoro_{part}.aimodel"
            link(Path(".local/coreai") / f"kokoro-masked{suffix}" / fname, root / fname)
    cfg = json.loads((src / "config.json").read_bytes())
    if new != ("ㄅ" in cfg["vocab"]):
        raise ValueError("Mismatched version and vocabulary")
    shutil.copyfile(src / "config.json", root / "config.json")
    (root / "kokoro_vocab.json").write_text(json.dumps(cfg["vocab"], ensure_ascii=False))
    english = root / "lexicon-us-en.txt"
    if WORDS.joinpath("lexicon-us-en.txt").is_file():
        shutil.copyfile(WORDS / "lexicon-us-en.txt", english)
    elif not english.is_file():
        raise FileNotFoundError("Provide the US English Kokoro lexicon at " + str(english))
    shutil.copyfile("tools/cpu/lexicon-supplement.txt", root / "lexicon-supplement.txt")
    if new:
        zh_lexicon(root, cfg["vocab"])
    else:
        shutil.copyfile(WORDS / "lexicon-zh.txt", root / "lexicon-zh.txt")
    info = dict(version=version, source=str(source), revision=PINS["kokoro"][1] if new else "local-v1_0",
                weights=digest(weights), original=digest(source), voices={},
                resources={p.name: digest(p) for p in [root / "config.json", root / "kokoro_vocab.json",
                                                       *sorted(root.glob("lexicon*.txt"))]})
    for vf in voice_files:
        if new:
            checked(f"voices/{vf.name}")
            table = torch.load(vf, map_location="cpu", weights_only=True).numpy()
        else:
            with safe_open(vf, framework="np") as f:
                table = f.get_tensor("voice")
        info["voices"][vf.stem] = dict(source=digest(vf), **save_table(root, vf.stem, table))
    for graph in ([] if mlx_only else sorted(root.glob("*.aimodel"))):
        info["resources"].update({str(p.relative_to(root)): digest(p) for p in graph.rglob("*") if p.is_file()})
    if not graph_only and not partial:
        info["runtime"] = "mlx" if mlx_only else "coreai+mlx"
        if not mlx_only and len([r for r in info["resources"] if r.endswith("/main.hash")]) != 2:
            raise ValueError("Both native graphs must be present for sealing")
        (root / "assets.json").write_text(json.dumps(info, indent=2) + "\n")
        target = RESULTS / "inputs" / (version + ("-mlx.json" if mlx_only else ".json"))
        if target.exists() and digest(target) != digest(root / "assets.json"):
            raise FileExistsError(f"Refusing to replace an earlier manifest {target}")
        if not target.exists():
            shutil.copyfile(root / "assets.json", target)
    print(root, "weights", info["weights"], "voices", len(info["voices"]), "resources", len(info["resources"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("version", choices=WEIGHTS)
    cli.add_argument("--graph-only", action="store_true", help="prepare before exporting native graphs")
    cli.add_argument("--partial", action="store_true", help="test a subset before sealing")
    cli.add_argument("--mlx-only", action="store_true", help="skip raw voice copies and Core AI graphs")
    prepare(**vars(cli.parse_args()))

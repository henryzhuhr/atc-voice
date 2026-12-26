#!/usr/bin/env python3
"""Run a reproducible, serial VoiceBench campaign. Each run gets a fresh directory."""

import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import watch

ROOT = Path("results/three-models/bench")
CORPUS = Path("Resources/corpus.v1.json")
WARM = "Z1,E1,Z4"


def parameters(model, options):
    if model == "mlx":
        p = {"engine": "upstream", "streaming_interval": "0.32"}
        if "ref_audio" not in options:
            p["voice"] = "Vivian"
    elif model == "kokoro-mlx":
        p = {
            "model": "kokoro",
            "voice": "zm_yunxi",
            "model_path": ".local/demo-models/kokoro-82m-bf16",
            "pronunciation": "atc",
        }
    elif model == "coreml":
        p = dict(
            model="0.6b",
            voice="vivian",
            compute="all",
            speech_decoder_mode="latency",
            multi_code_decoder_mode="stepped",
            prompt_cache="multi",
            prewarm="false",
        )
    elif model == "kokoro":
        p = {
            "model": model,
            "voice": "zm_yunxi",
            "compute": "cpu",
            "pronunciation": "atc",
            "segmentation": "automatic",
            "trim": "true",
        }
    elif model == "qwen3":
        p = {
            "model": model,
            "voice": "Vivian",
            "compute": "auto",
            "temperature": "0",
            "base_dir": ".local/coreai/qwen3-v3-mixed",
        }
    elif model in ("cosyvoice2", "cosyvoice3"):
        voice = options.get("voice", "donor")
        p = {
            "model": model,
            "voice": voice,
            "compute": "auto",
            "steps": "10",
            "refs_dir": f".local/three-models/refs-{model[-1]}-{voice}",
        }
    else:
        raise ValueError(model)
    if "model" in options:
        raise ValueError("Use the model argument")
    p.update(options)
    return p


def run(args, argv):
    corpus = json.loads(args.corpus.read_text())
    phase = args.phase
    if args.ids:
        ids = args.ids.split(",")
    elif phase == "screen":
        ids = corpus["prescreen"]
    elif phase == "cold":
        ids = ["Z1"]
    elif phase == "alternating":
        ids = corpus["alternatingOrder"]
    else:
        ids = [e["id"] for e in corpus["entries"]]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not set(ids) <= {e["id"] for e in corpus["entries"]}
    ):
        raise ValueError("Unknown, empty or repeated sample IDs")
    if phase == "cold" and (args.rounds != 1 or ids != ["Z1"] or args.baseline):
        raise ValueError("Cold start requires a single Z1 on a fresh process")
    options = dict(s.split("=", 1) for s in args.param)
    if len(options) != len(args.param):
        raise ValueError("Duplicate backend key")
    params = parameters(args.model, options)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.name):
        raise ValueError("Choose a unique run name without path components")
    backend = {"mlx": "mlx", "kokoro-mlx": "mlx", "coreml": "coreml"}.get(args.model, "coreai")
    binary = Path(".build/release/voice-bench-" + backend)
    out = args.root / args.name
    config = dict(
        runID=args.name,
        configID=args.name,
        outputDir=str(out),
        corpusPath=str(args.corpus),
        sampleIDs=ids,
        phase=phase,
        round=0,
        attempt=1,
        seedGroup=args.seed_group,
        stream=args.stream,
        timeoutSeconds=args.timeout,
        simulated=False,
        backendName=backend,
        backendConfig=params,
        loadCondition="render" if args.baseline else "none",
        extra={"corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest()},
    )
    out.mkdir(parents=True, exist_ok=False)
    path = out / "run.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    cmd = [str(binary), "--config", str(path), "--rounds", str(args.rounds)]
    if phase != "cold" and not args.no_warmup:
        cmd += ["--warmup-ids", WARM]
    timeout = args.startup_timeout + args.timeout * (len(ids) * args.rounds + 3) + 6
    limits = [args.startup_timeout, args.timeout, timeout, args.max_rss_mib]
    if args.baseline:
        cmd = [
            sys.executable,
            "tools/render/run.py",
            "--config",
            str(args.render_config),
            "--out",
            str(out / "render"),
            "--baseline",
            str(args.baseline),
            "--sentences",
            str(out / "sentences.csv"),
            "--timeout",
            str(int(timeout + 6)),
            "--",
            sys.executable,
            "tools/bench/watch.py",
            "--max-footprint-mib",
            str(args.max_footprint_mib),
            str(out),
            *map(str, limits),
            *cmd,
        ]
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (
        (out / "stdout.log").open("w") as stdout,
        (out / "stderr.log").open("w") as stderr,
    ):
        start = time.monotonic_ns()
        io = dict(stdout=stdout, stderr=stderr, env=env)
        if args.baseline:
            code = subprocess.run(cmd, **io).returncode
        else:
            code = watch.run(
                cmd, out, *limits, max_footprint_mib=args.max_footprint_mib, **io
            )
            start = json.loads((out / "watch.json").read_text())["start_ns"]
        elapsed = (time.monotonic_ns() - start) / 1e6
    rows, warmup = [], []
    if (out / "sentences.csv").exists():
        with (out / "sentences.csv").open() as f:
            for r in csv.DictReader(f):
                (warmup if r["phase"] == "warmup" else rows).append(r)
    warm_ids = [] if phase == "cold" or args.no_warmup else WARM.split(",")
    warmed = [r["sample_id"] for r in warmup] == warm_ids and all(
        r["status"] == "ok" for r in warmup
    )
    complete = [(int(r["round"]), r["sample_id"]) for r in rows] == [
        (i, s) for i in range(args.rounds) for s in ids
    ]
    ok = sum(r["status"] == "ok" for r in rows)
    info = {
        "cmd": cmd,
        "argv": argv,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "started_utc": stamp,
        "elapsed_ms": elapsed,
        "exit": code,
        "expected": len(ids) * args.rounds,
        "recorded": len(rows),
        "ok": ok,
        "complete": complete,
        "warmup_ok": warmed,
        "timeout_s": timeout,
        "process_start_ns": start,
    }
    if phase == "cold" and complete and ok and rows[0].get("end_uptime_ns"):
        cold = (int(rows[0]["end_uptime_ns"]) - start) / 1e6
        if 0 < cold <= elapsed:
            info["cold_pcm_ms"] = cold
    (out / "process.json").write_text(json.dumps(info, indent=2))
    print(
        args.name,
        f"{ok}/{info['expected']} ok, rc={code}, {elapsed / 1000:.2f}s",
        flush=True,
    )
    if code or not complete or ok != len(rows) or not warmed:
        print((out / "stderr.log").read_text(errors="replace")[-850:], file=sys.stderr)
        return 1
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "model",
        choices=["kokoro", "kokoro-mlx", "qwen3", "cosyvoice2", "cosyvoice3", "mlx", "coreml"],
    )
    ap.add_argument("name")
    ap.add_argument(
        "-p",
        "--param",
        action="append",
        default=[],
        help="backend key=value, repeatable",
    )
    ap.add_argument(
        "--phase",
        choices=["screen", "formal", "cold", "alternating", "sustained"],
        default="screen",
    )
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--ids")
    ap.add_argument("--seed-group", choices=["fixed", "variable"], default="fixed")
    ap.add_argument("--timeout", type=float, default=90)
    ap.add_argument("--startup-timeout", type=float, default=120)
    ap.add_argument("--max-rss-mib", type=int, default=8192)
    ap.add_argument(
        "--max-footprint-mib",
        type=int,
        default=watch.DEFAULT_MAX_FOOTPRINT_MIB,
        help="macOS child process physical footprint limit in MiB (default %(default)s)",
    )
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument(
        "--baseline", type=Path, help="Wrap native process with render probe"
    )
    ap.add_argument(
        "--render-config",
        type=Path,
        default=Path("results/render/calibration/config.json"),
    )
    return ap


def parse_args(argv):
    opts = parser().parse_args(argv)
    if (
        opts.rounds < 1
        or not 0 < opts.timeout <= 3600
        or not 0 < opts.startup_timeout <= 3600
        or opts.max_rss_mib < 1
        or opts.max_footprint_mib < 1
    ):
        raise SystemExit("Check rounds, timeouts and memory limits")
    return opts


if __name__ == "__main__":
    sys.exit(run(parse_args(sys.argv[1:]), sys.argv[1:]))

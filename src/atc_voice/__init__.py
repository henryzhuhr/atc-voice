"""Project commands for the atc-voice checkout."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys


def parser():
    cli = argparse.ArgumentParser(prog="atc", description=__doc__)
    commands = cli.add_subparsers(dest="task", required=True)

    def add(task, description):
        return commands.add_parser(task, help=description, description=description)

    def select(cmd):
        cmd.add_argument("--model", choices=("kokoro", "qwen", "both"), default="both")

    add("doctor", "Check the Mac and Apple toolchain")
    add("setup", "Check the toolchain and resolve pinned Swift packages")
    models = add("models", "Manage pinned model files")
    actions = models.add_subparsers(dest="action", required=True)
    for action, description in (("download", "Fetch missing source files"),
                                ("convert", "Prepare MLX resources offline"),
                                ("verify", "Verify prepared assets offline")):
        select(actions.add_parser(action, help=description))
    add("test", "Run offline Python tests")
    add("build", "Build the Release SwiftPM products and check Metal")
    add("demo", "Serve the workbench on 127.0.0.1:8765")
    add("coreai", "Export optional Kokoro Core AI graphs")
    add("corpus", "Prepare sealed prompts and pronunciations")
    bench = add("benchmark", "Run two bilingual smoke prompts per model")
    select(bench)
    controls = add("controls", "Generate synthetic Kokoro reference controls")
    train = add("train", "Fit a Kokoro voice with the base model frozen")
    for cmd in (controls, train, bench):
        cmd.add_argument("--run", help="New run name (default: timestamp)")
    for cmd in (controls, train):
        cmd.add_argument("--target", default="zf_099")
        cmd.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    train.add_argument("--mode", choices=("acoustic", "shared", "delta"), default="acoustic")
    train.add_argument("--controls", required=True)
    train.add_argument("--seed", type=int, help="Sampling seed validated by adapt.py")
    train.add_argument("--seconds", type=int, choices=(10, 60, 300), help="Reference audio budget")
    train.add_argument("--languages", choices=("ZE", "Z", "E"), help="Reference languages")
    train.add_argument("--steps", type=int, choices=range(50, 501, 50), default=50,
                       help="Cumulative training budget")
    train.add_argument("--resume", metavar="RUN")
    train.add_argument("--check-replay", metavar="RUN")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.task == "train" and args.check_replay and not args.resume:
        cli.error("--check-replay requires --resume")
    if not (Path("Package.swift").is_file() and Path("tools/voices/guard.py").is_file()):
        cli.error("Run from the atc-voice repository root")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    python = sys.executable
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run = getattr(args, "run", None) or "run_" + stamp

    def execute(*cmd):
        return subprocess.run(cmd, env=env).returncode

    def guarded(*cmd, strict=True):
        log = f"results/kokoro-voices/env/{stamp}_{args.task}.jsonl"
        flags = ["--strict"] if strict else []
        if not strict:
            cmd = ("/usr/sbin/taskpolicy", "-b", "/usr/bin/nice", "-n", "15", *cmd)
        return execute(python, "tools/voices/guard.py", *flags, "--out", log,
                       "--mib", "4096", "--seconds", "1800", *cmd)

    if args.task in ("doctor", "setup"):
        status = execute("tools/voices/setup.sh", "doctor")
        if status or args.task == "doctor":
            return status
        return execute("tools/voices/setup.sh", "swift")
    if args.task == "test":
        for directory in ("tools/voices", "tools/bench"):
            status = execute(python, "-m", "unittest", "discover", "-s", directory)
            if status:
                return status
        return 0
    if args.task == "models":
        action = "models" if args.action == "download" else args.action
        cmd = (python, "tools/voices/rebuild.py", action, "--model", args.model)
        if args.action == "verify":
            return execute(*cmd)
        return guarded(*cmd, strict=args.action != "download")
    if args.task == "demo":
        return guarded(".build/release/voice-demo", "--host", "127.0.0.1", "--port", "8765")
    if args.task in ("controls", "train"):
        options = ["--device", args.device]
        if args.task == "train":
            options.extend(["--controls", args.controls, "--steps", str(args.steps)])
            for key in ("seed", "seconds", "languages"):
                value = getattr(args, key)
                if value is not None:
                    options.extend(["--" + key, str(value)])
            if args.resume:
                options.extend(["--resume", args.resume])
            if args.check_replay:
                options.extend(["--check-replay", args.check_replay])
        return guarded(python, "tools/voices/adapt.py", run, args.target,
                       getattr(args, "mode", "controls"), *options)
    options = ["--model", args.model, "--run", run] if args.task == "benchmark" else []
    return guarded(python, "tools/voices/workflow.py", args.task, *options)

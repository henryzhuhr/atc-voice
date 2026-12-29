"""Small numerical checkpoints for a single trainable vector. No pickle or model weights."""
import hashlib
import json
import random

import numpy as np

from assets import digest

FIELDS = ("vector", "exp_avg", "exp_avg_sq")


def schedule(items, seed, steps):
    rng = random.Random(seed)
    order = []
    for _ in range(steps):
        if not order:
            order = list(items)
            rng.shuffle(order)
        yield order.pop()


def arrays(path, step, count, *, include_best=False):
    keys = (*FIELDS, "best_vector") if include_best else FIELDS
    with np.load(path, allow_pickle=False) as data:
        index = data["step"]
        if index.shape != () or index.dtype != np.int64 or index.item() != step:
            raise ValueError(f"Invalid optimizer step in {path}")
        values = {k: data[k] for k in keys}
    for k, value in values.items():
        if (value.shape != (count,) or value.dtype != np.float32
                or not np.isfinite(value).all() or (k == "exp_avg_sq" and (value < 0).any())):
            raise ValueError(f"Invalid {k} in {path}")
    return values


def save_progress(out, step, values, metadata):
    # Commit the pointer last. If the guard stops a write, the last checkpoint
    # and its prefix in training.jsonl still form a consistent pair.
    dest = out / f"progress_{step:03d}.npz"
    temp = dest.with_suffix(".tmp")
    with temp.open("xb") as stream:
        np.savez(stream, step=step, **values)
    temp.replace(dest)
    details = dict(metadata, step=step, snapshot_sha=digest(dest),
                   log_sha=digest(out / "training.jsonl"))
    temp = out / "progress.tmp"
    temp.write_text(json.dumps(details, allow_nan=False, indent=2) + "\n")
    temp.replace(out / "progress.json")


def resume_progress(source, settings, plan, expected_replay):
    pointer = source / "progress.json"
    legacy = not pointer.is_file()
    if legacy:
        # The original study wrote bare arrays. Only the independently audited
        # snapshot can be imported, and the next ten updates must be replayed.
        if not expected_replay or not (source / "result.json").is_file():
            raise ValueError("No committed progress.json; old audited runs require --check-replay")
        manifest = source.parent.parent / "quality/resume_guard_summary.json"
        summary = json.loads(manifest.read_bytes())
        meta = json.loads((source / "result.json").read_bytes())
        step = meta["steps"]
        for item, folder, index in [(summary["last_validated"], source, step),
                                    (summary["unvalidated_snapshot"], expected_replay, step+10)]:
            path = folder / f"progress_{index:03d}.npz"
            if (item["step"] != index or path.relative_to(source.parent.parent).as_posix() != item["path"]
                    or digest(path) != item["sha256"]):
                raise ValueError("Legacy checkpoint does not match the audited manifest")
        for key, val in settings.items():
            if key not in ("inputs_sha", "base_sha", "initial_sha") and meta.get(key) != val:
                raise ValueError(f"Legacy checkpoint differs at {key}")
    else:
        meta = json.loads(pointer.read_bytes())
        if meta["settings"] != settings:
            raise ValueError("Checkpoint does not match the current experiment")
        step = meta["step"]
    if type(step) is not int or step < 10 or step % 10 or step > len(plan):
        raise ValueError("Checkpoint outside the requested step budget")
    path = source / f"progress_{step:03d}.npz"
    if not legacy and digest(path) != meta["snapshot_sha"]:
        raise ValueError("Checkpoint hash mismatch")
    values = arrays(path, step, settings["parameters"], include_best=not legacy)
    if legacy:
        values["best_vector"] = np.load(source / "vector.npy", allow_pickle=False)
    with (source / "training.jsonl").open("rb") as stream:
        prefix = b"".join(stream.readline() for _ in range(step))
    if not legacy and hashlib.sha256(prefix).hexdigest() != meta["log_sha"]:
        raise ValueError("Checkpoint log mismatch")
    rows = [json.loads(line) for line in prefix.splitlines()]
    if (len(rows) != step or not prefix.endswith(b"\n") or
            any(row["step"] != i or row["item"] != plan[i-1] for i, row in enumerate(rows, 1))):
        raise ValueError("Training sequence changed")
    history = meta["history"]
    if ([h["step"] for h in history] != list(range(0, step+1, 50))
            or any(h != dict(step=h["step"], **rows[h["step"]-1]["validation"]) for h in history[1:])):
        raise ValueError("Inconsistent validation history")
    best = history[0]
    for row in history:
        if not np.isfinite([row[k] for k in ("zh", "en", "mean")]).all():
            raise ValueError("Invalid validation metric")
        if row["mean"] < best["mean"] - 1.e-7:
            best = row
    if best["step"] != meta["best_step"] or history[-1]["step"] - best["step"] >= 150:
        raise ValueError("Invalid best step or early stopping already reached")
    return meta, values, prefix, step


def check_replay(values, expected):
    diff = {k: float(np.max(np.abs(values[k] - expected[k]))) for k in FIELDS}
    if any(diff.values()):
        raise ValueError(f"Checkpoint replay mismatch: {diff}")
    return diff

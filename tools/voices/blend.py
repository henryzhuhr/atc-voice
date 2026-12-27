"""Verify interpolation including both endpoints. Keep just the blend recipe."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from assets import LOCAL, RESULTS, check, read_table, save_table
from corpus import save
from scan import verify


def interpolate(a, b, alpha, width):
    if width not in (128, 256) or alpha not in (0, .25, .5, .75, 1):
        raise ValueError("Unsupported interpolation setting")
    if a.shape != (510, 256) or b.shape != a.shape or a.dtype != np.float32 or b.dtype != a.dtype:
        raise ValueError("Use matched full FP32 tables")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite voice")
    out = a.copy()
    if alpha == 1:
        out[:, :width] = b[:, :width]
    elif alpha:
        out[:, :width] = np.float32(1 - alpha) * a[:, :width] + np.float32(alpha) * b[:, :width]
    return out


def export(version, first, second, prefix):
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)
        (dest / "voices").mkdir()
        return verify_export(version, first, second, prefix, dest)


def verify_export(version, first, second, prefix, dest):
    root = LOCAL / version
    check(prefix)
    manifest = verify(root)
    if first == second or not {first, second} <= manifest["voices"].keys():
        raise ValueError("Expected two different same-version official presets")
    a, b = (read_table(root, key) for key in (first, second))
    source = {}
    for key, table in ((first, a), (second, b)):
        fingerprint = hashlib.sha256(table.tobytes()).hexdigest()
        if manifest["voices"][key]["sha256"] != fingerprint:
            raise ValueError("Changed preset")
        source[key] = fingerprint
    entries = {}
    for width in [256, 128]:
        for step in range(5):
            alpha = step * .25
            table = interpolate(a, b, alpha, width)
            name = f"{prefix}_{width}_{step}"
            metadata = save_table(dest, name, table)
            restored = read_table(dest, name)
            if width == 128:
                assert np.array_equal(restored[:, 128:], a[:, 128:])
            if step in (0, 4):
                assert np.array_equal(restored[:, :width], (a if not step else b)[:, :width])
            entries[name] = dict(**metadata, alpha=alpha, width=width,
                                 diff_a=float(np.mean((restored-a)**2)), diff_b=float(np.mean((restored-b)**2)))
    save(RESULTS / "voice" / f"{prefix}-blend.json", dict(version=version, sources=source,
         weights=manifest["weights"], order=[first, second], dtype="float32", entries=entries))
    print(" ".join(entries))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["version", "first", "second", "prefix"]:
        p.add_argument(key)
    export(**vars(p.parse_args()))

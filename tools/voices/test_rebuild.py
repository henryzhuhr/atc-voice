"""Offline tests, using tiny fixtures instead of model downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import assets
import rebuild as r


class RebuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "asset"
        self.part = self.path.with_suffix(".part")
        self.record = dict(size=3, sha256=hashlib.sha256(b"abc").hexdigest())
        self.enterContext(patch.object(r.shutil, "disk_usage", return_value=SimpleNamespace(free=10**11)))
        self.enterContext(patch.object(r.time, "sleep"))
        self.run_curl = self.enterContext(patch.object(r.subprocess, "run"))

    def get_asset(self):
        r.download("https://example.invalid/asset", self.path, self.record)

    def test_resume_and_reuse(self):
        self.part.write_bytes(b"a")

        def finish(cmd):
            self.assertIn("--continue-at", cmd)
            with self.part.open("ab") as out:
                out.write(b"bc")
            return SimpleNamespace(returncode=0)

        self.run_curl.side_effect = finish
        self.get_asset()
        self.get_asset()
        self.run_curl.assert_called_once()
        self.assertEqual(self.path.read_bytes(), b"abc")

    def test_range_refused(self):
        self.part.write_bytes(b"a")

        def retry(cmd):
            if self.part.exists():
                return SimpleNamespace(returncode=33)
            self.part.write_bytes(b"abc")
            return SimpleNamespace(returncode=0)

        self.run_curl.side_effect = retry
        self.get_asset()
        self.assertEqual(self.run_curl.call_count, 2)

    def test_mismatch_never_published(self):
        def corrupt(cmd):
            self.part.write_bytes(b"bad")
            return SimpleNamespace(returncode=0)

        self.run_curl.side_effect = corrupt
        with self.assertRaises(ValueError):
            self.get_asset()
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"old")
        with self.assertRaises(ValueError):
            self.get_asset()
        self.assertEqual(self.path.read_bytes(), b"old")

    def test_cached_file(self):
        self.part.write_bytes(b"abc")
        spec = dict(repo="org/model", revision="rev", files={"asset": self.record})
        with patch.dict(r.LOCK, qwen=spec), patch.object(r, "cached", return_value=self.part):
            r.fetch("qwen", self.path.parent)
        self.run_curl.assert_not_called()
        self.assertEqual(self.path.resolve(), self.part.resolve())

    def test_native_snapshot_requires_pinned_identity(self):
        for group in ("kokoro", "qwen"):
            folder = self.path.parent / group
            folder.mkdir()
            spec = r.LOCK[group]
            with self.assertRaisesRegex(ValueError, "convert"):
                r.snapshot(folder, spec)
            r.snapshot(folder, spec, create=True)
            manifest = folder / "snapshot.json"
            self.assertEqual(json.loads(manifest.read_bytes()),
                             dict(id=spec["repo"], sha=spec["revision"]))
            r.snapshot(folder, spec)
            r.snapshot(folder, spec, create=True)
            manifest.write_text('{"id":"other","sha":"wrong"}')
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                r.snapshot(folder, spec, create=True)
            self.assertEqual(json.loads(manifest.read_bytes())["sha"], "wrong")

    def test_convert_small_tensors(self):
        import torch
        layer = {f"module.p{i}": torch.tensor([float(i)]) for i in range(548)}
        layout = json.dumps({f"g.p{i}": [1] for i in range(548)}, sort_keys=True)
        with patch.object(assets, "LAYOUT", hashlib.sha256(layout.encode()).hexdigest()):
            torch.save({"g": layer}, self.part)
            assets.convert(self.part, self.path)
            layer["module.p1"].fill_(float("nan"))
            torch.save({"g": layer}, self.part)
            with self.assertRaises(ValueError):
                assets.convert(self.part, self.path)

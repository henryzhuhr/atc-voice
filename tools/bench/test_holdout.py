"""Isolated changes must not invalidate comparisons with the frozen inputs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import holdout


class HoldoutTests(unittest.TestCase):
    def test_changed_callsigns_and_fields(self):
        inputs = json.loads(holdout.CORPUS.read_bytes())
        answers = json.loads(holdout.ANSWERS.read_bytes())
        for fields in (False, True):
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as parent:
                out = Path(parent) / "derived"
                holdout.make(out, fields)
                raw = (out / "corpus.json").read_bytes()
                rows = json.loads(raw)["entries"]
                keys = json.loads((out / "answers.json").read_bytes())
                self.assertFalse(keys["frozen"])
                self.assertEqual(keys["corpus"]["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(len(rows), len(inputs["entries"]))
                for row, a, original in zip(rows, keys["entries"], answers["entries"]):
                    self.assertEqual((row["id"], row["text"]), (a["id"], a["text"]))
                    if row["id"] not in inputs["prescreen"]:
                        self.assertEqual(original, a)
                        continue
                    self.assertNotEqual(row["text"], original["text"])
                    self.assertIn(a["callsign"]["spoken"], row["text"])
                    if not fields:
                        self.assertEqual(a["fields"], original["fields"])
                        self.assertEqual(a["action_sequence"], original["action_sequence"])
                    elif row["id"] in ("Z1", "E1"):
                        self.assertEqual(a["action_sequence"][0]["type"], "landing_clearance")
                    elif row["id"] in ("Z4", "E4"):
                        self.assertEqual(a["fields"]["runway"]["side"], "L")
                        self.assertEqual(a["action_sequence"][0]["params"]["runway"], "09L")
                        self.assertIn(a["fields"]["runway"]["spoken"], row["text"])
                    elif row["id"] == "C1":
                        self.assertEqual(a["fields"]["frequency"]["value"], 124.5)
                    elif row["id"] == "A3":
                        self.assertEqual(a["fields"]["altitude"]["value"], 1800)
                with self.assertRaises(FileExistsError):
                    holdout.make(out, fields)


if __name__ == "__main__":
    unittest.main()

"""Pure aggregation tests using synthetic vectors. No model or audio is loaded."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import speaker_consistency as speaker


def item(sample, **fields):
    row = {
        "sample_id": sample, "run_id": "run", "round": "0", "phase": "formal", "attempt": "1",
        "backend": "mlx-swift", "status": "ok", "lang": "zh-CN" if sample.startswith("Z") else "en-US",
        **fields,
    }
    row.setdefault("audio_path", f"audio/{sample}-r{row['round']}-a{row['attempt']}.wav")
    return {"row": row, "source_audio": row["audio_path"]}


class Consistency(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(speaker, "source", side_effect=lambda path: {"path": str(path)}))
        self.validate = self.enterContext(patch.object(speaker, "validate_wav", return_value="digest"))
        self.load = self.enterContext(patch.object(speaker, "load_encoder"))
        self.encode = self.load.return_value
        self.encode.return_value = [3, 4]

    def report(self, inputs, *options):
        output = io.StringIO()
        with patch.object(speaker, "iter_candidates", side_effect=lambda path: inputs[str(path)]):
            with redirect_stdout(output):
                speaker.main(["--csv", *inputs, *options])
        return json.loads(output.getvalue())

    def test_complete_round_and_separate_reference(self):
        def encode(path):
            if path == Path("donor.wav"):
                return [0, 7]
            if path.name.startswith("Z5"):
                return [-9, 0]
            return [2, 0] if path.name.startswith(("Z", "E3")) else [0, 8]

        self.encode.side_effect = encode
        rows = [item(sample) for sample in speaker.ZH + speaker.EN]
        report = self.report({"a.csv": rows}, "--reference", "donor.wav")
        self.assertEqual(self.encode.call_count, 11)
        group, = report["groups"]
        self.assertEqual((group["zh_count"], group["en_count"]), (5, 5))
        scores = group["scores"]
        self.assertEqual(scores["zh_zh"]["pairs"], 10)
        self.assertEqual(scores["en_en"]["pairs"], 10)
        self.assertAlmostEqual(scores["zh_zh"]["mean"], (6 - 4) / 10)
        self.assertAlmostEqual(scores["en_en"]["mean"], 6 / 10)
        self.assertEqual(scores["zh_en"], {"pairs": 25, "expected_pairs": 25, "mean": 3 / 25,
                                           "min": -1, "worst_pair": ["Z5", "E3"]})
        self.assertEqual(scores["reference_zh"]["mean"], 0)
        self.assertEqual(scores["reference_en"]["mean"], 4 / 5)
        self.assertEqual(scores["reference_en"]["worst_pair"], ["reference", "E3"])

    def test_no_pooling_warmup_other_samples_retries_rounds_or_runs(self):
        report = self.report({
            "a.csv": [item("Z1", phase="warmup"), item("C1"), item("Z1"), item("E1", round="1"),
                      item("E1", attempt="2"), item("E1", phase="alternating")],
            "b.csv": [item("E1", run_id="another")],
        })
        self.assertEqual(report["inputs"][0]["warmup"], 1)
        self.assertEqual(report["inputs"][0]["other_samples"], 1)
        self.assertEqual(len(report["groups"]), 5)
        self.assertEqual(self.encode.call_count, 5)
        for group in report["groups"]:
            self.assertEqual(len(group["missing"]), 9)
            self.assertNotIn("reference_zh", group["scores"])
            self.assertEqual(group["scores"]["zh_en"], {"pairs": 0, "expected_pairs": 25,
                                                         "mean": None, "min": None, "worst_pair": None})

    def test_failures_are_excluded_without_padding_incomplete_pairs(self):
        rows = [
            item("Z1", status="timeout"), item("Z2", audio_path="vhf/Z2.wav"), item("E2", lang="zh-CN"),
            item("Z3"), item("Z4"), item("Z5"), item("E1"), item("E3"),
        ]
        self.validate.side_effect = [FileNotFoundError(), "digest", "digest", "digest", "digest"]
        self.encode.side_effect = [[0, 0], [0, 1], [0, 3], [float("nan"), 1]]
        group, = self.report({"a.csv": rows})["groups"]
        self.assertEqual(self.encode.call_count, 4)
        self.assertEqual(group["excluded"]["Z1"], "timeout")
        self.assertEqual(set(group["excluded"]), {"Z1", "Z2", "Z3", "Z4", "E2", "E3"})
        self.assertEqual(group["missing"], ["E4", "E5"])
        self.assertEqual(group["scores"]["zh_en"]["pairs"], 1)
        self.assertEqual(group["scores"]["zh_en"]["mean"], 1)
        self.assertEqual(group["scores"]["zh_en"]["worst_pair"], ["Z5", "E1"])

    def test_duplicate_ids_cannot_inflate_coverage(self):
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            self.report({"a.csv": [item("Z1")], "b.csv": [item("Z1")]})
        self.load.assert_not_called()

    def test_simulator_and_python_prescreen_wavs_are_not_scored(self):
        rows = [item("Z1", backend="simulator"), item("Z1", backend="mlx-python")]
        report = self.report({"a.csv": rows})
        self.validate.assert_not_called()
        self.encode.assert_not_called()
        for group in report["groups"]:
            self.assertIn("Z1", group["excluded"])
            self.assertEqual(group["zh_count"], 0)


if __name__ == "__main__":
    unittest.main()

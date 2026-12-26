"""No downloads or ASR inference. Tests use a fake recognizer and short PCM fixtures."""

import csv
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import asr_screen as asr
import review_runs as review


ANSWERS = json.loads((asr.ROOT / "Resources/answers.v1.json").read_text(encoding="utf-8"))
BY_ID = {ref["id"]: ref for ref in ANSWERS["entries"]}


def table(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class Fields(unittest.TestCase):
    def check(self, sample, text):
        normalized, _ = asr.normalize_transcript(text)
        return asr.compare_fields(normalized, BY_ID[sample], ANSWERS)["flags"]

    def test_all_references(self):
        for sample, ref in BY_ID.items():
            with self.subTest(sample=sample):
                self.assertEqual(self.check(sample, ref["text"]), [])

    def test_unclear_runway_side_is_always_audited(self):
        items = []
        for sample, label in [("E1", "09 or left"), ("E4", "09R right")]:
            ref = BY_ID[sample]
            text = ref["text"].replace(ref["fields"]["runway"]["spoken"], "Runway " + label)
            match = asr.compare_fields(asr.normalize_transcript(text)[0], ref, ANSWERS)
            self.assertFalse(match["flags"])
            items.append(dict(screened=True, flags=[], comparison=match, row={"lang": "en-US"}))
        review.set_priorities(items, 42)
        for item in items:
            self.assertEqual(item["priority"], "spot_check")
            self.assertEqual(item["spot_check_reason"], "ambiguous_runway_side")

    def test_field_alarms(self):
        changes = [
            ("C2", "holding point", "the", "missing_hold_intent"),
            ("C2", "Alpha Bravo", "Bravo Alpha", "taxiways_mismatch"),
            ("C3", "左转", "右转", "turn_direction_mismatch"),
            ("C4", "Zero Niner Zero", "Niner Zero", "heading_mismatch"),
            ("Z4", "洞幺拐", "幺拐", "callsign_leading_zero_mismatch"),
            ("E1", "Left", "Right", "runway_side_mismatch"),
            ("E4", "hold short of", "holding point", "missing_action:hold_short"),
            ("Z1", "可以", "不可以", "possible_negation"),
            ("Z1", "跑道洞九左，可以起飞", "可以起飞，跑道洞九左", "field_order_mismatch"),
            ("E5", " Decimal ", " ", "frequency_decimal_mismatch"),
            ("A1", "幺八洞", "幺八两", "wind_direction_mismatch"),
            ("A1", "，五", "五", "wind_speed_mismatch"),
            ("A2", "knots", "feet", "wind_unit_mismatch"),
            ("A3", "复飞", "复飞，复飞", "repeated_action"),
            ("A3", "米", "英尺", "altitude_unit_missing"),
            ("Z1", "洞九左", "洞九左，跑道洞九左", "numeric_sequence_mismatch"),
            ("A4", "go around, climb and maintain", "climb and maintain, go around", "action_sequence_mismatch"),
        ]
        for sample, original, changed, flag in changes:
            with self.subTest(sample=sample, change=changed):
                self.assertIn(flag, self.check(sample, BY_ID[sample]["text"].replace(original, changed)))


class Runs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model_path = self.root / asr.DEFAULT_MODEL.name
        self.model_path.mkdir()
        self.model = Mock()
        self.model.generate.side_effect = lambda path, language, temperature: {
            "text": "国航1234，跑道09左，可以起飞。" if language == "zh"
            else "Air China 1234, Runway 09 left, cleared for takeoff.",
            "segments": [{"start": 0.0, "end": 0.1, "confidence": 0.42}],
        }
        self.load = self.enterContext(patch.object(review, "local_model", return_value=self.model))
        self.enterContext(patch.object(asr, "_select_model_metadata", return_value={"model_type": "qwen3_asr"}))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    @staticmethod
    def row(sample="Z1", **extra):
        return {
            "sample_id": sample, "lang": BY_ID[sample]["lang"], "run_id": "hidden_run",
            "voice": "hidden_voice", "config_id": "hidden_config", "phase": "sustained",
            "round": "0", "attempt": "1", "seed_group": "fixed", "status": "ok", "error": "",
            "audio_path": "input.wav", "start_uptime_ns": "1234", "end_uptime_ns": "5678", **extra,
        }

    def source(self, name, rows):
        folder = self.root / name
        folder.mkdir()
        with wave.open(str(folder / "input.wav"), "wb") as wav:
            wav.setparams((1, 2, 24000, 2400, "NONE", ""))
            wav.writeframes((b"\x10\x20" * 12 + b"\x10\xe0" * 12) * 100)
        path = folder / "sentences.csv"
        review.save_table(path, self.row().keys(), rows)
        return str(path)

    def execute(self, name, *args, expected=0):
        out = self.root / name
        code = review.main(["--out", str(out), "--model", str(self.model_path), *args])
        self.assertEqual(code, expected)
        return out, json.loads((out / "summary.json").read_text(encoding="utf-8"))

    def test_selection_anonymity_and_sequence(self):
        path = self.source("a", [
            self.row(phase="warmup"), self.row(run_id="other"),
            self.row(phase="alternating"), self.row("E1", phase="alternating"),
            self.row(round="1"), self.row(phase="cold"),
        ])
        out, report = self.execute("blind", "--csv", path, "--run-id", "hidden_run",
                                   "--phase", "alternating", "--round", "0")
        self.load.assert_not_called()
        self.assertEqual(report["inputs"][0]["warmup"], 1)
        self.assertEqual(report["clips"], 2)
        listener = out / "listener"
        rows = table(listener / "listening_sheet.csv")
        for row in rows:
            self.assertTrue(all(not value for value in list(row.values())[3:]))
            for key in ("audio_file", "vhf_file"):
                with wave.open(str(listener / row[key]), "rb") as wav:
                    self.assertEqual(wav.getnframes(), 2400)
        for file in listener.glob("*.csv"):
            self.assertNotIn("hidden", file.read_text(encoding="utf-8"))
        order = json.loads((out / "answer_key.json").read_text(encoding="utf-8"))["order"]
        lookup = {clip["anonymous_id"]: clip["sample_id"] for clip in order}
        self.assertEqual([lookup[row["anonymous_id"]] for row in table(listener / "sequence.csv")], ["Z1", "E1"])
        with self.assertRaises(SystemExit):
            self.execute("blind", "--csv", path)

    def test_long_run_cache_per_language_and_spot_checks(self):
        rows = [self.row(sample, round=str(i), attempt=str(j + 1))
                for i in range(5) for j in range(10) for sample in ("Z1", "E1")]
        path = self.source("a", rows)
        other = self.source("b", [self.row("Z4", run_id="another_run")])
        out, report = self.execute("batch", "--csv", path, "--csv", other, "--asr", "--kit", "review")
        self.assertEqual(self.model.generate.call_count, 2)
        self.assertEqual(report["summary"]["screened"], 101)
        self.assertEqual(report["summary"]["cache_hits"], 99)
        self.assertEqual(report["summary"]["alarms"], 1)
        self.assertEqual(report["clips"], 11)
        queue = table(out / "human_review_queue.csv")
        self.assertEqual(queue[0]["sample_id"], "Z4")
        self.assertIn("runway_side_mismatch", queue[0]["flags"])
        self.assertEqual({(r["round"], r["lang"]) for r in queue if r["priority"] == "spot_check"},
                         {(str(i), lang) for i in range(5) for lang in ("zh-CN", "en-US")})
        first = json.loads((out / "attempts.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(first["transcript"]["segments"][0]["confidence"], 0.42)
        _, cached = self.execute("replay", "--csv", other, "--asr", "--kit", "none")
        self.assertEqual(cached["summary"]["cache_hits"], 1)
        self.load.assert_called_once()
        (self.model_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        _, fresh = self.execute("changed", "--csv", other, "--asr", "--kit", "none")
        self.assertEqual(fresh["summary"]["cache_hits"], 0)

    def test_all_attempts_survive_failures_and_retries(self):
        path = self.source("a", [
            self.row(status="timeout", error="timeout, no audio"),
            self.row(audio_path="missing.wav", attempt="2"),
            self.row(attempt="3"), self.row(attempt="4"),
        ])
        self.model.generate.side_effect = [RuntimeError("temporary failure"), {"text": "国航1234跑道09左可以起飞"}]
        out, report = self.execute("failed", "--csv", path, "--asr", expected=2)
        rows = table(out / "field_comparison.csv")
        self.assertEqual([r["asr_status"] for r in rows], ["tts_failed", "invalid_audio", "asr_failed", "ok"])
        self.assertEqual(rows[0]["error"], "timeout, no audio")
        self.assertEqual(report["summary"]["screened"], 1)
        self.assertEqual(report["summary"]["alarms"], 0)
        self.assertEqual(report["summary"]["unresolved"], 4)
        self.assertEqual(report["clips"], 2)

    def test_setup_failure_and_empty_input(self):
        self.load.side_effect = RuntimeError("offline model unavailable")
        empty = self.source("a", [])
        path = self.source("b", [self.row(), self.row("E1")])
        out, report = self.execute("failed", "--csv", empty, path, "--asr", "--kit", "none", expected=2)
        self.assertEqual(report["summary"]["asr_failed"], 2)
        self.assertIn("no sentence records", report["input_errors"][0])
        self.assertTrue(all("offline model unavailable" in row["review_error"]
                            for row in table(out / "field_comparison.csv")))
        self.load.assert_called_once()

    def test_empty_asr_and_unknown_samples_stay_unscreened(self):
        path = self.source("a", [self.row(), self.row("E1") | {"sample_id": "new"}])
        self.model.generate.side_effect = [{"text": "  "}, {"text": "Unknown instruction"}]
        out, report = self.execute("unscreened", "--csv", path, "--asr", "--kit", "none", expected=2)
        self.assertEqual(report["summary"]["reference_errors"], 1)
        self.assertEqual(report["summary"]["no_asr_alarm"], 0)
        rows = table(out / "field_comparison.csv")
        self.assertEqual([r["alarm"] for r in rows], ["", ""])
        self.assertEqual(rows[1]["raw_text"], "Unknown instruction")
        self.assertEqual(rows[1]["expected_text"], "")

    def test_interruption_keeps_prior_failures(self):
        path = self.source("a", [self.row(status="timeout"), self.row("E1")])
        self.model.generate.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.execute("stopped", "--csv", path, "--asr")
        partial = self.root / "stopped" / "attempts.jsonl"
        self.assertEqual(json.loads(partial.read_text(encoding="utf-8"))["asr_status"], "tts_failed")


if __name__ == "__main__":
    unittest.main()

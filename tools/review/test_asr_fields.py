"""Text-only regression cases. No model, audio or generated reports."""

import json
import unittest

import asr_screen as asr


ANSWERS = json.loads((asr.ROOT / "Resources/answers.v1.json").read_text(encoding="utf-8"))
REFERENCE = {entry["id"]: entry for entry in ANSWERS["entries"]}


def compare(sample, original, replacement):
    ref = REFERENCE[sample]
    text = ref["text"].replace(original, replacement)
    normalized, _ = asr.normalize_transcript(text)
    return asr.compare_fields(normalized, ref, ANSWERS)


class FieldBoundaries(unittest.TestCase):
    def test_negated_actions_are_not_positive_observations(self):
        cases = [
            ("A3", "复飞", "不复飞", "go_around"),
            ("A3", "复飞", "不要 复飞", "go_around"),
            ("E4", "hold short", "don’t hold short", "hold_short"),
            ("E4", "hold short", "don't hold short", "hold_short"),
            ("E4", "hold short", "do not hold short", "hold_short"),
            ("E4", "hold short", "cannot hold short", "hold_short"),
            ("E4", "hold short", "unable to hold short", "hold_short"),
        ]
        for sample, phrase, denial, kind in cases:
            with self.subTest(denial=denial):
                result = compare(sample, phrase, denial)
                self.assertIn("possible_negation", result["flags"])
                self.assertFalse(result["observed"]["actions"][kind])
                self.assertEqual(result["observed"]["negated_actions"][0]["action"], kind)
                if sample == "A3":
                    self.assertTrue(result["observed"]["actions"]["climb_and_maintain"])
                else:
                    self.assertFalse(result["observed"]["hold_intent"]["detected"])

    def test_altitude_needs_length_or_flight_level(self):
        for value in ("1200 米每秒", "1200 m/s", "1200 meters per second"):
            with self.subTest(value=value):
                result = compare("A3", "幺两洞洞米", value)
                self.assertIn("altitude_unit_mismatch", result["flags"])
                self.assertEqual(result["observed"]["altitude"]["selected"]["unit"], "m/s")
        result = compare("E2", "Three One Zero", "Three One Zero feet")
        self.assertIn("altitude_unit_mismatch", result["flags"])

    def test_do_not_select_the_expected_fragment_of_a_conflict(self):
        conflict = compare("Z4", "洞九右", "09右左")
        self.assertIn("runway_side_conflict", conflict["flags"])
        self.assertEqual(conflict["observed"]["runway"]["selected"]["all_sides"], ["R", "L"])
        airline = compare("Z1", "国航幺两三四", "国航东航1234")
        self.assertIn("callsign_airline_mismatch", airline["flags"])
        self.assertEqual(airline["observed"]["callsign"]["airline_prefix"], "国航东航")
        number = compare("Z1", "幺两三四", "5555，1234")
        self.assertIn("callsign_number_mismatch", number["flags"])
        self.assertEqual(number["observed"]["callsign"]["matched_number"], "5555")

    def test_mixed_digits_and_ambiguous_numerals(self):
        self.assertNotIn("3000", asr.normalize_transcript("三三千米")[0])
        self.assertIn("numeric_sequence_mismatch", compare("Z2", "三千", "三三千")["flags"])
        self.assertIn("missing_frequency", compare("Z5", "幺幺八点幺", "118点")["flags"])
        self.assertEqual(asr.numeric_tokens(asr.normalize_transcript("幺八洞，五米每秒")[0]), ["180", "5"])

    def test_formatting_variants(self):
        for sample, original, replacement in [
            ("Z2", "三千米", "3千米"), ("Z2", "三千米", "3 千米"),
            ("Z5", "幺幺八点幺", "118点1"), ("Z5", "幺幺八点幺", "118 点 幺"),
            ("E4", "Zero One Seven", "Zero, One, Seven"),
            ("Z1", "可以起飞", "可以 起飞"),
        ]:
            with self.subTest(replacement=replacement):
                self.assertEqual(compare(sample, original, replacement)["flags"], [])


if __name__ == "__main__":
    unittest.main()

"""Pure tests for the macOS campaign wrapper. No model downloads or Swift binary required."""

import json
from pathlib import Path
import shlex
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import compare
import summarize
import watch
from summarize import recompute


class Tests(unittest.TestCase):
    def test_candidate_matrix_is_distinct_and_uses_controlled_inputs(self):
        jobs = {}
        for line in Path(__file__).with_name("candidates.txt").read_text().splitlines():
            argv = shlex.split(line, comments=True)
            if not argv:
                continue
            job = compare.parse_args(argv)
            self.assertNotIn(job.name, jobs)
            self.assertEqual((job.phase, job.rounds, job.seed_group), ("formal", 1, "fixed"))
            self.assertFalse(job.ids or job.no_warmup)
            params = dict(pair.split("=", 1) for pair in job.param)
            self.assertEqual(len(params), len(job.param))
            jobs[job.name] = compare.parameters(job.model, params)
        self.assertIn("kokoro-masked/", jobs["repeat-kr"]["encoder_path"])
        self.assertIn("kokoro-masked-decoder/", jobs["repeat-kr"]["decoder_path"])
        self.assertEqual(jobs["repeat-qt16-12-6"]["fast_initial_frames"], "12")
        self.assertEqual(jobs["repeat-ccl"]["chunk_policy"], "growing")
        self.assertEqual(jobs["repeat-cv2"]["voice"], jobs["repeat-cv3"]["voice"])

    def test_qwen_graphs_inherit_device_except_explicit_overrides(self):
        self.assertNotIn("predictor", compare.parameters("qwen3", {"compute": "cpu"}))
        request = compare.parameters("qwen3", {"compute": "gpu", "predictor": "cpu"})
        self.assertEqual(request["predictor"], "cpu")

    def test_voice_and_prompt_are_separate(self):
        kokoro = compare.parameters("kokoro-mlx", {"pronunciation": "sandhi"})
        self.assertNotIn("engine", kokoro)
        self.assertEqual(kokoro["model"], "kokoro")
        self.assertEqual(kokoro["pronunciation"], "sandhi")
        self.assertNotIn("voice", compare.parameters("mlx", {"ref_audio": "a.wav"}))
        self.assertEqual(compare.parameters("mlx", {})["voice"], "Vivian")
        self.assertEqual(
            compare.parameters("cosyvoice2", {"voice": "synthetic"})["refs_dir"],
            ".local/three-models/refs-2-synthetic",
        )
        self.assertNotEqual(
            compare.parameters("cosyvoice2", {})["refs_dir"],
            compare.parameters("cosyvoice3", {})["refs_dir"],
        )
        with self.assertRaises(ValueError):
            compare.parameters("kokoro", {"model": "other"})

    def test_stalled_loader_and_rss_limit(self):
        for budget, rss, cause in [
            (0.05, 20, "startup_timeout"),
            (10, 200, "rss_limit"),
        ]:
            with tempfile.TemporaryDirectory() as folder:
                with patch.object(watch, "rss_reader", return_value=lambda pid: rss):
                    code = watch.run(
                        [sys.executable, "-c", "import time; time.sleep(3)"],
                        Path(folder),
                        budget,
                        1,
                        10,
                        100,
                    )
                self.assertEqual(code, 124)
                info = json.loads((Path(folder) / "watch.json").read_text())
                self.assertEqual(info["stopped_by"], cause)

    def test_percentiles_ignore_failures_but_keep_counts(self):
        def sample(n):
            return {
                "chunk_count": "1",
                "total_ms": str(n),
                "rtf": "0.2",
                "status": "ok",
                "rss_mb": "100",
                "buffer_ready_ms": str(n),
            }

        group = summarize.stats(
            [sample(i) for i in range(1, 26)] + [{"status": "timeout"}]
        )
        self.assertEqual(group["total_ms_p95"], 24)
        self.assertEqual(group["failed"], 1)
        self.assertEqual(group["recorded"], 26)
        self.assertIsNone(group["underruns"])
        self.assertEqual(group["playback_checked"], 0)

    def test_zero_gaps_requires_a_real_simulation(self):
        data = {
            "chunk_count": "3",
            "total_ms": "240",
            "rtf": "0.10",
            "status": "ok",
            "buffer_ready_ms": "113",
            "underruns": "0",
        }
        self.assertEqual(summarize.stats([data])["underruns"], 0)
        self.assertEqual(summarize.stats([data])["playback_checked"], 1)
        native = dict(data, delivery_mode="native", first_speech_block_ms="123")
        rows = [
            native,
            dict(native, delivery_mode="prefix", first_speech_block_ms="456"),
            dict(native, delivery_mode="segments", first_speech_block_ms="567"),
            dict(native, chunk_count="1", first_speech_block_ms="678"),
        ]
        metrics = summarize.stats(rows)
        self.assertEqual(metrics["native_multichunk"], 1)
        self.assertEqual(metrics["native_speech_p95_ms"], 123)
        self.assertEqual(metrics["native_underruns"], 0)
        self.assertIsNone(summarize.stats(rows[1:])["native_underruns"])
        self.assertEqual(
            summarize.stats([data, dict(data, underruns="2")])["underrun_cases"], 1
        )

    def test_partial_native_playback_coverage(self):
        row = dict(
            status="ok", delivery_mode="native", chunk_count="3",
            buffer_ready_ms="300", underruns="0",
        )
        for count in ("0", "2"):
            with self.subTest(observed=count):
                stats = summarize.stats([
                    dict(row, underruns=count),
                    dict(row, underruns=""),
                    dict(row, buffer_ready_ms=""),
                    dict(row, chunk_count="1", underruns=""),
                    dict(row, delivery_mode="prefix", underruns=""),
                ])
                self.assertEqual(stats["native_playback_checked"], 1)
                self.assertEqual(stats["native_playback_unchecked"], 2)
                self.assertEqual(
                    stats["native_playback_unchecked_reasons"],
                    {"missing_underruns": 1, "missing_buffer_ready_ms": 1},
                )
                self.assertIsNone(stats["native_underruns"])
                self.assertEqual(stats["native_underruns_observed"], int(count))


class PlaybackTests(unittest.TestCase):
    # At 1 kHz the first chunk ends exactly at onset. The next chunk
    # lacks one sample for confirmation. Two chunks arrive at buffer start.
    chunks = [
        (10.0004, 30), (20, 29), (30, 1), (40, 169), (50, 1), (50, 10),
        (260, 20), (281, 19), (300, 20), (321, 10),
    ]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def fixture(self, chunks, silent=False):
        total = 0
        with (self.folder / "chunks.jsonl").open("w") as f:
            for index, (ms, size) in enumerate(chunks):
                total += size
                event = dict(
                    index=index, arrivalMs=ms, samples=size, sampleRate=1000,
                    cumulativeSamples=total,
                )
                print(json.dumps(event), file=f)
        # Two loud windows followed by a quiet window must reset the detector.
        pcm = [0] * total if silent else [500] * 20 + [0] * 10 + [-500] * (total - 30)
        with wave.open(str(self.folder / "audio.wav"), "wb") as audio:
            audio.setparams((1, 2, 1000, 0, "NONE", ""))
            audio.writeframes(struct.pack(f"<{total}h", *pcm))
        return dict(
            sample_id="Z1", status="ok", streaming="true", delivery_mode="native",
            audio_path="audio.wav", chunks_path="chunks.jsonl", sample_rate="1000",
            samples=str(total), chunk_count=str(len(chunks)), total_ms="322",
            first_chunk_ms="10.000", first_speech_block_ms="20",
            speech_onset_ms="30", leading_silence_ms="30",
            buffer_ready_ms="50", underruns="2",
        )

    def test_wav_and_chunk_replay(self):
        row = self.fixture(self.chunks)
        issues, records = recompute.audit_rows([row], self.folder)
        self.assertEqual(issues, [])
        self.assertEqual(records[0]["first_speech_block_ms"], 20)
        self.assertEqual(records[0]["speech_confirmed_ms"], 30)
        self.assertEqual(records[0]["buffer_ready_ms"], 50)
        self.assertEqual(records[0]["underruns"], 2)
        stats = summarize.stats([row])
        self.assertEqual(stats["native_speech_confirmed_p95_ms"], 30)
        self.assertEqual(stats["native_underruns"], 2)
        self.assertEqual(recompute.summarize([row])[0]["speechConfirmedP95Ms"], 30)

    def test_short_buffer_and_missing_simulation(self):
        row = self.fixture(self.chunks[:4])
        row.update(buffer_ready_ms="", underruns="")
        issues, records = recompute.audit_rows([row], self.folder)
        self.assertEqual(issues, [])
        self.assertIsNone(records[0]["underruns"])
        self.assertEqual(records[0]["unchecked_reason"], "buffer_below_200_ms")
        row = self.fixture(self.chunks)
        row["underruns"] = ""
        issues, records = recompute.audit_rows([row], self.folder)
        self.assertTrue(any("underruns" in s for s in issues))
        self.assertEqual(records[0]["unchecked_reason"], "missing_underruns")
        self.assertIsNone(summarize.stats([row])["native_underruns"])

    def test_inconsistent_csv_cannot_pass_as_zero_underruns(self):
        row = self.fixture(self.chunks)
        fields = ("first_chunk_ms", "first_speech_block_ms", "speech_onset_ms",
                  "leading_silence_ms", "buffer_ready_ms", "underruns")
        row.update(dict.fromkeys(fields, "0"))
        issues, records = recompute.audit_rows([row], self.folder)
        for field in fields:
            self.assertTrue(any(field in s for s in issues), field)
        self.assertEqual(records[0]["underruns"], 2)
        self.assertIsNone(summarize.stats([row])["native_underruns"])

    def test_silent_wav_and_invalid_intermediate_counts(self):
        row = self.fixture(self.chunks, silent=True)
        issues, records = recompute.audit_rows([row], self.folder)
        self.assertTrue(issues)
        self.assertEqual(records[0]["unchecked_reason"], "no_onset")
        row = self.fixture(self.chunks)
        path = self.folder / "chunks.jsonl"
        events = [json.loads(s) for s in path.read_text().splitlines()]
        events[1]["cumulativeSamples"] += 1
        path.write_text("\n".join(map(json.dumps, events)))
        issues, records = recompute.audit_rows([row], self.folder)
        self.assertTrue(any("cumulativeSamples" in s for s in issues))
        self.assertEqual(records[0]["unchecked_reason"], "invalid_artifacts")

    def test_single_chunk_and_legacy_nonstreaming_zero(self):
        row = self.fixture([(10, 300)])
        row.update(first_speech_block_ms="10", buffer_ready_ms="10", underruns="")
        issues, records = recompute.audit_rows([row], self.folder)
        self.assertEqual(issues, [])
        self.assertEqual(records[0]["speech_confirmed_ms"], 10)
        self.assertEqual(records[0]["unchecked_reason"], "single_chunk")
        row.pop("delivery_mode")
        row.update(streaming="false", underruns="0")
        issues, records = recompute.audit_rows([row], self.folder)
        self.assertEqual(issues, [])
        self.assertIsNone(records[0]["underruns"])
        self.assertIsNone(summarize.stats([row])["native_underruns"])

    def test_window_rounding_and_fractional_playback_time(self):
        self.assertEqual(recompute.window_length(22050), 221)
        events = [
            dict(arrivalMs=0, samples=4800, cumulativeSamples=4800),
            dict(arrivalMs=200, samples=1, cumulativeSamples=4801),
            dict(arrivalMs=200.04, samples=1, cumulativeSamples=4802),
        ]
        result = recompute.playback_metrics(events, 24000, 0, True)
        self.assertEqual(result["buffer_ready_ms"], 0)
        self.assertEqual(result["underruns"], 0)


if __name__ == "__main__":
    unittest.main()

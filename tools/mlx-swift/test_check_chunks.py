import unittest

from check_chunks import check_end


class CheckEndTests(unittest.TestCase):
    def test_observation_requires_the_exact_stop_code(self):
        for engine, stream in (("fast", True), ("fast", False), ("upstream", True)):
            meta = dict(engine=engine, codec_eos_token_id="2150")
            metrics = dict(eos="observed", codecFrames=18)
            if engine == "fast":
                metrics["frameLimit"] = 19
            check_end(meta, dict(metrics, eosTokenID=2150), stream)
            for additional in ({}, {"eosTokenID": 5}, {"eos": "inferred", "eosTokenID": 2150}):
                with self.subTest(engine=engine, stream=stream, extra=additional):
                    with self.assertRaises(ValueError):
                        check_end(meta, {**metrics, **additional}, stream)

    def test_fast_frame_budget(self):
        meta = dict(engine="fast", codec_eos_token_id="2150")
        for frames, limit in ((0, 19), (19, 19), (20, 19), (19, None)):
            metrics = dict(eos="observed", eosTokenID=2150, codecFrames=frames)
            if limit:
                metrics["frameLimit"] = limit
            with self.assertRaises(ValueError):
                check_end(meta, metrics, True)

    def test_upstream_whole_is_inferred(self):
        meta = dict(engine="upstream")
        check_end(meta, dict(eos="inferred"), False)
        with self.assertRaises(ValueError):
            check_end(meta, dict(eos="observed"), False)


if __name__ == "__main__":
    unittest.main()

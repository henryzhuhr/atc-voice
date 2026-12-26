"""Instruments stores process names, frames and complete traces by reference."""
from pathlib import Path
import tempfile
import unittest

import trace_summary


class ProfileTests(unittest.TestCase):
    def test_evaluation_distinct_from_load_and_other_processes(self):
        with tempfile.TemporaryDirectory() as root:
            xml = Path(root) / "time-profile.xml"
            self.assertIsNone(trace_summary.ane_submissions(xml))
            xml.write_text("""<trace-query-result><node><schema>
              <col><mnemonic>process</mnemonic></col><col><mnemonic>time</mnemonic></col>
              <col><mnemonic>stack</mnemonic></col></schema>
              <row><process id="1" fmt="voice-bench-coreml (9)"/><time>1000000</time>
                <stack><frame name="Neural Engine Load: cached"/></stack></row>
              <row><process fmt="other (22)"/><time>2000000</time><stack id="2">
                <frame id="4" name="-[_ANEClient doEvaluateDirectWithModel:options:]"/>
                <frame name="ANEServicesProgramProcessRequestDirect"/></stack></row>
              <row><process ref="1"/><time>3000000</time><stack ref="2"/></row>
              <row><process ref="1"/><time>4000000</time>
                <stack><frame ref="4"/><frame name="runtime::EvaluateANERequest(x)"/></stack></row>
              </node></trace-query-result>""")
            r = trace_summary.ane_submissions(xml, [
                ("voice-bench-coreml (9)", 3000000, 4000000, "a::first"),
                ("voice-bench-coreml (10)", 3000000, 5000000, "a::other"),
            ])
            self.assertEqual(r["samples_during_coreai_functions"], {"a::first": 1})
            self.assertEqual(r["process_samples"], {"voice-bench-coreml (9)": 3})
            self.assertEqual(r["client_eval_samples"], 2)
            self.assertEqual((r["also_e5rt_eval"], r["also_service_request"]), (1, 1))
            self.assertEqual((r["first_trace_ms"], r["last_trace_ms"]), (3.0, 4.0))


if __name__ == "__main__":
    unittest.main()

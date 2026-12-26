"""No browser or audio device is used. Optional JS checks run in plain Node."""

import csv
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
import wave

from listening_page import generate


class ListeningPage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.ids = ["B0002", "B0007", "B0011"]
        for variant in ("audio", "vhf"):
            (self.folder / variant).mkdir()
            for token in self.ids:
                with wave.open(str(self.folder / variant / (token + ".wav")), "wb") as wav:
                    wav.setparams((1, 2, 24000, 0, "NONE", ""))
                    wav.writeframes(b"\x01\x02"*500)
        self.sheet = self.folder / "listening_sheet.csv"
        self.series = self.folder / "sequence.csv"
        self.sheet.write_text("anonymous_id,audio_file,vhf_file,notes\n" + "".join(
            f"{token},audio/{token}.wav,vhf/{token}.wav,</script>secret\n" for token in self.ids))
        self.series.write_text("sequence,position,anonymous_id,audio_file,vhf_file\n" + "".join(
            f"{seq},{pos},{token},audio/{token}.wav,vhf/{token}.wav\n" for seq, pos, token in
            [("S0003", 1, "B0007"), ("S0003", 2, "B0002"), ("S0010", 1, "B0011")]))
        (self.folder / "answer_key.json").write_text("invalid private mapping")

    def test_anonymous_and_offline(self):
        page = generate(self.folder)
        text = page.read_text()
        for forbidden in ("secret", str(self.folder), "answer_key", "fetch(", "http://", "https://"):
            self.assertNotIn(forbidden, text)
        self.assertIn('"ids":["B0002","B0007","B0011"]', text)
        self.assertIn('"S0003":["B0007","B0002"]', text)
        self.assertFalse((self.folder / "listen-pad").exists())
        self.assertEqual(generate(self.folder).read_text(), text)

    def test_padding_preserves_both_inputs(self):
        originals = {path.relative_to(self.folder): path.read_bytes() for path in self.folder.glob("*/*.wav")}
        page = generate(self.folder, True)
        self.assertIn('"padded":true', page.read_text())
        self.assertEqual(generate(self.folder, True), page)
        for name, original in originals.items():
            self.assertEqual((self.folder / name).read_bytes(), original)
            with wave.open(str(self.folder / "listen-pad" / name)) as wav:
                self.assertEqual(wav.getnframes(), 12500)
                self.assertEqual(wav.readframes(500), b"\x01\x02"*500)
                self.assertEqual(wav.readframes(12000), bytes(24000))

    def test_rejects_unsafe_or_inconsistent_manifests(self):
        for path, old, replacement in [
            (self.sheet, "audio/B0002.wav", "../private.wav"),
            (self.sheet, "B0007", "B0002"),
            (self.series, "S0003", "</script>"),
            (self.series, "S0003,2", "S0003,3"),
            (self.series, "B0011", "B0099"),
        ]:
            original = path.read_text()
            path.write_text(original.replace(old, replacement))
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                generate(self.folder)
            path.write_text(original)
        self.assertFalse((self.folder / "index.html").exists())

    def test_rejects_truncation_and_unrelated_index(self):
        path = self.folder / "vhf" / "B0002.wav"
        path.write_bytes(path.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            generate(self.folder)
        index = self.folder / "index.html"
        index.write_text("unrelated")
        with self.assertRaisesRegex(ValueError, "unrelated"):
            generate(self.folder)
        self.assertEqual(index.read_text(), "unrelated")

    @unittest.skipUnless(shutil.which("node"), "optional JavaScript behavior check needs Node")
    def test_controls_and_export(self):
        page = generate(self.folder).read_text()
        elements = re.findall(r'\bid="([^"]+)"', page)
        self.assertEqual(len(elements), len(set(elements)))
        source = page.split("<script>")[1].split("</script>")[0]
        before = r"""
const assert = require("node:assert/strict");
const controls = {};
class Option { constructor(text, value) { this.text=text; this.value=value; } }
class Control {
  constructor() { this.value=""; this.paused=true; this.duration=5; this.currentTime=0; }
  setAttribute(key,value) { this[key]=value; }
  add() {} replaceChildren() {}
  pause() { this.paused=true; this.onpause(); }
  play() { this.paused=false; this.ended=false; this.onplay(); return Promise.resolve(); }
  set src(value) { this.url=value; this.ended=false; this.currentTime=0; this.onloadedmetadata(); }
  finish() { this.ended=true; this.paused=true; this.onended(); }
}
let beforeUnload, clicked = "", csvBlob;
const window = {addEventListener: (name, fn) => { if (name==="beforeunload") beforeUnload=fn; }};
const document = {
  getElementById(id) { assert.ok(elements.includes(id), id); return controls[id] ||= new Control(); },
  body: {append() {}},
  createElement: () => ({click() { clicked = this.download; }, remove() {}})
};
const URL = {createObjectURL(blob) { csvBlob=blob; return "blob:test"; }, revokeObjectURL() {}};
const setTimeout = fn => fn();
"""
        before += "const elements=" + json.dumps(elements) + ";\n"
        after = r"""
function enter(field, value) { $(field).value=value; $(field).oninput(); }
assert.equal(player.url, "audio/B0002.wav");
enter("dry_transcription", '听写，"保留"\n下一行');
enter("prosody_1_5", "4");
enter("notes", "\u200b ＝1+1");
enter("listener", "@tester");
$("play").onclick();
player.currentTime=1.75;
$("radio").onclick();
assert.equal(player.url, "vhf/B0002.wav");
assert.equal(player.currentTime, 1.75);
assert.equal(player.paused, false);
enter("volume", "25");
assert.equal(player.volume, .25);
$("again").onclick();
assert.equal(player.currentTime, 0);
$("next").onclick();
assert.equal(current(), "B0007");
assert.equal($("notes").value, "");
$("prev").onclick();
assert.equal($("prosody_1_5").value, "4");
$("series").onclick();
assert.equal(current(), "B0007");
$("play").onclick();
player.finish();
assert.equal(current(), "B0002");
assert.equal(player.paused, false);
player.finish();
assert.equal(player.paused, true);
assert.equal(current(), "B0002");
enter("reason", "中英文相近");
$("play").onclick();
assert.equal(current(), "B0007");
player.finish();
player.finish();
$("next").onclick();
assert.equal($("reason").value, "");
$("single").onclick();
assert.equal(current(), "B0002");
for (const s of ["=1","-1","+1","@test","\t+1","\n0","  =1","－1"])
  assert.ok(cell(s).startsWith("\"'"));
let warned = false;
beforeUnload({preventDefault() { warned=true; }});
assert.ok(warned);
$("export").onclick();
assert.equal(clicked, "blind-listening.csv");
csvBlob.text().then(csv => process.stdout.write(JSON.stringify(csv)));
"""
        proc = subprocess.run(["node", "-"], input=before+source+after, capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = list(csv.DictReader(io.StringIO(json.loads(proc.stdout).lstrip("\ufeff"))))
        self.assertEqual([r["anonymous_id"] for r in rows], self.ids)
        self.assertEqual(rows[0]["dry_transcription"], '听写，"保留"\n下一行')
        self.assertEqual(rows[0]["listener"], "'@tester")
        self.assertTrue(rows[0]["notes"].startswith("'"))
        self.assertEqual([r["reason"] for r in rows], ["中英文相近", "", ""])


if __name__ == "__main__":
    unittest.main()

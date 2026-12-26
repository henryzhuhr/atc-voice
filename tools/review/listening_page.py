#!/usr/bin/env python3
"""Create a self-contained offline UI alongside a review_runs.py listener kit."""

import argparse
import csv
import filecmp
import json
from pathlib import Path
import re
import tempfile
import wave


def read_rows(folder, name):
    path = folder / name
    if path.is_symlink():
        raise ValueError(f"Refusing linked manifest: {name}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            token = row.get("anonymous_id", "")
            if not re.fullmatch(r"B[0-9]{4,}", token or ""):
                raise ValueError(f"Invalid anonymous ID in {name}")
            if row.get("audio_file") != f"audio/{token}.wav" or row.get("vhf_file") != f"vhf/{token}.wav":
                raise ValueError(f"Unexpected audio path for {token} in {name}")
            yield token, row


def playlist(folder):
    # Never serialize free text, answered forms, source paths or arbitrary
    # extra columns. Only allow the identifiers emitted by review_runs.py.
    ids = [token for token, _ in read_rows(folder, "listening_sheet.csv")]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("The listening sheet must have unique, nonempty IDs")
    groups, seen = {}, set()
    for token, row in read_rows(folder, "sequence.csv"):
        group = row.get("sequence")
        if not re.fullmatch(r"S[0-9]{4,}", group or "") or token in seen:
            raise ValueError("Invalid group or duplicate ID in sequence.csv")
        members = groups.setdefault(group, [])
        if group != next(reversed(groups)) or row.get("position") != str(len(members) + 1):
            raise ValueError("Invalid group order or position in sequence.csv")
        members.append(token)
        seen.add(token)
    if seen != set(ids):
        raise ValueError("The two sheets must cover the same anonymous IDs")
    return ids, groups


def audio_info(path, padded=None):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked WAV: {path.name}")
    with wave.open(str(path), "rb") as src:
        channels, width, rate, frames = src.getparams()[:4]
        if width != 2 or not frames or not rate:
            raise ValueError(f"Expected nonempty PCM16 WAV: {path.name}")
        if not padded:
            src.setpos(frames - 1)
            if len(src.readframes(1)) != channels * width:
                raise ValueError(f"Truncated WAV: {path.name}")
        else:
            pcm = src.readframes(frames)
            if len(pcm) != frames * channels * width:
                raise ValueError(f"Truncated WAV: {path.name}")
            padded.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(padded), "wb") as dst:
                dst.setparams(src.getparams())
                dst.writeframes(pcm + bytes(round(rate / 2) * channels * width))
    return channels, rate, frames


def generate(folder, listen_pad=False):
    folder = Path(folder)
    ids, groups = playlist(folder)
    page = folder / "index.html"
    if page.is_symlink() or (page.exists() and not page.read_bytes().startswith(MARKER.encode())):
        raise ValueError("Refusing to replace an unrelated index.html")
    copies = folder / "listen-pad"
    if listen_pad and copies.is_symlink():
        raise ValueError("Refusing a linked listen-pad directory")
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        stage = Path(staging)
        for token in ids:
            pair = []
            for variant in ("audio", "vhf"):
                rel = Path(variant) / (token + ".wav")
                target = stage / copies.name / rel if listen_pad else None
                pair.append(audio_info(folder / rel, target))
                if listen_pad and copies.exists():
                    existing = copies / rel
                    if (existing.parent.is_symlink() or existing.is_symlink()
                            or not filecmp.cmp(existing, target, shallow=False)):
                        raise ValueError(f"Conflicting existing padded audio for {token}")
            if pair[0] != pair[1]:
                raise ValueError(f"Unaligned dry and VHF audio for {token}")
        data = {"ids": ids, "groups": groups, "padded": listen_pad}
        html = MARKER + TEMPLATE.replace("__PLAYLIST__", json.dumps(data, separators=(",", ":")))
        (stage / page.name).write_text(html, encoding="utf-8")
        if listen_pad and not copies.exists():
            (stage / copies.name).rename(copies)
        (stage / page.name).replace(page)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listener", type=Path, help="Directory containing listening_sheet.csv and sequence.csv")
    parser.add_argument("--listen-pad", action="store_true", help="Create separate WAV copies with 0.5 s of trailing silence")
    args = parser.parse_args()
    try:
        print(generate(args.listener, args.listen_pad))
    except (OSError, ValueError, EOFError, wave.Error, csv.Error) as exc:
        parser.error(str(exc))


MARKER = "<!doctype html>\n<!-- Generated by listening_page.py -->\n"
TEMPLATE = r'''<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src file:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>双语空管盲听</title>
<style>
*{box-sizing:border-box} [hidden]{display:none!important}
:root{font:15px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;color:#142e3a;background:#eff3f5;--ink:#125f61;--line:#c9d6da}
body,h1,h2,p{margin:0}main{max-width:840px;margin:auto;padding:32px 20px}
h1{font-size:23px;letter-spacing:.04em}h2{font-size:18px}small,.muted{color:#4e6772;font-size:13px}
button,select,input,textarea{font:inherit;color:inherit;accent-color:var(--ink)}
button,select,input:not([type=range],[type=checkbox]),textarea{background:white;border:1px solid var(--line);padding:8px 12px;border-radius:8px;min-width:0}
button,select,input[type=range],input[type=checkbox]{cursor:pointer}
button:hover:not(:disabled){border-color:var(--ink)} button:disabled{opacity:.43;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid #62bbb4;outline-offset:2px}
.primary,button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white;font-weight:600}
.row,.spread{display:flex;align-items:center;flex-wrap:wrap;gap:10px}.spread{justify-content:space-between}
.hint{margin:9px 0 18px;color:#835519;font-size:14px}
section{background:white;border:1px solid #dce6e8;border-radius:16px;padding:21px;margin:14px 0}
section>*+*{margin-top:16px}.tabs{display:flex;padding:4px;background:#edf3f4;border-radius:11px}
.tabs button{white-space:nowrap;padding:6px 14px;background:transparent;border:0;color:#425b64}
.tabs button[aria-pressed=true]{background:var(--ink);color:#fff}
#clip{font:650 22px ui-monospace,monospace;letter-spacing:.04em}#play{min-width:112px}
#seek{flex:1;min-width:80px}#volume{width:100px}
#time,#count{font-variant-numeric:tabular-nums}#status{min-height:1.55em}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.grid label{display:grid;gap:6px;min-width:0}
textarea{width:100%;resize:vertical;display:block}
.fields{display:grid;gap:7px}.checks{font-size:14px;gap:8px 18px}.checks input{margin-right:5px}
footer{padding:3px 0 18px}footer label{display:grid;gap:6px;min-width:0}
footer input{max-width:100%}#result{color:var(--ink)}
@media(max-width:580px){main{padding:18px 12px}section{padding:14px}h1{font-size:20px}
.grid{grid-template-columns:1fr}.tabs button,button{padding:7px 10px}#play{min-width:84px}.row{gap:7px}}
</style>
</head>
<body>
<main>
<header class="spread"><h1>双语空管盲听</h1><button class="primary" id="export">导出 CSV</button></header>
<p class="hint">填写内容只保留在当前页面。刷新或关闭前请导出 CSV，并确认文件已保存。</p>
<noscript>此页面需要浏览器启用 JavaScript。</noscript>
<section aria-label="播放">
  <div class="spread">
    <div class="tabs"><button id="single">单句听写</button><button id="series">分组连听</button></div>
    <span class="muted" id="count"></span>
  </div>
  <div class="spread">
    <div class="row">
      <select id="group" aria-label="选择分组" hidden></select>
      <select id="clip" aria-label="匿名编号"></select>
      <span class="muted" id="position"></span>
    </div>
    <div class="tabs"><button id="dry">干声</button><button id="radio">VHF 电台</button></div>
  </div>
  <div class="row">
    <input type="range" min="0" max="1000" value="0" id="seek" aria-label="播放位置">
    <small id="time">0:00 / 0:00</small>
  </div>
  <div class="spread">
    <div class="row">
      <button id="prev">上一句</button><button id="play" class="primary">播放</button>
      <button id="again">重听</button><button id="next">下一句</button>
    </div>
    <label class="row">音量 <input id="volume" type="range" min="0" max="100" value="80"></label>
  </div>
  <audio id="audio" preload="metadata"></audio>
  <p class="muted" id="status" role="status"></p>
</section>
<section id="sheet" aria-label="单句记录">
  <h2>听写与评分</h2>
  <p class="muted">先听干声，再切换到电台。记录呼号、数字、单位、方向和动作，听不清处用“？”标注。</p>
  <div class="grid">
    <label>干声听写<textarea id="dry_transcription" rows="3"></textarea></label>
    <label>VHF 听写<textarea id="vhf_transcription" rows="3"></textarea></label>
  </div>
  <div class="grid">
    <label>韵律<select id="prosody_1_5"></select></label>
    <label>尾音<select id="tail_1_5"></select></label>
  </div>
  <small>1 分表示明显影响听辨，5 分表示自然清楚。只勾选听到的问题。</small>
  <div class="row checks">
    <label><input type="checkbox" id="left_right_confusion">左右混淆</label>
    <label><input type="checkbox" id="volume_jump">音量突变</label>
    <label><input type="checkbox" id="rate_change">语速变化</label>
    <label><input type="checkbox" id="accent">口音明显</label>
    <label><input type="checkbox" id="tail_issue">尾音异常</label>
  </div>
  <label class="fields">备注<textarea id="notes" rows="2"></textarea></label>
</section>
<section id="assessment" hidden>
  <h2>整组音色判断</h2>
  <div class="grid">
    <label>中英文像同一位管制员吗？<select id="same_seat_voice"><option value="">未判断</option><option>是</option><option>否</option><option>无法判断</option></select></label>
    <label>音色一致性<select id="consistency_1_5"></select></label>
  </div>
  <p class="muted">1 分表示明显换人，5 分表示高度一致。无法判断时请留空并写明原因。</p>
  <label class="fields">判断理由<textarea id="reason" rows="3"></textarea></label>
</section>
<footer class="grid">
  <label>听者<input id="listener" autocomplete="off" placeholder="姓名或代号"></label>
  <label>日期<input id="date" type="date"></label>
</footer>
<p role="status" id="result"></p>
</main>
<script>
"use strict";
const {ids, groups, padded} = __PLAYLIST__;
const $ = id => document.getElementById(id);
const player = $("audio");
const sequence = Object.values(groups).flat();
const placement = {};
for (const [name, members] of Object.entries(groups)) {
  $("group").add(new Option(name, name));
  members.forEach((id, i) => placement[id] = {name, pos:i+1, size:members.length});
}
const singleFields = ["dry_transcription","vhf_transcription","prosody_1_5","tail_1_5",
  "left_right_confusion","volume_jump","rate_change","accent","tail_issue","notes"];
const groupFields = ["same_seat_voice","consistency_1_5","reason"];
const drafts = {};
let series = false, radio = false, order = ids, index = 0, dirty = false, request = 0;
const cursor = [0, 0];
const current = () => order[index];
const activeKey = () => series ? placement[current()].name : current();
const pressed = (name, value) => $(name).setAttribute("aria-pressed", String(value));

function tally() {
  const keys = series ? Object.keys(groups) : ids;
  const count = keys.filter(key => Object.values(drafts[key] || {}).some(Boolean)).length;
  $("count").textContent = "已记录 " + count + " / " + keys.length + (series ? " 组" : " 句");
}
function changed() {
  dirty = true;
  $("result").textContent = "";
}
for (const name of ["prosody_1_5","tail_1_5","consistency_1_5"]) {
  $(name).add(new Option("未评分", ""));
  for (let score=1; score<=5; score++) $(name).add(new Option(score+" 分", String(score)));
}
for (const key of [...singleFields, ...groupFields]) {
  const control = $(key);
  control.oninput = () => {
    const name = activeKey();
    if (!drafts[name]) drafts[name] = {};
    drafts[name][key] = control.type === "checkbox" ? (control.checked ? "是" : "") : control.value;
    changed();
    tally();
  };
}
const today = new Date();
$("date").value = new Date(today - today.getTimezoneOffset()*60000).toISOString().slice(0,10);
$("listener").oninput = $("date").oninput = changed;
window.addEventListener("beforeunload", event => {
  if (dirty) { event.preventDefault(); event.returnValue = ""; }
});

function clock(seconds) {
  return Math.floor(seconds/60) + ":" + String(Math.floor(seconds%60)).padStart(2,"0");
}
function timeline() {
  const duration = Number.isFinite(player.duration) ? player.duration : 0;
  $("seek").disabled = !duration;
  $("seek").value = duration ? 1000*player.currentTime/duration : 0;
  $("time").textContent = clock(player.currentTime || 0) + " / " + clock(duration);
}
function playbackLabel() {
  const label = series ? (player.ended ? "重听本组" : "连听至组尾") : "播放";
  $("play").textContent = !player.paused && !player.ended ? "暂停" : label;
}
async function start() {
  const ticket = request;
  try { await player.play(); }
  catch (error) {
    if (ticket === request && error.name !== "AbortError")
      $("status").textContent = "无法播放。请确认听辨目录完整，并允许浏览器播放本地音频。";
  }
}
function load(resume, seconds=0) {
  const ticket = ++request;
  player.pause();
  pressed("dry", !radio);
  pressed("radio", radio);
  $("status").textContent = (series ? "组尾自动暂停。" : "切换干声与电台会保留播放位置。")
    + (padded ? "句尾已加半秒静音。" : "");
  player.onloadedmetadata = () => {
    if (request !== ticket) return;
    if (seconds > 0) player.currentTime = Math.min(seconds, player.duration);
    timeline();
  };
  player.src = (padded ? "listen-pad/" : "") + (radio ? "vhf/" : "audio/") + current() + ".wav";
  timeline();
  playbackLabel();
  if (resume) start();
}
function visit(i, resume=false, force=false) {
  if (i < 0 || i >= order.length) return;
  const previous = activeKey();
  index = cursor[Number(series)] = i;
  const id = current(), {name,pos,size} = placement[id];
  $("group").value = name;
  $("clip").value = id;
  $("position").textContent = series ? pos+" / "+size : (index+1)+" / "+ids.length;
  $("prev").disabled = i === 0;
  $("next").disabled = i === order.length-1;
  if (force || activeKey() !== previous) {
    const entry = drafts[activeKey()] || {};
    for (const key of series ? groupFields : singleFields) {
      if ($(key).type === "checkbox") $(key).checked = Boolean(entry[key]);
      else $(key).value = entry[key] || "";
    }
  }
  load(resume);
}
function mode(grouped) {
  series = grouped;
  order = series ? sequence : ids;
  pressed("single", !series);
  pressed("series", series);
  $("sheet").hidden = series;
  $("assessment").hidden = $("group").hidden = !series;
  $("clip").replaceChildren(...order.map(id => new Option(id,id)));
  visit(cursor[Number(series)], false, true);
  tally();
}
function variant(useRadio) {
  if (radio === useRadio) return;
  radio = useRadio;
  load(!player.paused && !player.ended, player.ended ? 0 : player.currentTime);
}
$("dry").onclick = () => variant(false);
$("radio").onclick = () => variant(true);
$("single").onclick = () => mode(false);
$("series").onclick = () => mode(true);
$("group").onchange = () => visit(order.indexOf(groups[$("group").value][0]));
$("clip").onchange = () => visit(order.indexOf($("clip").value));
$("prev").onclick = () => visit(index-1, !player.paused);
$("next").onclick = () => visit(index+1, !player.paused);
$("again").onclick = () => { player.currentTime=0; start(); };
$("play").onclick = () => {
  if (series && player.ended) visit(index - placement[current()].pos + 1, true);
  else if (player.paused || player.ended) start();
  else player.pause();
};
$("volume").oninput = () => player.volume = Number($("volume").value)/100;
$("volume").oninput();
$("seek").oninput = () => {
  if (Number.isFinite(player.duration)) player.currentTime = Number($("seek").value)*player.duration/1000;
};
player.ontimeupdate = timeline;
player.onplay = player.onpause = playbackLabel;
player.onerror = () => $("status").textContent = "录音不可用。请保留完整听辨目录，并允许浏览器播放本地音频。";
player.onended = () => {
  playbackLabel();
  if (!series || !player.ended) return;
  if (placement[current()].pos < placement[current()].size) visit(index+1, true);
  else $("status").textContent = "本组已播完。记录判断后，可选择下一组。";
};

// Quote all fields and neutralize spreadsheet formulas, including full-width
// leading symbols and formulas hidden after whitespace or control characters.
function cell(value) {
  let text = String(value ?? "").replace(/\0/g, "");
  if (/^(?:[\t\r\n]|[\s\p{Cc}\p{Cf}]*[=+\-@])/u.test(text.normalize("NFKC"))) text = "'" + text;
  return '"' + text.replace(/"/g, '""') + '"';
}
function csvText() {
  const rows = [["anonymous_id", ...singleFields, "sequence", "position", ...groupFields, "listener", "date"]];
  for (const id of ids) {
    const {name,pos,size} = placement[id];
    const single = drafts[id] || {}, group = drafts[name] || {};
    rows.push([id, ...singleFields.map(k => single[k]), name, pos,
      ...groupFields.map(k => pos === size ? group[k] : ""), $("listener").value, $("date").value]);
  }
  return "\uFEFF" + rows.map(row => row.map(cell).join(",")).join("\r\n") + "\r\n";
}
$("export").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csvText()], {type:"text/csv;charset=utf-8"}));
  link.download = "blind-listening.csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  dirty = false;
  $("result").textContent = "已请求导出，请确认下载成功。每组判断只写入该组最后一句。";
};
mode(false);
</script>
</body>
</html>
'''


if __name__ == "__main__":
    main()

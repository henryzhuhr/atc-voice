#!/usr/bin/env python3
"""Build an anonymous listening kit from benchmark rows.

Listener-facing files contain only tokens and blank forms. Mapping to model/voice/text is
written to a separate answer_key.json that the listener must not see until after scoring.
"""
import argparse
import csv
import json
import os
import random
import shutil


def iter_candidates(path):
    """Resolve each audio path against its own CSV, including failed attempts."""
    source = os.path.abspath(path)
    with open(source, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield {
                "source_csv": source,
                "source_line": reader.line_num,
                "source_audio": os.path.join(os.path.dirname(source), row.get("audio_path") or ""),
                "row": row,
            }


def anonymize(candidates, seed):
    ordered = list(candidates)
    random.Random(seed).shuffle(ordered)
    for i, candidate in enumerate(ordered, start=1):
        yield f"B{i:04d}", candidate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True, help="one or more sentences.csv files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--samples", default="Z1,E1,Z4,E4,C1,A3")
    ap.add_argument("--include-errors", action="store_true")
    ap.add_argument("--corpus", default="Resources/corpus.v1.json")
    ap.add_argument("--title", default=None, help="optional tag included in answer key only")
    ap.add_argument("--phases", default="formal,prescreen,alternating")
    args = ap.parse_args()
    allowed_phases = set(args.phases.split(","))
    texts = {}
    if os.path.exists(args.corpus):
        corpus = json.load(open(args.corpus, encoding="utf-8"))
        texts = {e["id"]: e["text"] for e in corpus.get("entries", [])}

    wanted = set(args.samples.split(","))
    candidates = [
        item for path in args.csv for item in iter_candidates(path)
        if item["row"].get("sample_id") in wanted
        and item["row"].get("phase") in allowed_phases
        and (item["row"].get("status") == "ok" or args.include_errors)
        and os.path.isfile(item["source_audio"])
    ]

    audio_dir = os.path.join(args.out, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    listening_path = os.path.join(args.out, "listening_sheet.csv")
    key_path = os.path.join(args.out, "answer_key.json")

    key = []
    with open(listening_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["anonymous_id", "audio_file", "language_hint", "transcription",
                         "key_fields_all_correct", "same_seat_voice", "notes", "listener", "date"])
        for token, c in anonymize(candidates, args.seed):
            dst = os.path.join(audio_dir, token + ".wav")
            shutil.copyfile(c["source_audio"], dst)
            row = c["row"]
            writer.writerow([token, os.path.relpath(dst, args.out), row.get("lang", ""), "", "", "", "", "", ""])
            key.append({
                "anonymous_id": token,
                "audio_file": os.path.relpath(dst, args.out),
                "config_id": row.get("config_id"), "model_id": row.get("model_id"),
                "model_revision": row.get("model_revision"), "voice": row.get("voice"),
                "sample_id": row.get("sample_id"), "text": texts.get(row.get("sample_id")), "lang": row.get("lang"),
                "phase": row.get("phase"), "round": row.get("round"),
                "source_csv": os.path.relpath(c["source_csv"], args.out) if c["source_csv"].startswith(args.out) else c["source_csv"],
                "source_audio": c["source_audio"],
            })
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "title": args.title, "order": key}, f, ensure_ascii=False, indent=2)
    print(json.dumps({"kit": os.path.abspath(args.out), "clips": len(key),
                      "listening_sheet": listening_path, "answer_key": key_path}, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Distinguish Neural Engine load events from execution candidates in xctrace exports."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def rows(path):
    if not path.exists():
        return
    tree = ET.parse(path)
    refs = {item.get("id"): item for item in tree.iter() if item.get("id")}
    for node in tree.findall(".//node"):
        fields = [n.text for n in node.findall("schema/col/mnemonic")]
        for row in node.findall("row"):
            cells = {}
            for field, cell in zip(fields, row, strict=True):
                value = refs.get(cell.get("ref"), cell)
                cells[field] = value.get("fmt") or value.text
                if field in ("start", "duration") and value.text and value.text.isdigit():
                    cells[field + "_ns"] = int(value.text)
            yield cells


def ane_submissions(path, executions=()):
    """Count CPU stack *samples*, not inference calls or time spent on the ANE."""
    if not path.exists():
        return None
    tree = ET.parse(path)
    refs = {item.get("id"): item for item in tree.iter() if item.get("id")}

    def lookup(item):
        return refs.get(item.get("ref"), item)

    processes = Counter()
    submitted = []
    in_runtime = 0
    in_service = 0
    overlapping = Counter()
    for node in tree.findall(".//node"):
        fields = [n.text for n in node.findall("schema/col/mnemonic")]
        for row in node.findall("row"):
            cells = dict(zip(fields, map(lookup, row), strict=True))
            process = cells["process"].get("fmt", "")
            if not process.startswith(("voice-bench-coreml (", "voice-bench-coreai (")):
                continue
            processes[process] += 1
            stack = [lookup(frame).get("name", "") for frame in cells["stack"]]
            # Use evaluation symbols only. Loading, compilation and event creation
            # are intentionally excluded even when the symbol contains ANE.
            if not any("_ANEClient doEvaluateDirectWithModel:" in name for name in stack):
                continue
            stamp = int(cells["time"].text)
            submitted.append(stamp)
            # Join only on the same process within the same Instruments recording.
            # The host thread may differ from the one that requested inference.
            hits = {name for pid, start, end, name in executions
                    if process == pid and start <= stamp < end}
            if len(hits) == 1:
                overlapping[next(iter(hits))] += 1
            elif hits:
                overlapping["multiple"] += 1
            in_runtime += any("::EvaluateANERequest(" in name for name in stack)
            in_service += any("ANEServicesProgramProcessRequestDirect" in name for name in stack)
    return {
        "process_samples": processes,
        "client_eval_samples": len(submitted),
        "samples_during_coreai_functions": overlapping,
        "also_e5rt_eval": in_runtime,
        "also_service_request": in_service,
        "first_trace_ms": min(submitted) / 1e6 if submitted else None,
        "last_trace_ms": max(submitted) / 1e6 if submitted else None,
        "meaning": "Host-side evaluation stack samples only. A sampled request may repeat. "
                   "Zero samples do not exclude ANE use. No hardware occupancy or energy estimate.",
    }


def analyze(folder):
    ane = Counter()
    launches = Counter()
    executions = []
    if not (folder / "ane-hw-intervals.xml").is_file():
        raise FileNotFoundError("Export ane-hw-intervals first")
    for row in rows(folder / "ane-hw-intervals.xml"):
        ane[
            row.get("event-label") or row.get("label") or row.get("name") or "unknown"
        ] += 1
    for row in rows(folder / "CoreAIProfile.xml"):
        if row.get("event-id") == "Function Execute" and "voice-bench" in (
            row.get("process") or ""
        ):
            name = row.get("model-name", "?") + "::" + row.get("function-name", "?")
            launches[name] += 1
            if "start_ns" in row and "duration_ns" in row:
                t = row["start_ns"]
                executions.append((row["process"], t, t + row["duration_ns"], name))
    return dict(
        trace=folder.name,
        coreai_function_calls=launches,
        hardware_labels=ane,
        submission_stacks=ane_submissions(folder / "time-profile.xml", executions),
        note="Hardware labels lack process attribution. Loading and time overlap alone cannot identify the processor executing a model.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([analyze(d) for d in args.directories], indent=2))

"""Append-only JSONL results log for the 28-07 sweep, shared by
run_28_07_sweep.py (writer) and generate_28_07_page.py (reader). One line per
completed variant. Re-running a tag appends a new line; readers keep only
the LAST entry per tag (so a re-run supersedes, nothing needs deleting).
"""
from __future__ import annotations

import json
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")
LOG_PATH = os.path.join(RESULTS_DIR, "sweep_28_07_log.jsonl")


def append_result(category: str, label: str, result: dict) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    entry = {"category": category, "label": label, **result}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def load_results() -> dict[str, dict]:
    """tag -> latest result entry."""
    if not os.path.exists(LOG_PATH):
        return {}
    latest: dict[str, dict] = {}
    with open(LOG_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            latest[entry["tag"]] = entry
    return latest

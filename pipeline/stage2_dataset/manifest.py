"""Merge a run's rows into a dataset's manifest instead of replacing it.

Every builder can be run for a subset of participants — that is the whole point
of `... session_data 10` after re-running stage 1 for P10. Writing
`json.dump(rows)` there would leave a manifest describing one participant and
silently drop the other nine, while the npz files for all ten sit next to it.

So a run's rows are merged over whatever the manifest already holds, keyed by
what makes an entry unique, and the result is sorted stably.
"""
from __future__ import annotations
import json
import os


def _key(row: dict) -> tuple:
    """What identifies an entry: participant, plus food for the per-food dataset."""
    return (row.get("participant", ""), row.get("food", ""))


def _sort_key(row: dict) -> tuple:
    p = row.get("participant", "P0")
    try:
        n = int(p.lstrip("P"))
    except ValueError:
        n = 0
    return (n, row.get("food", ""))


def merge(out_dir: str, rows: list[dict]) -> list[dict]:
    """Merge `rows` into `out_dir/manifest.json`; return the full manifest.

    Entries this run rebuilt replace their old versions; entries it did not
    touch are kept. An unreadable existing manifest is treated as empty rather
    than aborting a run whose npz files are already written.
    """
    path = os.path.join(out_dir, "manifest.json")
    existing: list[dict] = []
    if os.path.isfile(path):
        try:
            with open(path) as fh:
                existing = json.load(fh)
        except (json.JSONDecodeError, OSError):
            existing = []

    merged = {_key(r): r for r in existing}
    merged.update({_key(r): r for r in rows})
    out = sorted(merged.values(), key=_sort_key)

    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    return out

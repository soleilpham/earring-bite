"""Reader for the post-session ("outside") dataset behind /outside-dataset.

Source: data/archived/outside_dataset_v2/, built by the retired
pipeline/02_label_projection/create_outside_data/ (the current pipeline writes
the windowed data/processed_data/outside_windows_v2/ instead). One .npz per participant
covering the hours after the six-food study, with a per-sample binary label
(0 = no eating, 1 = potentially eating) and a JSON `meta` blob.

The table comes straight from manifest.json, so rendering it costs one small
read. The timeline needs `time_ms`, which is 0.7-1.7M float64 per participant --
too much to touch on every request -- so coverage is binned once into
COVERAGE_BINS buckets and cached under ml_data/outside_cache/, keyed on the
npz's mtime and size. The eating bands need no npz at all: the bouts are
already in meta.
"""
from __future__ import annotations
import json
import os

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# <repo>/web_app/outside_data.py -> <repo>
REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))

DATASET_DIR = os.path.join(REPO_ROOT, "data", "archived", "outside_dataset_v2")
CACHE_DIR   = os.path.join(_THIS_DIR, "ml_data", "outside_cache")

# Buckets across each participant's whole window. 600 is about one bucket per
# horizontal pixel of the rendered bar at typical widths, so finer would be
# invisible and coarser would smear short dropouts together.
COVERAGE_BINS = 600


def manifest() -> list[dict]:
    """The per-participant meta rows, or [] if the dataset has not been built."""
    path = os.path.join(DATASET_DIR, "manifest.json")
    if not os.path.isfile(path):
        return []
    with open(path) as fh:
        rows = json.load(fh)
    return sorted(rows, key=lambda r: int(r["participant"][1:]))


def _npz_path(session: str) -> str:
    return os.path.join(DATASET_DIR, f"{session}__outside.npz")


def _cache_path(session: str, stamp: str) -> str:
    return os.path.join(CACHE_DIR, f"{session}_{stamp}.json")


def coverage(row: dict) -> list[float]:
    """Fraction of each of COVERAGE_BINS time buckets that carries real samples.

    0.0 means the earrings recorded nothing in that slice of wall-clock time --
    a BLE dropout or the earrings simply off. The dataset drops empty grid rows
    (see create_outside_data), so this is computed from the surviving `time_ms`
    against a uniform grid over [start_ms, end_ms].
    """
    session = row["session"]
    path = _npz_path(session)
    if not os.path.isfile(path):
        return []
    st = os.stat(path)
    stamp = f"{int(st.st_mtime)}_{st.st_size}"
    cached = _cache_path(session, stamp)
    if os.path.isfile(cached):
        with open(cached) as fh:
            return json.load(fh)

    with np.load(path, allow_pickle=True) as d:
        t = d["time_ms"]
    a, b = float(row["start_ms"]), float(row["end_ms"])
    if b <= a or t.size == 0:
        return []
    # Samples per bucket / samples a full bucket would hold at 50 Hz.
    edges = np.linspace(a, b, COVERAGE_BINS + 1)
    counts, _ = np.histogram(t, bins=edges)
    full = (b - a) / COVERAGE_BINS / 20.0          # 20 ms per sample at 50 Hz
    frac = np.clip(counts / max(full, 1e-9), 0.0, 1.0)
    out = [round(float(v), 4) for v in frac]

    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = cached + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, cached)      # atomic, so a killed request leaves no half file
    return out


def bands(row: dict) -> list[dict]:
    """Each labelled bout as a percentage span of the participant's window.

    Straight from meta, so this needs no npz read. `closed` distinguishes a
    bout the participant ended in the log from one they only started -- the
    latter is the 1-hour stand-in, and the page says so.
    """
    a, b = float(row["start_ms"]), float(row["end_ms"])
    span = max(b - a, 1.0)
    out = []
    for bout in row.get("bouts", []):
        out.append({
            "name":   bout["name"],
            "left":   round((bout["start_ms"] - a) / span * 100.0, 4),
            "width":  round((bout["end_ms"] - bout["start_ms"]) / span * 100.0, 4),
            "closed": bool(bout["closed"]),
            "minutes": bout["duration_min"],
        })
    return out


def totals(rows: list[dict]) -> dict:
    """Dataset-level summary for the page header."""
    if not rows:
        return {}
    n = sum(r["n_samples"] for r in rows)
    eat = sum(r["n_eating_samples"] for r in rows)
    return {
        "participants": len(rows),
        "hours":        round(sum(r["duration_h"] for r in rows), 1),
        "samples":      n,
        "eating":       eat,
        "frac_eating":  (eat / n) if n else 0.0,
        "bouts":        sum(r["n_bouts"] for r in rows),
        "unclosed":     sum(r["n_bouts_unclosed"] for r in rows),
    }


def page_data() -> dict:
    rows = manifest()
    for r in rows:
        r["bands"] = bands(r)
        r["coverage"] = coverage(r)
    return {"rows": rows, "totals": totals(rows), "dataset_dir": DATASET_DIR}

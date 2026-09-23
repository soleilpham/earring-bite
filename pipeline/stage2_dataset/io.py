"""Readers for everything stage 2 consumes."""
from __future__ import annotations
import os

import numpy as np
import pandas as pd

from .. import config as C

# Suffix pairs per family: (base, filtered).
FAMILY_SUFFIXES = {
    "meal":    (C.files.resampled_suffix,         C.files.filtered_suffix),
    "outside": (C.files.outside_resampled_suffix, C.files.outside_filtered_suffix),
}


def resolve_suffix(family: str, filtered: str = "auto",
                   stage1_dir: str | None = None, number: int | None = None) -> str:
    """Which stage-1 suffix to read for this family.

    `filtered="auto"` (the default) prefers add_filter.py's 4-extra-column files
    when they exist and falls back to the base ones, so a run does the richest
    thing available without the caller having to know whether the optional filter
    step was run. "yes"/"no" force it.

    STALENESS: a filtered file is only used when it is at least as new as the
    base file it was derived from. `add_filter` writes a separate sibling, so
    re-running stage 1 leaves the old filtered copy in place, carrying whatever
    labels and timestamps the previous run produced. Auto silently preferring
    that copy is how a rebuilt session can come out labelled by a pipeline that
    no longer exists.

    The pair is addressed by DEVICE NAME, exactly as `find_device_files` does,
    not by a `P#_*<suffix>` glob: the meal family's `_resampled_with_filter.txt`
    is a tail of the outside family's `_outside_resampled_with_filter.txt`, so
    such a glob matches both families and would decide the meal family's
    freshness from whichever file the filesystem happened to list first — the
    exact silent staleness this check exists to prevent.
    """
    base, filt = FAMILY_SUFFIXES[family]
    if filtered == "no":
        return base
    if filtered == "yes":
        return filt
    if not (stage1_dir and number is not None):
        return base
    for stem, _ in C.files.sensor_stem_patterns:
        device = stem.replace("_data", "")
        f_path = os.path.join(stage1_dir, f"P{number}_{device}{filt}")
        if not os.path.exists(f_path):
            continue
        b_path = os.path.join(stage1_dir, f"P{number}_{device}{base}")
        if os.path.exists(b_path) and os.path.getmtime(f_path) < os.path.getmtime(b_path):
            C.log("stage2", "io", f"  {os.path.basename(f_path)} is older than its "
                                  f"source — using *{base} (re-run add_filter to use it)")
            return base
        return filt
    return base


def find_device_files(stage1_dir: str, number: int, suffix: str) -> dict[str, str]:
    """`{"R": path, "L": path}` for the two earrings, whichever exist.

    Matched on the device name's own `_R`/`_L`, not on the filename tail, so the
    outside family's `_outside_resampled.txt` can never be picked up by a run
    asking for `_resampled.txt` — both end in the same characters.
    """
    out: dict[str, str] = {}
    for stem, side in C.files.sensor_stem_patterns:
        device = stem.replace("_data", "")
        path   = os.path.join(stage1_dir, f"P{number}_{device}{suffix}")
        if os.path.exists(path) and side not in out:
            out[side] = path
    return out


def read_resampled(path: str) -> tuple[dict[str, np.ndarray], tuple[str, ...], np.ndarray]:
    """One stage-1 resampled file -> (columns, channel names, label array).

    Returns `unix_ms` plus every sensor channel the file carries — the 6 base
    ones, plus whichever of `stage1.filter_columns` are present — sorted
    ascending by time. `label` comes back separately because it is a string
    column and everything else is numeric.
    """
    wanted = ("unix_ms",) + C.CHANNELS + tuple(C.stage1.filter_columns) + ("label",)
    df = pd.read_csv(path, usecols=lambda c: c.strip() in wanted)
    df.columns = [c.strip() for c in df.columns]

    channels = tuple(c for c in C.CHANNELS + tuple(C.stage1.filter_columns)
                     if c in df.columns)
    cols = {"unix_ms": df["unix_ms"].to_numpy(np.float64)}
    for c in channels:
        cols[c] = df[c].to_numpy(np.float64)
    # fillna before astype: a missing label read back as NaN survives .astype(str)
    # as a float in pandas' nullable string dtype, giving a mixed float/str object
    # array that np.unique cannot even sort.
    labels = (df["label"].fillna(C.IDLE_LABEL).astype(str).to_numpy(dtype=object)
              if "label" in df.columns
              else np.full(len(df), C.IDLE_LABEL, dtype=object))
    _check_label_convention(path, labels)

    order = np.argsort(cols["unix_ms"], kind="stable")
    return ({k: v[order] for k, v in cols.items()}, channels, labels[order])


def read_chew_ticks_s(path: str) -> np.ndarray:
    """A P#_<food>.txt chew-tick file -> sorted audio-relative seconds.

    One chew per line; the FIRST value on the line is that chew's time within
    the food's own audio recording.
    """
    ticks: list[float] = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            try:
                ticks.append(float(parts[0]))
            except ValueError:
                pass
    return np.asarray(sorted(ticks), dtype=float)


def _check_label_convention(path: str, labels: np.ndarray) -> None:
    """Reject a label column written by a pipeline older than this one.

    Stage 1 used to write the outside family's label as a binary 0/1 flag while
    the study family carried food names; both now carry a name or `idle`. A file
    still holding 0/1 parses perfectly and then labels every window "eating",
    because nothing in it equals `idle` — a silent, total corruption of the
    outside dataset. Catch it at the read instead.
    """
    unique = set(np.unique(labels).tolist())
    if unique and unique <= {"0", "1"}:
        raise ValueError(
            f"{os.path.basename(path)} has a binary 0/1 `label` column — it was "
            f"written by an older stage 1. Re-run "
            f"`python -m pipeline.stage1_resample.main` for this session.")

"""Window loader and chew-count target shared by the cache builders.

Reads the windowed dataset under data/sync_data_<w>_sec_v2/ (both earrings for
every participant, never separated) and returns one dict per window row,
tagged with its file and participant so the LOSO scripts can group by
participant. The ratio train/val/test splitter that used to live here was only
used by the retired non-LOSO scripts and was removed on 2026-09-23.
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_THIS_DIR, "data")

WINDOW_DIRS = {
    3: "sync_data_3_sec_v2", 4: "sync_data_4_sec_v2", 5: "sync_data_5_sec_v2",
    8: "sync_data_8_sec_v2", 12: "sync_data_12_sec_v2", 16: "sync_data_16_sec_v2",
}


def list_files(window_sec: int) -> list[str]:
    d = os.path.join(DATA_DIR, WINDOW_DIRS[window_sec])
    files = sorted(glob.glob(os.path.join(d, "*.txt")))
    if not files:
        raise RuntimeError(f"no data files found for window_sec={window_sec} under {d}")
    return files


def load_windows(window_sec: int) -> list[dict]:
    """One dict per window row, tagged with _file/_participant for grouping.
    Includes BOTH earrings (left + right) for every participant -- they are
    never separated here, so a single model always trains on both sides."""
    windows = []
    for path in list_files(window_sec):
        fname = os.path.basename(path)
        pid = fname.split("_")[0]
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                d = dict(zip(header, row))
                d["_file"] = fname
                d["_participant"] = pid
                windows.append(d)
    return windows


def label_chew_count(rows: list[dict]) -> np.ndarray:
    """Regression target: total number of chew ticks in the window."""
    return np.array(
        [len(r["chew_times_ms"].split()) if r["chew_times_ms"].strip() else 0 for r in rows],
        dtype=np.float32,
    )

"""Builds ONE (N, 22, T) raw-waveform cache covering every derived channel
needed for the 28-07 sweep (self-attention-CNN over kinematic acc derivatives
+ ppg residual1/residual2, and the peak-counting heuristics) so no per-variant
recomputation of position/velocity/jerk/residual1 is needed -- variants just
slice channel indices out of one array. See kinematic_features.ALL_CHANNELS
for the channel order.

Also stores _file/_participant/_earring_side/timestamp_ms per row (not just
participant) so combo_28_07.py can pair left/right earring windows by
nearest real timestamp for ensemble experiments.

Not committed (cache/, *.pkl are gitignored, regenerable).
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
import time
from multiprocessing import Pool

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, THIS_DIR)

import common_split as SPLIT  # noqa: E402
from fitted_ppg_decomposition import remove_dominant_cosine, smooth_residual_envelope  # noqa: E402
import kinematic_features as KF  # noqa: E402

CACHE_DIR = os.path.join(THIS_DIR, "cache")
FS_HZ = 50


def _floats(s):
    return np.array([float(x) for x in s.split()]) if s and s.strip() else np.array([])


def _residuals(x, fs=FS_HZ):
    """(residual1, residual2), each same length as x. Falls back to
    mean-removed raw signal if the dominant-cosine fit fails (short/flat
    window), matching build_raw_residual2_cache.py's existing fallback."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size < 20:
        r1 = arr - arr.mean() if arr.size else arr
        return r1, r1.copy()
    residual1, f0 = remove_dominant_cosine(arr, fs=fs)
    if np.isnan(f0):
        r1 = arr - arr.mean()
        return r1, r1.copy()
    _smoothed, residual2 = smooth_residual_envelope(residual1, fs=fs)
    return residual1, residual2


def _earring_side(fname: str) -> str:
    m = re.search(r"_(L|R)_", fname)
    return m.group(1) if m else "?"


def _worker(args):
    row, T = args
    acc = {ax: _floats(row[f"acc_{ax}"]) for ax in ["x", "y", "z"]}
    for ax in ["x", "y", "z"]:
        n = min(len(acc[ax]), T)
        padded = np.zeros(T, dtype=np.float64)
        padded[:n] = acc[ax][:n]
        acc[ax] = padded

    chans = {}
    for ax in ["x", "y", "z"]:
        chans[f"acc_{ax}"] = acc[ax]
        chans[f"vel_{ax}"] = KF.velocity(acc[ax], fs=FS_HZ)
        chans[f"pos_{ax}"] = KF.position(acc[ax], fs=FS_HZ)
        chans[f"jerk_{ax}"] = KF.jerk(acc[ax], fs=FS_HZ)
    for k in KF.KINEMATIC_AXES:
        chans[f"{k}_mag"] = KF.magnitude3(chans[f"{k}_x"], chans[f"{k}_y"], chans[f"{k}_z"])

    for ppg_name, tag in [("ppg_ir", "ir"), ("ppg_green", "green")]:
        arr = _floats(row[ppg_name])
        n = min(len(arr), T)
        padded = np.zeros(T, dtype=np.float64)
        padded[:n] = arr[:n]
        try:
            r1, r2 = _residuals(padded[:n] if n else padded, fs=FS_HZ)
        except Exception:
            r1 = r2 = padded - padded.mean() if n else padded
        out1 = np.zeros(T, dtype=np.float64)
        out2 = np.zeros(T, dtype=np.float64)
        out1[:len(r1)] = r1[:T]
        out2[:len(r2)] = r2[:T]
        chans[f"res1_{tag}"] = out1
        chans[f"res2_{tag}"] = out2

    chans["res1_mag"] = KF.magnitude2(chans["res1_ir"], chans["res1_green"])
    chans["res2_mag"] = KF.magnitude2(chans["res2_ir"], chans["res2_green"])

    out = np.stack([chans[name] for name in KF.ALL_CHANNELS], axis=0).astype(np.float32)
    return out


def build(window_sec: int, n_workers: int) -> str:
    t0 = time.time()
    rows = SPLIT.load_windows(window_sec)
    T = window_sec * FS_HZ
    print(f"loaded {len(rows)} rows, T={T}, channels={len(KF.ALL_CHANNELS)}", flush=True)

    with Pool(n_workers) as pool:
        arrs = pool.map(_worker, [(r, T) for r in rows], chunksize=32)

    X = np.stack(arrs, axis=0)  # (N, 22, T)
    y = SPLIT.label_chew_count(rows)
    participants = np.array([r["_participant"] for r in rows])
    files = np.array([r["_file"] for r in rows])
    earring_side = np.array([_earring_side(r["_file"]) for r in rows])
    timestamp_ms = np.array([int(r["timestamp_ms"]) for r in rows], dtype=np.int64)

    os.makedirs(CACHE_DIR, exist_ok=True)
    out_path = os.path.join(CACHE_DIR, f"raw_kinematic_{window_sec}s.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({
            "X": X, "y": y, "participants": participants, "files": files,
            "earring_side": earring_side, "timestamp_ms": timestamp_ms,
            "channels": list(KF.ALL_CHANNELS), "window_sec": window_sec, "fs": FS_HZ,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved {X.shape} -> {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--n-workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = ap.parse_args()
    build(args.window_sec, args.n_workers)

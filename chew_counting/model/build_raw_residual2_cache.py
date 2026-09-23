"""Builds a (N, T) raw residual2 array cache (per row, full time series, not
summary scalars) for ppg_ir and ppg_green, for feeding a 1D CNN directly on
the residual2 waveform alongside raw acc_x/y/z. Separate from
build_feature_cache.py (which only keeps scalar summary features).
Not committed (cache/, *.npy/*.pkl are gitignored, regenerable).
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, THIS_DIR)

import common_split as SPLIT  # noqa: E402
from fitted_ppg_decomposition import compute_residual2  # noqa: E402

CACHE_DIR = os.path.join(THIS_DIR, "cache")
FS_HZ = 50


def _floats(s):
    return np.array([float(x) for x in s.split()]) if s and s.strip() else np.array([])


def _worker(args):
    row, T = args
    out = np.zeros((5, T), dtype=np.float32)  # acc_x, acc_y, acc_z, res2_ir, res2_green
    for c, sig in enumerate(["acc_x", "acc_y", "acc_z"]):
        arr = _floats(row[sig])
        n = min(len(arr), T)
        out[c, :n] = arr[:n]
    for c, sig in enumerate(["ppg_ir", "ppg_green"]):
        arr = _floats(row[sig])
        if arr.size >= 20:
            try:
                res2 = compute_residual2(arr, fs=FS_HZ)
            except Exception:
                res2 = arr - arr.mean() if arr.size else arr
        else:
            res2 = arr - arr.mean() if arr.size else arr
        n = min(len(res2), T)
        out[3 + c, :n] = res2[:n]
    return out


def build(window_sec: int, n_workers: int) -> str:
    t0 = time.time()
    rows = SPLIT.load_windows(window_sec)
    T = window_sec * FS_HZ
    print(f"loaded {len(rows)} rows, T={T}", flush=True)

    with Pool(n_workers) as pool:
        arrs = pool.map(_worker, [(r, T) for r in rows], chunksize=64)

    X = np.stack(arrs, axis=0)  # (N, 5, T)
    y = SPLIT.label_chew_count(rows)
    participants = np.array([r["_participant"] for r in rows])

    os.makedirs(CACHE_DIR, exist_ok=True)
    out_path = os.path.join(CACHE_DIR, f"raw_res2_{window_sec}s.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"X": X, "y": y, "participants": participants,
                     "channels": ["acc_x", "acc_y", "acc_z", "res2_ir", "res2_green"], "window_sec": window_sec},
                    f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved {X.shape} -> {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--n-workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = ap.parse_args()
    build(args.window_sec, args.n_workers)

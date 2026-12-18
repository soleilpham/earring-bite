"""Builds and caches the leak-free tabular feature matrix (feature_pipeline.py)
for a given window_sec, parallelized across rows. Cache files are NOT
committed (regenerable, large, listed in .gitignore) -- only this script and
the small results/*.json summaries downstream of it are.

Usage: python3 build_feature_cache.py --window-sec 8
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
import feature_pipeline as FP  # noqa: E402

CACHE_DIR = os.path.join(THIS_DIR, "cache")


def _worker(row):
    return FP.extract_row_features_safe(row)


def build(window_sec: int, n_workers: int) -> str:
    t0 = time.time()
    rows = SPLIT.load_windows(window_sec)
    print(f"loaded {len(rows)} rows for window_sec={window_sec}", flush=True)

    with Pool(n_workers) as pool:
        feats_list = pool.map(_worker, rows, chunksize=64)

    keep = [i for i, f in enumerate(feats_list) if f is not None]
    if len(keep) < len(rows):
        print(f"WARNING: {len(rows) - len(keep)} rows failed feature extraction, dropped", flush=True)

    feature_names = sorted(feats_list[keep[0]].keys())
    X = np.array([[feats_list[i][k] for k in feature_names] for i in keep], dtype=np.float64)
    y = SPLIT.label_chew_count(rows)[keep]
    participants = np.array([rows[i]["_participant"] for i in keep])
    devices = np.array([rows[i]["device"] for i in keep])
    timestamps = np.array([int(rows[i]["timestamp_ms"]) for i in keep], dtype=np.int64)

    os.makedirs(CACHE_DIR, exist_ok=True)
    out_path = os.path.join(CACHE_DIR, f"features_{window_sec}s.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({
            "X": X, "y": y, "participants": participants, "devices": devices, "timestamps": timestamps,
            "feature_names": feature_names, "window_sec": window_sec, "row_indices": keep,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"saved {X.shape} feature matrix -> {out_path} ({time.time() - t0:.1f}s)", flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--n-workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = ap.parse_args()
    build(args.window_sec, args.n_workers)

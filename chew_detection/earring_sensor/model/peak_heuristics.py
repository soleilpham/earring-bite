"""Curve-smoothing + peak-counting heuristic chew_count predictor, evaluated
LOSO on any single channel of the raw_kinematic_<w>s.pkl cache (raw acc,
kinematic derivatives, or ppg residuals). No neural net, no gradient
training -- the only "fit" step is a small grid search over 3 heuristic
hyperparameters (smoothing window, peak prominence, minimum peak spacing),
searched per-fold using ONLY the 9 training participants (a random subsample
of their windows, for speed) so the held-out participant's labels are never
touched before the final held-out evaluation -- same leak-free contract as
the CNN/tabular LOSO scripts in this directory.

predicted_chew_count(window) = count of local maxima in the smoothed signal
that clear a prominence threshold (relative to the window's own std) and are
separated by at least min_distance samples. This is deliberately the
simplest possible detector -- one boxcar smooth + scipy.signal.find_peaks --
since the point of this sweep is "how far does a heuristic get", not to
build another learned model.
"""
from __future__ import annotations

import os
import pickle
import time

import numpy as np
from scipy.signal import find_peaks

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(THIS_DIR, "cache")

SMOOTH_WINDOWS = [1, 5, 11]  # samples @ 50Hz: raw, ~100ms boxcar, ~220ms boxcar
PROMINENCE_FRACS = [0.3, 0.5, 0.8]  # x window's own std
MIN_DISTANCES = [8, 15]  # samples @ 50Hz: ~160ms, ~300ms

_CACHE = None


def _load_cache(window_sec: int):
    global _CACHE
    if _CACHE is None or _CACHE.get("window_sec") != window_sec:
        with open(os.path.join(CACHE_DIR, f"raw_kinematic_{window_sec}s.pkl"), "rb") as f:
            _CACHE = pickle.load(f)
    return _CACHE


def smooth_batch(X: np.ndarray, window: int) -> np.ndarray:
    """X: (N, T). Boxcar moving-average smooth, 'same'-length, per row."""
    if window <= 1:
        return X
    kernel = np.ones(window, dtype=np.float64) / window
    out = np.empty_like(X, dtype=np.float64)
    for i in range(X.shape[0]):
        out[i] = np.convolve(X[i], kernel, mode="same")
    return out


def count_peaks_batch(X_smoothed: np.ndarray, min_distance: int, prominence_frac: float) -> np.ndarray:
    preds = np.zeros(X_smoothed.shape[0], dtype=np.float64)
    for i in range(X_smoothed.shape[0]):
        sig = X_smoothed[i]
        std = sig.std()
        if std <= 1e-9:
            continue
        peaks, _ = find_peaks(sig, distance=max(1, min_distance), prominence=prominence_frac * std)
        preds[i] = len(peaks)
    return preds


def _mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def _r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_pred - y_true) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def _grid_search(X_train_sub: np.ndarray, y_train_sub: np.ndarray, rng: np.random.RandomState):
    best = None
    for w in SMOOTH_WINDOWS:
        Xs = smooth_batch(X_train_sub, w)
        for md in MIN_DISTANCES:
            for pf in PROMINENCE_FRACS:
                pred = count_peaks_batch(Xs, md, pf)
                mae = _mae(y_train_sub, pred)
                if best is None or mae < best[0]:
                    best = (mae, w, md, pf)
    return best  # (train_mae, smooth_window, min_distance, prominence_frac)


def run_channel_loso(channel: str, window_sec: int = 8, subsample_n: int = 3000, seed: int = 0,
                      participants_filter=None, tag: str = None, return_predictions: bool = False):
    t0 = time.time()
    cache = _load_cache(window_sec)
    ch_idx = cache["channels"].index(channel)
    X = cache["X"][:, ch_idx, :].astype(np.float64)
    y = cache["y"]
    participants = cache["participants"]

    uniq = sorted(set(participants))
    if participants_filter:
        uniq = [p for p in uniq if p in participants_filter]

    rng = np.random.RandomState(seed)
    per_fold = []
    for i, held_out in enumerate(uniq, 1):
        fold_t0 = time.time()
        test_mask = participants == held_out
        train_idx_all = np.where(~test_mask)[0]
        if len(train_idx_all) > subsample_n:
            sub_idx = rng.choice(train_idx_all, size=subsample_n, replace=False)
        else:
            sub_idx = train_idx_all

        train_mae, w, md, pf = _grid_search(X[sub_idx], y[sub_idx], rng)

        Xs_test = smooth_batch(X[test_mask], w)
        pred_test = count_peaks_batch(Xs_test, md, pf)
        y_test = y[test_mask]
        mae = _mae(y_test, pred_test)
        r2 = _r2(y_test, pred_test)
        fold_entry = {
            "participant": held_out, "n_test": int(test_mask.sum()),
            "params": {"smooth_window": w, "min_distance": md, "prominence_frac": pf},
            "train_mae": train_mae,
            "metrics_rounded": {"mae": mae, "r2": r2, "n": int(len(y_test))},
        }
        if return_predictions:
            fold_entry["test_idx"] = np.where(test_mask)[0]
            fold_entry["pred_raw"] = pred_test
            fold_entry["y_test"] = y_test
        per_fold.append(fold_entry)
        print(f"  [{i}/{len(uniq)}] {channel} held_out={held_out} params=(w={w},md={md},pf={pf}) "
              f"test_mae={mae:.3f} r2={r2:.3f} ({time.time() - fold_t0:.1f}s)", flush=True)

    mean_mae = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold]))
    std_mae = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold]))
    mean_r2 = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold]))
    result = {
        "tag": tag or f"heuristic_{channel}", "channels": [channel], "window_sec": window_sec,
        "model": "peak_heuristic",
        "mean_rounded_mae": mean_mae, "std_rounded_mae": std_mae,
        "mae_per_sec": mean_mae / window_sec, "mean_rounded_r2": mean_r2,
        "per_fold": per_fold, "duration_seconds": round(time.time() - t0, 2),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"=== {result['tag']}: mae={mean_mae:.4f}+/-{std_mae:.4f} mae_per_sec={mean_mae / window_sec:.4f} "
          f"r2={mean_r2:.4f} ({time.time() - t0:.1f}s) ===", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", type=str, required=True)
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--participants", type=str, default=None)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    participants_filter = args.participants.split(",") if args.participants else None
    res = run_channel_loso(args.channel, args.window_sec, participants_filter=participants_filter, tag=args.tag)
    print(res)

"""Generalized version of cnn_attention_loso.py: trains the SAME
CNNAttnRegressor architecture (1D-CNN + self-attention pooling) full-LOSO,
but on an arbitrary named channel subset sliced out of the big
raw_kinematic_<w>s.pkl cache (build_raw_kinematic_cache.py) instead of the
fixed 5-channel acc+residual2 cache. This is the workhorse for the 28-07
sweep: every acc-kinematic variant (position/velocity/acceleration/jerk x
{x,y,z,combo,magnitude}) and every ppg-residual variant is just a different
`channels` argument to run_variant_loso().

Reuses CNNAttnRegressor / train_one_fold / round_nonneg / regression_metrics
from cnn_attention_loso.py unchanged -- no architecture duplication.
"""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(THIS_DIR, "cache")
sys.path.insert(0, THIS_DIR)

from cnn_attention_loso import (  # noqa: E402
    DEVICE, round_nonneg, regression_metrics, train_one_fold,
)

_CACHE = None  # lazy-loaded, shared across variants in one process


def _load_cache(window_sec: int):
    global _CACHE
    if _CACHE is None or _CACHE.get("window_sec") != window_sec:
        with open(os.path.join(CACHE_DIR, f"raw_kinematic_{window_sec}s.pkl"), "rb") as f:
            _CACHE = pickle.load(f)
    return _CACHE


def run_variant_loso(channels: list[str], window_sec: int = 8, epochs: int = 25, patience: int = 6,
                      hidden: int = 64, lr: float = 1e-3, batch_size: int = 512, val_frac: float = 0.15,
                      seed: int = 0, participants_filter=None, tag: str = None, return_predictions: bool = False):
    t0 = time.time()
    cache = _load_cache(window_sec)
    all_channels = cache["channels"]
    idx = [all_channels.index(c) for c in channels]
    X_full, y, participants = cache["X"][:, idx, :], cache["y"], cache["participants"]

    uniq = sorted(set(participants))
    if participants_filter:
        uniq = [p for p in uniq if p in participants_filter]

    per_fold = []
    rng = np.random.RandomState(seed)
    for i, held_out in enumerate(uniq, 1):
        fold_t0 = time.time()
        test_mask = participants == held_out
        train_full_mask = ~test_mask
        train_idx_all = np.where(train_full_mask)[0]
        perm = rng.permutation(len(train_idx_all))
        n_val = max(1, int(len(train_idx_all) * val_frac))
        val_idx = train_idx_all[perm[:n_val]]
        train_idx = train_idx_all[perm[n_val:]]

        model, mean, std, best_val_mae = train_one_fold(
            X_full[train_idx], y[train_idx], X_full[val_idx], y[val_idx],
            epochs, patience, hidden, lr, batch_size, seed)

        Xtest = ((X_full[test_mask] - mean) / std).astype(np.float32)
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(Xtest).to(DEVICE)).cpu().numpy()
        y_test = y[test_mask]
        rounded = round_nonneg(pred)
        m_raw = regression_metrics(y_test, pred)
        m_rounded = regression_metrics(y_test, rounded)
        fold_entry = {"participant": held_out, "n_test": int(test_mask.sum()), "val_mae": best_val_mae,
                       "metrics_raw": m_raw, "metrics_rounded": m_rounded}
        if return_predictions:
            fold_entry["test_idx"] = np.where(test_mask)[0]
            fold_entry["pred_raw"] = pred
            fold_entry["y_test"] = y_test
        per_fold.append(fold_entry)
        print(f"  [{i}/{len(uniq)}] held_out={held_out} val_mae={best_val_mae:.3f} "
              f"test_mae={m_rounded['mae']:.3f} r2={m_rounded['r2']:.3f} ({time.time() - fold_t0:.0f}s)", flush=True)

    mean_mae = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold]))
    std_mae = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold]))
    mean_r2 = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold]))
    result = {
        "tag": tag or "+".join(channels), "channels": channels, "window_sec": window_sec,
        "model": "cnn_attention", "hidden": hidden,
        "mean_rounded_mae": mean_mae, "std_rounded_mae": std_mae,
        "mae_per_sec": mean_mae / window_sec, "mean_rounded_r2": mean_r2,
        "per_fold": per_fold, "duration_seconds": round(time.time() - t0, 2),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"=== {result['tag']}: mae={mean_mae:.4f}+/-{std_mae:.4f} mae_per_sec={mean_mae / window_sec:.4f} "
          f"r2={mean_r2:.4f} ({(time.time() - t0) / 60:.1f}m) ===", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=str, required=True, help="comma-separated channel names")
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--participants", type=str, default=None)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    participants_filter = args.participants.split(",") if args.participants else None
    res = run_variant_loso(args.channels.split(","), args.window_sec, args.epochs, args.patience,
                            args.hidden, batch_size=args.batch_size, participants_filter=participants_filter,
                            tag=args.tag)
    print(res)

"""Final leak-free LOSO ensemble: averages LightGBM + XGBoost + HistGBM
direct regressors (each trained fresh per held-out participant, same
feature set) and optionally averages left/right-earring predictions for
the same real moment (variance reduction via a second, independent sensor
view of the same physical chewing event -- the same idea this scaffold's
older lr_common.py-based ensembles used, just applied on top of the
clean/non-leaky feature pipeline instead of a CNN + oracle-gated
heuristics).

Usage:
  python3 ensemble_loso_clean.py --window-sec 8 --feature-set acc_plus_res1_res2
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import time

import numpy as np

from loso_eval import load_cache, make_regressor, regression_metrics, round_nonneg, select_feature_indices

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")

MODELS = ["lightgbm", "xgboost", "histgbm"]
PAIR_TOLERANCE_MS = 1000


def pair_left_right(participants, devices, timestamps, mask):
    """Nearest-timestamp L/R pairing within `mask` positions, per participant."""
    idxs = np.where(mask)[0]
    sides = np.array([d.rsplit("_", 1)[-1] for d in devices])
    by_p = {}
    for i in idxs:
        by_p.setdefault(participants[i], []).append(i)
    pairs = []
    for _p, ii in by_p.items():
        L = sorted((i for i in ii if sides[i] == "L"), key=lambda i: timestamps[i])
        R = sorted((i for i in ii if sides[i] == "R"), key=lambda i: timestamps[i])
        r_ts = [timestamps[i] for i in R]
        used = [False] * len(R)
        for i in L:
            t = timestamps[i]
            pos = bisect.bisect_left(r_ts, t)
            best_k, best_d = None, None
            for k in range(max(0, pos - 2), min(len(R), pos + 3)):
                if used[k]:
                    continue
                d = abs(r_ts[k] - t)
                if best_d is None or d < best_d:
                    best_d, best_k = d, k
            if best_k is not None and best_d <= PAIR_TOLERANCE_MS:
                pairs.append((i, R[best_k]))
                used[best_k] = True
    return pairs


def run(window_sec, feature_set, seed=0):
    t0 = time.time()
    cache = load_cache(window_sec)
    X_full, y, participants = cache["X"], cache["y"], cache["participants"]
    devices, timestamps = cache["devices"], cache["timestamps"]
    feature_names = cache["feature_names"]
    feat_idx = select_feature_indices(feature_names, feature_set)
    X = np.nan_to_num(X_full[:, feat_idx], nan=0.0, posinf=0.0, neginf=0.0)

    uniq = sorted(set(participants))
    per_fold = []
    per_fold_paired = []
    for held_out in uniq:
        test_mask = participants == held_out
        train_mask = ~test_mask
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        preds = []
        for m in MODELS:
            reg = make_regressor(m, seed=seed)
            reg.fit(X_train, y_train)
            preds.append(np.maximum(0.0, reg.predict(X_test)))
        ens_pred = np.mean(preds, axis=0)
        rounded = round_nonneg(ens_pred)
        m_rounded = regression_metrics(y_test, rounded)
        per_fold.append({"participant": held_out, "n_test": int(test_mask.sum()), "metrics_rounded": m_rounded})

        test_idx_global = np.where(test_mask)[0]
        pairs = pair_left_right(participants, devices, timestamps, test_mask)
        if len(pairs) >= 4:
            pos_of = {gi: k for k, gi in enumerate(test_idx_global)}
            l_local = np.array([pos_of[a] for a, _b in pairs])
            r_local = np.array([pos_of[b] for _a, b in pairs])
            paired_pred = (ens_pred[l_local] + ens_pred[r_local]) / 2.0
            paired_y = (y_test[l_local] + y_test[r_local]) / 2.0  # true count should match closely; average for robustness to L/R mislabel noise
            rounded_paired = round_nonneg(paired_pred)
            m_paired = regression_metrics(paired_y, rounded_paired)
            per_fold_paired.append({"participant": held_out, "n_pairs": len(pairs), "metrics_rounded": m_paired})

        print(f"  held_out={held_out} n_test={test_mask.sum()} ensemble_mae={m_rounded['mae']:.3f} "
              f"r2={m_rounded['r2']:.3f}" + (f"  paired_mae={m_paired['mae']:.3f}" if len(pairs) >= 4 else ""),
              flush=True)

    mean_mae = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold]))
    std_mae = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold]))
    mean_r2 = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold]))

    result = {"window_sec": window_sec, "feature_set": feature_set, "models": MODELS,
              "mean_rounded_mae": mean_mae, "std_rounded_mae": std_mae,
              "mae_per_sec": mean_mae / window_sec, "mean_rounded_r2": mean_r2,
              "per_fold": per_fold, "duration_seconds": round(time.time() - t0, 2)}

    if per_fold_paired:
        mean_mae_p = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold_paired]))
        std_mae_p = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold_paired]))
        mean_r2_p = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold_paired]))
        result["lr_paired"] = {"mean_rounded_mae": mean_mae_p, "std_rounded_mae": std_mae_p,
                                "mae_per_sec": mean_mae_p / window_sec, "mean_rounded_r2": mean_r2_p,
                                "per_fold": per_fold_paired}

    print(f"\n=== ensemble({'+'.join(MODELS)}) window={window_sec}s feature_set={feature_set} ===")
    print(f"  single-earring: mae={mean_mae:.4f}+/-{std_mae:.4f}  mae_per_sec={mean_mae / window_sec:.4f}  "
          f"r2={mean_r2:.4f}")
    if per_fold_paired:
        print(f"  L/R-paired-avg: mae={mean_mae_p:.4f}+/-{std_mae_p:.4f}  "
              f"mae_per_sec={mean_mae_p / window_sec:.4f}  r2={mean_r2_p:.4f}")
    print(f"  ({(time.time() - t0) / 60:.1f}m total)")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"loso_clean_ensemble_{feature_set}_{window_sec}s.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved -> {out_path}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--feature-set", default="acc_plus_res1_res2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.window_sec, args.feature_set, args.seed)

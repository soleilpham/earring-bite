"""Blends the two best independently-discovered predictors found this
session: the CNN+attention model on raw acc+residual2 waveforms
(mae/sec=0.1558) and the tabular HistGBM "hurdle" cascade (dedicated
chew/no-chew classifier gates a positive-only count regressor, both on
engineered acc(+residual) features -- mae/sec~0.164, found via
mega_search_v3.py's randomized search). Per-fold blend weight is chosen on
a validation split only (never test labels), matching every other blend
in this scaffold.

Usage:
  python3 cnn_hurdle_blend_loso.py --window-sec 8 --epochs 25 --feature-set acc_plus_res1 --participants P7,P8
  python3 cnn_hurdle_blend_loso.py --window-sec 8 --epochs 25 --feature-set acc_plus_res1
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

from cnn_attention_loso import CACHE_DIR as CNN_CACHE_DIR, DEVICE, train_one_fold
from loso_eval import load_cache, round_nonneg, select_feature_indices
from mega_search_v3 import fit_predict

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# winning hurdle config from mega_search_v3.py's confirmed results
HURDLE_PARAMS = {"max_iter": 80, "max_leaf_nodes": 31, "learning_rate": 0.1, "l2_regularization": 0.5}


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "r2": r2, "n": int(len(y_true))}


def best_blend_weight(pred_cnn_val, pred_gbm_val, y_val):
    best_w, best_mae = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 21):
        blend = w * pred_cnn_val + (1 - w) * pred_gbm_val
        mae = float(np.mean(np.abs(blend - y_val)))
        if mae < best_mae:
            best_mae, best_w = mae, w
    return best_w, best_mae


def run(window_sec, epochs, patience, hidden, lr, batch_size, val_frac, seed, feature_set, hurdle_model,
        participants_filter, tag):
    t0 = time.time()
    with open(os.path.join(CNN_CACHE_DIR, f"raw_res2_{window_sec}s.pkl"), "rb") as f:
        raw_cache = pickle.load(f)
    Xraw, y, participants = raw_cache["X"], raw_cache["y"], raw_cache["participants"]

    tab_cache = load_cache(window_sec)
    feat_idx = select_feature_indices(tab_cache["feature_names"], feature_set)
    Xtab = np.nan_to_num(tab_cache["X"][:, feat_idx], nan=0.0, posinf=0.0, neginf=0.0)
    assert np.array_equal(tab_cache["participants"], participants), "cache row-order mismatch"
    assert np.array_equal(tab_cache["y"], y), "cache row-order mismatch"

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

        # --- CNN (raw acc + residual2 waveforms) ---
        model, mean, std, cnn_val_mae = train_one_fold(
            Xraw[train_idx], y[train_idx], Xraw[val_idx], y[val_idx], epochs, patience, hidden, lr, batch_size, seed)
        model.eval()
        with torch.no_grad():
            Xv_cnn = ((Xraw[val_idx] - mean) / std).astype(np.float32)
            pred_cnn_val = model(torch.tensor(Xv_cnn).to(DEVICE)).cpu().numpy()
            Xt_cnn = ((Xraw[test_mask] - mean) / std).astype(np.float32)
            pred_cnn_test = model(torch.tensor(Xt_cnn).to(DEVICE)).cpu().numpy()

        # --- HistGBM hurdle cascade (tabular, winning config from mega_search_v3.py) ---
        pred_gbm_val = fit_predict(hurdle_model, "hurdle", HURDLE_PARAMS, Xtab[train_idx], y[train_idx],
                                    Xtab[val_idx], seed)
        pred_gbm_test = fit_predict(hurdle_model, "hurdle", HURDLE_PARAMS, Xtab[train_idx], y[train_idx],
                                     Xtab[test_mask], seed)

        w, blend_val_mae = best_blend_weight(pred_cnn_val, pred_gbm_val, y[val_idx])
        blend_test = w * pred_cnn_test + (1 - w) * pred_gbm_test
        rounded = round_nonneg(blend_test)
        m_rounded = regression_metrics(y[test_mask], rounded)
        m_cnn_only = regression_metrics(y[test_mask], round_nonneg(pred_cnn_test))
        m_gbm_only = regression_metrics(y[test_mask], round_nonneg(pred_gbm_test))

        per_fold.append({"participant": held_out, "n_test": int(test_mask.sum()), "blend_w_cnn": float(w),
                          "cnn_val_mae": cnn_val_mae, "blend_val_mae": blend_val_mae,
                          "metrics_rounded": m_rounded, "metrics_cnn_only": m_cnn_only,
                          "metrics_gbm_only": m_gbm_only})
        print(f"[{i}/{len(uniq)}] held_out={held_out} w_cnn={w:.2f} blend_mae={m_rounded['mae']:.3f} "
              f"(cnn_alone={m_cnn_only['mae']:.3f} gbm_alone={m_gbm_only['mae']:.3f}) r2={m_rounded['r2']:.3f} "
              f"({time.time() - fold_t0:.0f}s)", flush=True)

    mean_mae = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold]))
    std_mae = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold]))
    mean_r2 = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold]))
    mean_mae_cnn = float(np.mean([f["metrics_cnn_only"]["mae"] for f in per_fold]))
    mean_mae_gbm = float(np.mean([f["metrics_gbm_only"]["mae"] for f in per_fold]))

    result = {"window_sec": window_sec, "model": "cnn_hurdle_blend", "feature_set": feature_set,
              "hurdle_model": hurdle_model, "hurdle_params": HURDLE_PARAMS,
              "mean_rounded_mae": mean_mae, "std_rounded_mae": std_mae,
              "mae_per_sec": mean_mae / window_sec, "mean_rounded_r2": mean_r2,
              "mean_mae_cnn_alone": mean_mae_cnn, "mean_mae_gbm_alone": mean_mae_gbm,
              "per_fold": per_fold, "duration_seconds": round(time.time() - t0, 2),
              "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print(f"\n=== CNN+hurdle blend LOSO: mae={mean_mae:.4f}+/-{std_mae:.4f} mae_per_sec={mean_mae / window_sec:.4f} "
          f"r2={mean_r2:.4f}  (cnn_alone={mean_mae_cnn:.4f} gbm_alone={mean_mae_gbm:.4f})  "
          f"({(time.time() - t0) / 60:.1f}m) ===")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"loso_clean_{tag}_{window_sec}s.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved -> {out_path}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feature-set", default="acc_plus_res1")
    ap.add_argument("--hurdle-model", default="histgbm", choices=["histgbm"])  # torch+lightgbm/xgboost crash
    ap.add_argument("--participants", type=str, default=None)
    ap.add_argument("--tag", default="cnn_hurdle_blend")
    args = ap.parse_args()

    participants_filter = args.participants.split(",") if args.participants else None
    run(args.window_sec, args.epochs, args.patience, args.hidden, args.lr, args.batch_size, args.val_frac,
        args.seed, args.feature_set, args.hurdle_model, participants_filter, args.tag)

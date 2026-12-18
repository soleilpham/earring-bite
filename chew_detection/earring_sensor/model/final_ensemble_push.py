"""Final push: per-fold blend of the CNN+attention model (raw acc+residual2
waveforms) and LightGBM (tabular acc+residual1+residual2 features), plus
optional L/R-earring averaging. The two feature caches
(cache/features_{w}s.pkl, cache/raw_res2_{w}s.pkl) are built from the SAME
row order (verified: identical participants arrays, identical y, no rows
dropped) so they can be indexed positionally without re-joining.

Blend weight is chosen PER FOLD using only that fold's own validation split
(a small grid search over w in [0, 0.05, ..., 1] minimizing validation MAE)
-- never the held-out test participant's labels. This is the same
discipline as mae_improvements_eval.py's gate_schedule_candidates elsewhere
in this scaffold: tune on val, apply to test.

Usage:
  python3 final_ensemble_push.py --window-sec 8 --epochs 25 --participants P7,P8   # smoke test
  python3 final_ensemble_push.py --window-sec 8 --epochs 25                          # full LOSO
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import pickle
import time

import numpy as np
import torch

from cnn_attention_loso import CACHE_DIR as CNN_CACHE_DIR, DEVICE, train_one_fold
from loso_eval import load_cache, make_regressor, select_feature_indices

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PAIR_TOLERANCE_MS = 1000


def round_nonneg(pred):
    return np.maximum(0, np.round(pred)).astype(np.int64)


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


def pair_left_right(participants, devices, timestamps, mask):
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


def run(window_sec, epochs, patience, hidden, lr, batch_size, val_frac, seed, feature_set, participants_filter,
        gbm_model, tag):
    t0 = time.time()
    with open(os.path.join(CNN_CACHE_DIR, f"raw_res2_{window_sec}s.pkl"), "rb") as f:
        raw_cache = pickle.load(f)
    Xraw, y, participants = raw_cache["X"], raw_cache["y"], raw_cache["participants"]

    tab_cache = load_cache(window_sec)
    feat_idx = select_feature_indices(tab_cache["feature_names"], feature_set)
    Xtab = np.nan_to_num(tab_cache["X"][:, feat_idx], nan=0.0, posinf=0.0, neginf=0.0)
    devices, timestamps = tab_cache["devices"], tab_cache["timestamps"]
    assert np.array_equal(tab_cache["participants"], participants), "cache row-order mismatch"
    assert np.array_equal(tab_cache["y"], y), "cache row-order mismatch"

    uniq = sorted(set(participants))
    if participants_filter:
        uniq = [p for p in uniq if p in participants_filter]

    per_fold, per_fold_paired = [], []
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

        # --- LightGBM (tabular acc+residual1+residual2 features) ---
        reg = make_regressor(gbm_model, seed=seed)
        reg.fit(Xtab[train_idx], y[train_idx])
        pred_gbm_val = np.maximum(0.0, reg.predict(Xtab[val_idx]))
        pred_gbm_test = np.maximum(0.0, reg.predict(Xtab[test_mask]))

        w, blend_val_mae = best_blend_weight(pred_cnn_val, pred_gbm_val, y[val_idx])
        blend_test = w * pred_cnn_test + (1 - w) * pred_gbm_test
        rounded = round_nonneg(blend_test)
        m_raw = regression_metrics(y[test_mask], blend_test)
        m_rounded = regression_metrics(y[test_mask], rounded)
        per_fold.append({"participant": held_out, "n_test": int(test_mask.sum()), "blend_w_cnn": float(w),
                          "cnn_val_mae": cnn_val_mae, "blend_val_mae": blend_val_mae,
                          "metrics_raw": m_raw, "metrics_rounded": m_rounded})

        # L/R pairing on the blended prediction
        pairs = pair_left_right(participants, devices, timestamps, test_mask)
        if len(pairs) >= 4:
            test_idx_global = np.where(test_mask)[0]
            pos_of = {gi: k for k, gi in enumerate(test_idx_global)}
            l_local = np.array([pos_of[a] for a, _b in pairs])
            r_local = np.array([pos_of[b] for _a, b in pairs])
            paired_pred = (blend_test[l_local] + blend_test[r_local]) / 2.0
            paired_y = (y[test_mask][l_local] + y[test_mask][r_local]) / 2.0
            rounded_paired = round_nonneg(paired_pred)
            m_paired = regression_metrics(paired_y, rounded_paired)
            per_fold_paired.append({"participant": held_out, "n_pairs": len(pairs), "metrics_rounded": m_paired})

        print(f"[{i}/{len(uniq)}] held_out={held_out} cnn_val_mae={cnn_val_mae:.3f} blend_w_cnn={w:.2f} "
              f"blend_val_mae={blend_val_mae:.3f} test_mae={m_rounded['mae']:.3f} r2={m_rounded['r2']:.3f}"
              + (f" paired_mae={m_paired['mae']:.3f}" if len(pairs) >= 4 else "")
              + f" ({time.time() - fold_t0:.0f}s)", flush=True)

    mean_mae = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold]))
    std_mae = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold]))
    mean_r2 = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold]))
    result = {"window_sec": window_sec, "model": "cnn_gbm_blend", "gbm_model": gbm_model,
              "feature_set": feature_set, "hidden": hidden,
              "mean_rounded_mae": mean_mae, "std_rounded_mae": std_mae,
              "mae_per_sec": mean_mae / window_sec, "mean_rounded_r2": mean_r2,
              "per_fold": per_fold, "duration_seconds": round(time.time() - t0, 2),
              "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if per_fold_paired:
        mean_mae_p = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold_paired]))
        mean_r2_p = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold_paired]))
        result["lr_paired"] = {"mean_rounded_mae": mean_mae_p, "mae_per_sec": mean_mae_p / window_sec,
                                "mean_rounded_r2": mean_r2_p, "per_fold": per_fold_paired}

    print(f"\n=== CNN+GBM blend LOSO: mae={mean_mae:.4f}+/-{std_mae:.4f} mae_per_sec={mean_mae / window_sec:.4f} "
          f"r2={mean_r2:.4f}", end="")
    if per_fold_paired:
        print(f"  | L/R-paired: mae={mean_mae_p:.4f} mae_per_sec={mean_mae_p / window_sec:.4f} r2={mean_r2_p:.4f}",
              end="")
    print(f"  ({(time.time() - t0) / 60:.1f}m total) ===")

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
    ap.add_argument("--feature-set", default="acc_plus_res1_res2")
    ap.add_argument("--gbm-model", default="lightgbm", choices=["lightgbm", "xgboost", "histgbm"])
    ap.add_argument("--participants", type=str, default=None)
    ap.add_argument("--tag", default="cnn_gbm_blend")
    args = ap.parse_args()

    participants_filter = args.participants.split(",") if args.participants else None
    run(args.window_sec, args.epochs, args.patience, args.hidden, args.lr, args.batch_size, args.val_frac,
        args.seed, args.feature_set, participants_filter, args.gbm_model, args.tag)

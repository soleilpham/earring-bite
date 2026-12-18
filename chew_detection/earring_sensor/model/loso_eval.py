"""Genuine leave-one-subject-out (participant-grouped) evaluation for
chew_count regression on top of the leak-free feature cache built by
build_feature_cache.py. No ground-truth eating_label/chew_times_ms is used
anywhere upstream of this (see feature_pipeline.py's module docstring) --
every fold trains only on OTHER participants' rows and predicts on the
held-out participant's own rows using only their raw-signal-derived
features, matching real single-new-user deployment.

Metric convention matches the rest of this scaffold (see web_app/templates/
new.html): rounded-nonnegative-int MAE per fold, aggregated as
mean_rounded_mae +/- std across folds, and mae_per_sec = mean_rounded_mae /
window_sec ("fairest cross-window comparison").

Usage:
  python3 loso_eval.py --window-sec 8 --model lightgbm
  python3 loso_eval.py --window-sec 8 --model hurdle_lightgbm
  python3 loso_eval.py --window-sec 8 --model all --feature-set all
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(THIS_DIR, "cache")
RESULTS_DIR = os.path.join(THIS_DIR, "results")


def load_cache(window_sec: int) -> dict:
    path = os.path.join(CACHE_DIR, f"features_{window_sec}s.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def round_nonneg(pred: np.ndarray) -> np.ndarray:
    return np.maximum(0, np.round(pred)).astype(np.int64)


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(len(y_true))}


# ---------------------------------------------------------------------------
# Feature-subset selection
# ---------------------------------------------------------------------------
def select_feature_indices(feature_names: list[str], feature_set: str) -> list[int]:
    if feature_set == "all":
        return list(range(len(feature_names)))

    def has_any(name, subs):
        return any(s in name for s in subs)

    if feature_set == "acc_only":
        keep = ["acc_x", "acc_y", "acc_z", "acc_mag", "jerk_mag", "vel_"]
    elif feature_set == "no_residual2":
        return [i for i, n in enumerate(feature_names) if "res2" not in n]
    elif feature_set == "residual2_only":
        keep = ["res2"]
    elif feature_set == "acc_plus_res2":
        keep = ["acc_x", "acc_y", "acc_z", "acc_mag", "jerk_mag", "vel_", "res2"]
    elif feature_set == "acc_plus_res1":
        keep = ["acc_x", "acc_y", "acc_z", "acc_mag", "jerk_mag", "vel_", "_res1_"]
    elif feature_set == "acc_plus_res1_res2":
        keep = ["acc_x", "acc_y", "acc_z", "acc_mag", "jerk_mag", "vel_", "_res1_", "res2"]
    elif feature_set == "ppg_only":
        keep = ["ppg_ir", "ppg_green", "res2", "res1", "sp_"]
    elif feature_set == "no_sp":
        return [i for i, n in enumerate(feature_names) if not n.startswith("sp_")]
    else:
        raise ValueError(f"unknown feature_set {feature_set!r}")
    return [i for i, n in enumerate(feature_names) if has_any(n, keep)]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_regressor(model_name: str, seed: int = 0):
    if model_name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=400, num_leaves=31, learning_rate=0.03,
                                  subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
                                  random_state=seed, verbosity=-1)
    if model_name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                 random_state=seed, verbosity=0)
    if model_name == "histgbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=400, max_leaf_nodes=31, learning_rate=0.05,
                                              l2_regularization=1.0, random_state=seed)
    if model_name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, max_depth=14, n_jobs=-1, random_state=seed)
    if model_name == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=400, max_depth=18, n_jobs=-1, random_state=seed)
    if model_name == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=5.0, random_state=seed)
    raise ValueError(f"unknown model {model_name!r}")


def make_classifier(model_name: str, seed: int = 0):
    if model_name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, random_state=seed, verbosity=-1)
    if model_name in ("xgboost", "histgbm", "rf", "extratrees", "ridge"):
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=31, learning_rate=0.05,
                                               random_state=seed)
    raise ValueError(f"unknown model {model_name!r}")


def fit_predict_direct(model_name, X_train, y_train, X_test, seed=0):
    reg = make_regressor(model_name, seed=seed)
    reg.fit(X_train, y_train)
    return np.maximum(0.0, reg.predict(X_test))


def fit_predict_hurdle(model_name, X_train, y_train, X_test, seed=0):
    """Two-part 'hurdle' model: classify chew/no-chew, then regress the
    count conditional on chew>0, multiply by P(chew) at predict time (a
    soft hurdle -- avoids a hard cutoff that would throw away the
    classifier's calibrated uncertainty)."""
    y_bin = (y_train > 0).astype(int)
    clf = make_classifier(model_name, seed=seed)
    clf.fit(X_train, y_bin)
    p_chew = clf.predict_proba(X_test)[:, 1]

    pos_mask = y_train > 0
    reg = make_regressor(model_name, seed=seed)
    if pos_mask.sum() >= 10:
        reg.fit(X_train[pos_mask], y_train[pos_mask])
        count_given_chew = np.maximum(0.0, reg.predict(X_test))
    else:
        count_given_chew = np.full(X_test.shape[0], y_train[pos_mask].mean() if pos_mask.sum() else 0.0)
    return p_chew * count_given_chew


PREDICT_FNS = {"direct": fit_predict_direct, "hurdle": fit_predict_hurdle}


# ---------------------------------------------------------------------------
# LOSO driver
def participant_self_normalize(X: np.ndarray, participants: np.ndarray) -> np.ndarray:
    """Z-scores each feature column using THAT participant's own mean/std,
    computed across all of their own windows (no label/target ever used --
    only the participant's own unlabeled raw-signal-derived features). This
    is legitimate at real deployment: once a new user is wearing the
    device, you have their full unlabeled sensor stream and can compute
    personal baselines (resting PPG amplitude, motion baseline, skin-tone-
    driven signal offset, etc.) without ever needing their chew counts.
    Removes between-participant baseline differences while preserving
    within-participant relative deviations -- which is what should
    actually correlate with chewing."""
    out = np.empty_like(X)
    for p in np.unique(participants):
        mask = participants == p
        Xp = X[mask]
        mu = Xp.mean(axis=0)
        sd = Xp.std(axis=0) + 1e-6
        out[mask] = (Xp - mu) / sd
    return out


# ---------------------------------------------------------------------------
def run_loso(window_sec: int, model_name: str, strategy: str, feature_set: str, seed: int = 0,
             standardize: bool = False, participant_norm: bool = False) -> dict:
    cache = load_cache(window_sec)
    X_full, y, participants = cache["X"], cache["y"], cache["participants"]
    feature_names = cache["feature_names"]
    feat_idx = select_feature_indices(feature_names, feature_set)
    X = X_full[:, feat_idx]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if participant_norm:
        X = participant_self_normalize(X, participants)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    uniq_participants = sorted(set(participants))
    predict_fn = PREDICT_FNS[strategy]

    per_fold = []
    t0 = time.time()
    for held_out in uniq_participants:
        test_mask = participants == held_out
        train_mask = ~test_mask
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        if standardize:
            mu, sd = X_train.mean(axis=0), X_train.std(axis=0) + 1e-6
            X_train = (X_train - mu) / sd
            X_test = (X_test - mu) / sd

        pred = predict_fn(model_name, X_train, y_train, X_test, seed=seed)
        rounded = round_nonneg(pred)
        m_raw = regression_metrics(y_test, pred)
        m_rounded = regression_metrics(y_test, rounded)
        per_fold.append({"participant": held_out, "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
                          "metrics_raw": m_raw, "metrics_rounded": m_rounded})

    mean_rounded_mae = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold]))
    std_rounded_mae = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold]))
    mean_rounded_r2 = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold]))
    std_rounded_r2 = float(np.std([f["metrics_rounded"]["r2"] for f in per_fold]))
    mean_raw_mae = float(np.mean([f["metrics_raw"]["mae"] for f in per_fold]))

    result = {
        "window_sec": window_sec, "model": model_name, "strategy": strategy, "feature_set": feature_set,
        "n_features": len(feat_idx), "n_participants": len(uniq_participants),
        "mean_rounded_mae": mean_rounded_mae, "std_rounded_mae": std_rounded_mae,
        "mae_per_sec": mean_rounded_mae / window_sec,
        "mean_rounded_r2": mean_rounded_r2, "std_rounded_r2": std_rounded_r2,
        "mean_raw_mae": mean_raw_mae,
        "per_fold": per_fold, "duration_seconds": round(time.time() - t0, 2),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--model", default="lightgbm",
                     choices=["lightgbm", "xgboost", "histgbm", "rf", "extratrees", "ridge"])
    ap.add_argument("--strategy", default="direct", choices=["direct", "hurdle"])
    ap.add_argument("--feature-set", default="all",
                     choices=["all", "acc_only", "no_residual2", "residual2_only", "ppg_only", "no_sp",
                              "acc_plus_res2", "acc_plus_res1", "acc_plus_res1_res2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--participant-norm", action="store_true",
                     help="z-score each feature per-participant using that participant's own unlabeled stats")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    result = run_loso(args.window_sec, args.model, args.strategy, args.feature_set, args.seed, args.standardize,
                       args.participant_norm)
    print(f"=== LOSO window={args.window_sec}s model={args.model} strategy={args.strategy} "
          f"feature_set={args.feature_set} ===")
    print(f"  mean_rounded_mae = {result['mean_rounded_mae']:.4f} +/- {result['std_rounded_mae']:.4f}")
    print(f"  mae_per_sec      = {result['mae_per_sec']:.4f}  (target < 0.77)")
    print(f"  mean_rounded_r2  = {result['mean_rounded_r2']:.4f} +/- {result['std_rounded_r2']:.4f}")
    for f in result["per_fold"]:
        print(f"    {f['participant']:>4s}  n_test={f['n_test']:5d}  mae={f['metrics_rounded']['mae']:.3f}  "
              f"r2={f['metrics_rounded']['r2']:.3f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    tag = args.tag or f"{args.model}_{args.strategy}_{args.feature_set}"
    out_path = os.path.join(RESULTS_DIR, f"loso_clean_{tag}_{args.window_sec}s.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved -> {out_path}")

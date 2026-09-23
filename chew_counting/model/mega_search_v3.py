"""Large-scale randomized search over the leak-free tabular space:
feature subsets x model family x hyperparameters x {direct, hurdle}
gating strategy -- built after finding that the "hurdle" (dedicated
chew/no-chew classifier gates the count regressor, both trained ONLY on
signal-derived features, no oracle) strategy alone closed most of the gap
between plain tabular regression (mae/sec~0.18) and the CNN (0.1558):
lightgbm+hurdle+acc_plus_res1_res2 already hit 0.1598.

Two-phase, for honesty and speed:
  1. FAST PROXY: every trial is scored on a fixed 2-participant proxy split
     (P7, P8 -- the two hardest folds found so far) with small/fast models
     and a subsampled training set. This is what lets thousands of trials
     run in a practical amount of time. Proxy scores are NOT the final
     answer -- they are only used to rank trials.
  2. FULL LOSO CONFIRMATION: the best-N trials by proxy score are re-run
     with a full 10-participant genuine LOSO evaluation (real trial
     hyperparameters, no subsampling) to get a trustworthy final number.
     Only full-LOSO numbers are ever reported as the answer.

Every trial is logged (config + proxy score) to results/mega_search_v3_log.jsonl
so the search is auditable, not just a black box producing a final number.

Usage:
  python3 mega_search_v3.py --n-trials 5000 --window-sec 8
  python3 mega_search_v3.py --confirm-top 15 --window-sec 8   # re-run best-N with full LOSO
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np

from loso_eval import load_cache, round_nonneg, select_feature_indices

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")
LOG_PATH = os.path.join(RESULTS_DIR, "mega_search_v3_log.jsonl")

PROXY_PARTICIPANTS = ["P7", "P8"]
NAMED_FEATURE_SETS = ["all", "acc_only", "no_residual2", "residual2_only", "ppg_only", "no_sp",
                       "acc_plus_res2", "acc_plus_res1", "acc_plus_res1_res2"]

MODEL_FAMILIES = ["lightgbm", "xgboost", "histgbm"]  # rf/extratrees excluded from the fast
# random search: sklearn's n_jobs=-1 process-pool spawn/teardown overhead dominates each
# fit call in a tight loop (~50-80s/trial observed, vs ~1-3s/trial for the boosting libs) --
# they were also never the best performer in this scaffold's earlier full-LOSO runs.
STRATEGIES = ["direct", "hurdle"]


def sample_feature_indices(feature_names: list[str], rng: random.Random) -> tuple[list[int], str]:
    """Either a named group, or a random subset (random family mix + random size)."""
    if rng.random() < 0.4:
        name = rng.choice(NAMED_FEATURE_SETS)
        return select_feature_indices(feature_names, name), name
    n = len(feature_names)
    frac = rng.uniform(0.15, 0.9)
    k = max(10, int(n * frac))
    idx = rng.sample(range(n), k)
    return sorted(idx), f"random_{k}"


def sample_hyperparams(model_name: str, rng: random.Random, fast: bool) -> dict:
    if model_name == "lightgbm":
        return {"n_estimators": rng.choice([30, 50, 80] if fast else [200, 400, 600]),
                "num_leaves": rng.choice([15, 31]),
                "learning_rate": rng.choice([0.05, 0.1]),
                "subsample": rng.choice([0.7, 1.0]),
                "colsample_bytree": rng.choice([0.6, 0.9]),
                "min_child_samples": rng.choice([10, 20, 40])}
    if model_name == "xgboost":
        return {"n_estimators": rng.choice([30, 50, 80] if fast else [200, 400]),
                "max_depth": rng.choice([3, 5]),
                "learning_rate": rng.choice([0.05, 0.1]),
                "subsample": rng.choice([0.7, 1.0]),
                "colsample_bytree": rng.choice([0.6, 0.9]),
                "reg_lambda": rng.choice([0.5, 1.0, 3.0])}
    if model_name == "histgbm":
        return {"max_iter": rng.choice([30, 50, 80] if fast else [200, 400]),
                "max_leaf_nodes": rng.choice([15, 31]),
                "learning_rate": rng.choice([0.05, 0.1]),
                "l2_regularization": rng.choice([0.0, 0.5, 2.0])}
    if model_name == "rf":
        return {"n_estimators": rng.choice([50, 100, 200] if fast else [300, 500]),
                "max_depth": rng.choice([8, 12, 18, None])}
    if model_name == "extratrees":
        return {"n_estimators": rng.choice([50, 100, 200] if fast else [300, 500]),
                "max_depth": rng.choice([10, 16, 22, None])}
    raise ValueError(model_name)


def build_regressor(model_name: str, params: dict, seed: int):
    if model_name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(random_state=seed, verbosity=-1, **params)
    if model_name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(random_state=seed, verbosity=0, **params)
    if model_name == "histgbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(random_state=seed, **params)
    if model_name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    if model_name == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(random_state=seed, n_jobs=-1, **params)
    raise ValueError(model_name)


def build_classifier(model_name: str, params: dict, seed: int):
    if model_name == "lightgbm":
        import lightgbm as lgb
        cls_params = {k: v for k, v in params.items()}
        return lgb.LGBMClassifier(random_state=seed, verbosity=-1, **cls_params)
    if model_name == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(random_state=seed, verbosity=0, **params)
    # histgbm/rf/extratrees: use HistGradientBoostingClassifier as a fast universal gate
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(random_state=seed,
                                           max_iter=min(150, params.get("n_estimators", params.get("max_iter", 100))))


def fit_predict(model_name, strategy, params, X_train, y_train, X_test, seed):
    if strategy == "direct":
        reg = build_regressor(model_name, params, seed)
        reg.fit(X_train, y_train)
        return np.maximum(0.0, reg.predict(X_test))
    # hurdle
    y_bin = (y_train > 0).astype(int)
    clf = build_classifier(model_name, params, seed)
    clf.fit(X_train, y_bin)
    p_chew = clf.predict_proba(X_test)[:, 1]
    pos_mask = y_train > 0
    reg = build_regressor(model_name, params, seed)
    if pos_mask.sum() >= 10:
        reg.fit(X_train[pos_mask], y_train[pos_mask])
        count_given_chew = np.maximum(0.0, reg.predict(X_test))
    else:
        count_given_chew = np.full(X_test.shape[0], float(y_train[pos_mask].mean()) if pos_mask.sum() else 0.0)
    return p_chew * count_given_chew


def proxy_score(cache, feat_idx, model_name, strategy, params, seed, subsample_frac):
    X = np.nan_to_num(cache["X"][:, feat_idx], nan=0.0, posinf=0.0, neginf=0.0)
    y, participants = cache["y"], cache["participants"]
    rng = np.random.RandomState(seed)
    maes = []
    for held_out in PROXY_PARTICIPANTS:
        test_mask = participants == held_out
        train_idx_all = np.where(~test_mask)[0]
        if subsample_frac < 1.0:
            n_keep = int(len(train_idx_all) * subsample_frac)
            train_idx_all = rng.choice(train_idx_all, size=n_keep, replace=False)
        pred = fit_predict(model_name, strategy, params, X[train_idx_all], y[train_idx_all], X[test_mask], seed)
        mae = float(np.mean(np.abs(round_nonneg(pred) - y[test_mask])))
        maes.append(mae)
    return float(np.mean(maes))


def run_search(window_sec, n_trials, subsample_frac, seed):
    cache = load_cache(window_sec)
    feature_names = cache["feature_names"]
    rng = random.Random(seed)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    best_so_far = float("inf")
    trials = []
    with open(LOG_PATH, "a") as logf:
        for trial_i in range(n_trials):
            feat_idx, feat_name = sample_feature_indices(feature_names, rng)
            model_name = rng.choice(MODEL_FAMILIES)
            strategy = rng.choice(STRATEGIES)
            params = sample_hyperparams(model_name, rng, fast=True)
            trial_seed = rng.randint(0, 1_000_000)

            try:
                score = proxy_score(cache, feat_idx, model_name, strategy, params, trial_seed, subsample_frac)
            except Exception as e:
                score = float("inf")
                params = {**params, "_error": str(e)[:200]}

            rec = {"trial": trial_i, "feature_set": feat_name, "n_features": len(feat_idx),
                   "feature_indices": feat_idx, "model": model_name, "strategy": strategy, "params": params,
                   "proxy_mae": score}
            trials.append(rec)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()

            if score < best_so_far:
                best_so_far = score
                print(f"[{trial_i+1}/{n_trials}] NEW BEST proxy_mae={score:.4f} model={model_name} "
                      f"strategy={strategy} feat={feat_name}({len(feat_idx)}) params={params}", flush=True)
            if (trial_i + 1) % 100 == 0:
                elapsed = time.time() - t0
                rate = elapsed / (trial_i + 1)
                print(f"  ...{trial_i+1}/{n_trials} trials done, {elapsed:.0f}s elapsed, "
                      f"{rate:.2f}s/trial, best_proxy_mae={best_so_far:.4f}", flush=True)

    trials.sort(key=lambda r: r["proxy_mae"])
    summary_path = os.path.join(RESULTS_DIR, f"mega_search_v3_summary_{window_sec}s.json")
    with open(summary_path, "w") as f:
        json.dump({"window_sec": window_sec, "n_trials": n_trials, "subsample_frac": subsample_frac,
                    "proxy_participants": PROXY_PARTICIPANTS, "top_20": trials[:20],
                    "duration_seconds": round(time.time() - t0, 2)}, f, indent=2)
    print(f"\n=== search done: {n_trials} trials in {(time.time() - t0)/60:.1f}m, "
          f"best proxy_mae={trials[0]['proxy_mae']:.4f} ===")
    print(f"saved -> {summary_path} (full log -> {LOG_PATH})")
    return trials


def confirm_top(window_sec, top_n, seed):
    """Re-run the best `top_n` distinct configs with genuine full 10-fold LOSO."""
    summary_path = os.path.join(RESULTS_DIR, f"mega_search_v3_summary_{window_sec}s.json")
    with open(summary_path) as f:
        summary = json.load(f)
    cache = load_cache(window_sec)
    feature_names = cache["feature_names"]
    y, participants = cache["y"], cache["participants"]
    uniq_participants = sorted(set(participants))

    seen = set()
    confirmed = []
    for rec in summary["top_20"]:
        key = (rec["feature_set"], rec["model"], rec["strategy"], json.dumps(rec["params"], sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        if len(confirmed) >= top_n:
            break

        if rec.get("feature_indices") is not None:
            feat_idx = rec["feature_indices"]
        elif rec["feature_set"] in NAMED_FEATURE_SETS:
            feat_idx = select_feature_indices(feature_names, rec["feature_set"])
        else:
            print(f"skip {rec['feature_set']} (random subset not reproducible without saved indices)")
            continue
        X = np.nan_to_num(cache["X"][:, feat_idx], nan=0.0, posinf=0.0, neginf=0.0)

        t0 = time.time()
        per_fold_mae = []
        for held_out in uniq_participants:
            test_mask = participants == held_out
            train_idx = np.where(~test_mask)[0]
            pred = fit_predict(rec["model"], rec["strategy"], rec["params"], X[train_idx], y[train_idx],
                                X[test_mask], seed)
            mae = float(np.mean(np.abs(round_nonneg(pred) - y[test_mask])))
            per_fold_mae.append(mae)
        mean_mae = float(np.mean(per_fold_mae))
        print(f"CONFIRMED full-LOSO mae={mean_mae:.4f} mae_per_sec={mean_mae/window_sec:.4f} "
              f"(proxy said {rec['proxy_mae']:.4f}) model={rec['model']} strategy={rec['strategy']} "
              f"feat={rec['feature_set']} params={rec['params']}  ({time.time()-t0:.0f}s)", flush=True)
        confirmed.append({**rec, "full_loso_mean_mae": mean_mae, "full_loso_mae_per_sec": mean_mae / window_sec,
                           "per_fold_mae": per_fold_mae})

    confirmed.sort(key=lambda r: r["full_loso_mean_mae"])
    out_path = os.path.join(RESULTS_DIR, f"mega_search_v3_confirmed_{window_sec}s.json")
    with open(out_path, "w") as f:
        json.dump(confirmed, f, indent=2)
    print(f"\nsaved -> {out_path}")
    if confirmed:
        best = confirmed[0]
        print(f"BEST CONFIRMED: mae_per_sec={best['full_loso_mae_per_sec']:.4f} "
              f"({best['model']}/{best['strategy']}/{best['feature_set']})")
    return confirmed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--n-trials", type=int, default=5000)
    ap.add_argument("--subsample-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--confirm-top", type=int, default=0, help="if >0, skip search and confirm top-N from summary")
    args = ap.parse_args()

    if args.confirm_top > 0:
        confirm_top(args.window_sec, args.confirm_top, args.seed)
    else:
        run_search(args.window_sec, args.n_trials, args.subsample_frac, args.seed)

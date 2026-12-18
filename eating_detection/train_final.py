"""Fit the released eating model on ALL participants and save it for deployment.

Same recipe as `train_v5.py --span 12 --prefix v2b` (the paper's model): ear-agnostic
rows, raw + within-recording-z features, bilateral block, two ExtraTrees (200 trees,
seed 0) over disjoint accelerometer / PPG columns, fused as
    p = 0.65 * p_acc + 0.35 * p_ppg,   eating if p >= 0.41   (released operating point)
LOSO numbers for this recipe: reference/final_model.json (macro-F1 0.9637, 96.1% daily-wear
specificity). This script only refits on everyone; it does not re-evaluate.

    ../.venv/bin/python train_final.py            # -> results/eating_model_final.joblib
"""
from __future__ import annotations

import argparse, json, os, sys, time

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eon import design, model as M
from train_ear_agnostic import load_cache, align
from train_v4 import bilateral_lookup, attach
from train_v5 import groups

HERE = os.path.dirname(os.path.abspath(__file__))
OP = json.load(open(os.path.join(HERE, "reference", "final_model.json")))["operating_points"]["released"]


def main(a):
    L = load_cache(os.path.join(a.cache, "v2b_meal_w12_left.npz"))
    R = load_cache(os.path.join(a.cache, "v2b_meal_w12_right.npz"))
    ci_l, ci_r, names = align(L, R)
    F = np.concatenate([L["features"][:, ci_l], R["features"][:, ci_r]])
    y = np.concatenate([L["y"], R["y"]])
    part = np.concatenate([L["participant"].astype(str), R["participant"].astype(str)])
    t0 = np.concatenate([L["t0_ms"], R["t0_ms"]])
    bil, bkey, bnames = bilateral_lookup(os.path.join(a.cache, "v3_meal_w12.npz"))
    F = attach(part, t0, F, bil, bkey)
    all_names = list(names) + list(bnames)
    gi_acc, gi_ppg = groups(all_names)
    X = design.build(F, part, t0, 0, "both")
    half = F.shape[1]
    cols = {"acc": gi_acc + [i + half for i in gi_acc], "ppg": gi_ppg + [i + half for i in gi_ppg]}
    use = np.flatnonzero(y >= 0)
    print(f"{len(use):,} ear-rows from {len(set(part[use]))} participants", flush=True)
    clfs = {}
    for k, cc in cols.items():
        t = time.time()
        clf = M.make({"n_estimators": a.trees, "min_samples_leaf": 1, "max_features": "sqrt", "seed": 0})
        clf.fit(X[np.ix_(use, cc)], y[use])
        clfs[k] = clf
        print(f"  {k}: {len(cc)} cols, fit {time.time()-t:.0f}s", flush=True)
    bundle = {"clf_acc": clfs["acc"], "clf_ppg": clfs["ppg"],
              "cols_acc": cols["acc"], "cols_ppg": cols["ppg"],
              "feature_names": all_names, "per_ear_names": list(names), "bilateral_names": list(bnames),
              "weight_acc": OP["weight"], "threshold": OP["threshold"], "span_s": 12,
              "participants": sorted(set(part[use].tolist()), key=lambda s: int(s[1:])),
              "loso_reference": {k: OP["in_meal"][k] for k in ("f1_macro", "accuracy", "recall", "roc_auc")}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    joblib.dump(bundle, a.out, compress=3)
    print(f"-> {a.out} ({os.path.getsize(a.out)/1e6:.0f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "eating_model_final.joblib"))
    main(ap.parse_args())

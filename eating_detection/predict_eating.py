"""Score windows with the saved final eating model (`train_final.py`).

Inputs are feature files written by `build_cache_v2.py` (one per earring, either the
in-meal file or a `*_outside_features.npz`) and, optionally, the matching
`build_cache_v3.py` bilateral file. Give one earring or both; a window seen by both
earrings is scored once per earring and the two probabilities are averaged, exactly as
in training. Features are z-scored within each participant over the rows given, so
pass a whole recording (or day), not a handful of windows.

    ../.venv/bin/python predict_eating.py --left L.npz --right R.npz [--bilateral B.npz] --out preds.csv
"""
from __future__ import annotations

import argparse, csv, os, sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eon import design
from train_ear_agnostic import load_cache, combine
from train_v4 import bilateral_lookup, attach

HERE = os.path.dirname(os.path.abspath(__file__))


def load_ear(path, names):
    c = load_cache(path)
    ix = {n: i for i, n in enumerate(c["names"])}
    miss = [n for n in names if n not in ix]
    if miss:
        raise SystemExit(f"{path}: {len(miss)} model features missing, e.g. {miss[:3]}")
    n = len(c["features"])
    part = c["participant"].astype(str)
    if len(part) == 1 and n > 1:                     # outside files store it once
        part = np.repeat(part, n)
    return c["features"][:, [ix[k] for k in names]], part, c["t0_ms"].astype(np.int64)


def main(a):
    B = joblib.load(a.model)
    Fs, Ps, Ts = [], [], []
    for p in (a.left, a.right):
        if p:
            F, P, T = load_ear(p, B["per_ear_names"])
            Fs.append(F); Ps.append(P); Ts.append(T)
    if not Fs:
        raise SystemExit("give --left and/or --right")
    F, part, t0 = np.concatenate(Fs), np.concatenate(Ps), np.concatenate(Ts)
    nb = len(B["bilateral_names"])
    if a.bilateral:
        with np.load(a.bilateral, allow_pickle=False) as d:
            if d["participant"].shape[0] == 1 and d["features"].shape[0] > 1:
                # outside-format bilateral file: build the lookup by hand
                nm = [str(n) for n in d["feature_names"]]
                cc = [nm.index(n) for n in B["bilateral_names"]]
                who = str(d["participant"][0])
                bil = d["features"][:, cc].astype(np.float32)
                bkey = {(who, int(t)): i for i, t in enumerate(d["t0_ms"])}
            else:
                bil, bkey, _ = bilateral_lookup(a.bilateral)
        F = attach(part, t0, F, bil, bkey)
    else:                                            # single-ear convention: zeros, has_both = 0
        F = np.concatenate([F, np.zeros((len(F), nb), np.float32)], axis=1)
    X = design.build(F, part, t0, 0, "both")
    pa = B["clf_acc"].predict_proba(X[:, B["cols_acc"]])[:, 1]
    pp = B["clf_ppg"].predict_proba(X[:, B["cols_ppg"]])[:, 1]
    keep = np.ones(len(part), bool)
    key, pa_w, n_ears = combine(part, t0, pa, keep)
    _, pp_w, _ = combine(part, t0, pp, keep)
    w, th = B["weight_acc"], B["threshold"]
    p = w * pa_w + (1 - w) * pp_w
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["participant", "t0_ms", "n_ears", "p_acc", "p_ppg", "p_eating", "eating"])
        rows = sorted(zip(key, n_ears, pa_w, pp_w, p), key=lambda r: (r[0].split("|")[0], int(r[0].split("|")[1])))
        for k, n, x1, x2, x in rows:
            who, t = k.split("|")
            wr.writerow([who, t, int(n), f"{x1:.4f}", f"{x2:.4f}", f"{x:.4f}", int(x >= th)])
    print(f"{len(p):,} windows, {(p >= th).mean()*100:.1f}% eating (w={w}, threshold={th}) -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "results", "eating_model_final.joblib"))
    ap.add_argument("--left"); ap.add_argument("--right"); ap.add_argument("--bilateral")
    ap.add_argument("--out", default="eating_predictions.csv")
    main(ap.parse_args())

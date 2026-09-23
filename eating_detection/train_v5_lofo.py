"""Leave-one-food-out for the released architecture.

LOSO holds out a person; this holds out a food across every participant, cutting
each recording midway through the idle gap between consecutive bouts. Every
participant appears on both sides of a food fold by construction, so it measures
transfer to an unseen TEXTURE and not to an unseen person, and its scores are not
comparable to LOSO's.

Three leakage paths open here that LOSO does not have, because the fold boundary
falls inside a recording rather than between recordings:

  1. windows step 1 s but are 12 s long, so two windows either side of a boundary
     share samples -- closed by keeping a window only when its whole span falls
     inside one food span;
  2. both ear-rows of a window must stay together -- they carry the same label
     and the same moment;
  3. the within-recording z block is otherwise fitted over a recording that spans
     every food -- closed by passing the fold's training rows to `design.build`.

The estimator, the sensor split and the fusion weight are exactly those of the
released model; only the fold definition changes.
"""
from __future__ import annotations

import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eon import design, model as M, splits
from eon.metrics import metrics
from train_ear_agnostic import load_cache, align, combine
from train_v4 import bilateral_lookup, attach
from train_v5 import groups, THS
from crossval_windows import spans_from_labels


def prf(cm):
    (tn, fp), (fn, tp) = cm
    f = lambda a, b: a / b if b else 0.0
    return {"p0": f(tn, tn + fn), "r0": f(tn, tn + fp),
            "p1": f(tp, tp + fp), "r1": f(tp, tp + fn),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main(a):
    L = load_cache(os.path.join(a.cache, f"{a.prefix}_meal_w{a.span}_left.npz"))
    R = load_cache(os.path.join(a.cache, f"{a.prefix}_meal_w{a.span}_right.npz"))
    ci_l, ci_r, names = align(L, R)
    F = np.concatenate([L["features"][:, ci_l], R["features"][:, ci_r]])
    y = np.concatenate([L["y"], R["y"]])
    part = np.concatenate([L["participant"].astype(str), R["participant"].astype(str)])
    t0 = np.concatenate([L["t0_ms"], R["t0_ms"]])
    food = np.concatenate([L["food"].astype(str), R["food"].astype(str)])
    bnames = []
    if a.bilateral:
        bil, bkey, bnames = bilateral_lookup(os.path.join(a.cache, f"v3_meal_w{a.span}.npz"))
        F = attach(part, t0, F, bil, bkey)
    gi_acc, gi_ppg = groups(list(names) + list(bnames))
    usable = y >= 0
    spans = spans_from_labels(part, t0, food, a.span)
    print(f"{len(y):,} ear-rows · {int(usable.sum()):,} binary · "
          f"{len(spans)} recordings, {sorted({f for sp in spans.values() for f,_,_ in sp})}",
          flush=True)

    YT, PA, PP, KEY, TT, FD = [], [], [], [], [], []
    for f_, tr, te in splits.food_folds(part, t0, spans, usable, 0):
        t = time.time()
        X = design.build(F, part, t0, 0, "both", rows=tr)   # z from training rows only
        half = F.shape[1]
        cols = {"acc": gi_acc + [i + half for i in gi_acc],
                "ppg": gi_ppg + [i + half for i in gi_ppg]}
        pr = {}
        for k, cc in cols.items():
            clf = M.make({"n_estimators": a.trees, "min_samples_leaf": 1,
                          "max_features": "sqrt", "seed": 0})
            clf.fit(X[np.ix_(tr, cc)], y[tr])
            pr[k] = clf.predict_proba(X[np.ix_(te, cc)])[:, 1]
        YT.append(y[te]); PA.append(pr["acc"]); PP.append(pr["ppg"])
        KEY.append(part[te]); TT.append(t0[te]); FD.append(np.full(len(te), f_))
        print(f"  {f_:9s} train={len(tr):6,} test={len(te):5,}  ({time.time()-t:.0f}s)",
              flush=True)
        del X

    YT = np.concatenate(YT); PA = np.concatenate(PA); PP = np.concatenate(PP)
    KEY = np.concatenate(KEY); TT = np.concatenate(TT); FD = np.concatenate(FD)
    P = a.weight * PA + (1 - a.weight) * PP
    ku, pu, cnt = combine(KEY, TT, P, np.ones(len(P), bool))
    lab = {f"{p}|{int(t)}": v for p, t, v in zip(KEY, TT, YT)}
    fd = {f"{p}|{int(t)}": v for p, t, v in zip(KEY, TT, FD)}
    yu = np.array([lab[k] for k in ku]); fu = np.array([fd[k] for k in ku])
    res, out = {}, {}
    for f_ in sorted(set(fu.tolist())):
        s = fu == f_
        m = metrics(yu[s], (pu[s] >= a.threshold).astype(int))
        res[f_] = {"n": int(s.sum()), **m, **prf(m["confusion_matrix"])}
        print(f"  {f_:9s} n={int(s.sum()):5,} acc={m['accuracy']:.4f} "
              f"f1m={m['f1_macro']:.4f}")
    m = metrics(yu, (pu >= a.threshold).astype(int), pu)
    # single-sensor readouts on the SAME folds, each at its own best threshold, so a
    # modality figure can put LOFO beside LOSO without a second run
    _, pau, _ = combine(KEY, TT, PA, np.ones(len(PA), bool))
    _, ppu, _ = combine(KEY, TT, PP, np.ones(len(PP), bool))
    np.savez(a.out.replace(".json", "_probs.npz"), key=ku, y=yu, food=fu,
             p_acc=pau, p_ppg=ppu, p_fused=pu)
    single = {}
    for nm, pv in (("accelerometer only", pau), ("PPG only", ppu)):
        th = max(THS, key=lambda t: metrics(yu, (pv >= t).astype(int))["f1_macro"])
        single[nm] = {"threshold": float(th),
                      "pooled": metrics(yu, (pv >= th).astype(int)),
                      "per_food": {f_: metrics(yu[fu == f_], (pv[fu == f_] >= th).astype(int))
                                   for f_ in sorted(set(fu.tolist()))}}
        print(f"  {nm:22s} tau={th:.2f} f1m={single[nm]['pooled']['f1_macro']:.4f} "
              f"acc={single[nm]['pooled']['accuracy']:.4f}")
    out = {"per_food": res, "pooled": {"n": int(len(yu)), **m, **prf(m["confusion_matrix"])},
           "single_sensor": single,
           "weight": a.weight, "threshold": a.threshold, "span_s": a.span}
    print(f"\nPOOLED n={len(yu):,} acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f} "
          f"bal={m['balanced_accuracy']:.4f} auc={m['roc_auc']:.4f}")
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"-> {a.out}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--span", type=int, default=12)
    ap.add_argument("--prefix", default="v2b")
    ap.add_argument("--cache", default=os.path.join(here, "cache"))
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--weight", type=float, default=0.65)
    ap.add_argument("--threshold", type=float, default=0.41)
    ap.add_argument("--no-bilateral", dest="bilateral", action="store_false")
    ap.add_argument("--out", default=os.path.join(here, "results", "lofo_w12.json"))
    main(ap.parse_args())

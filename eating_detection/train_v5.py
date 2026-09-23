"""Two models over disjoint sensors, because the sensors do different jobs.

Measured on this data:
  accelerometer   AUC 0.936 for eating vs not      -- the DETECTOR
  PPG             the top eight features separating the model's own idle false
                  alarms from real eating are all PPG -- the REJECTER

A single flat feature vector makes those compete inside one impurity criterion:
accelerometer columns dominate the splits because they carry the bigger main
effect, and the PPG evidence that would kill a false alarm is spent on splits it
does not need. Training them separately and combining the probabilities lets each
sensor do the job it is good at.

This is the same late fusion that worked for the two earrings and failed for two
near-identical models. The condition that decides it is whether the members make
DIFFERENT mistakes; disjoint sensors is the strongest version of that available
here. Coherence features name both sensors and go to both models.
"""
from __future__ import annotations

import argparse, glob, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eon import design, model as M, splits
from eon.metrics import metrics
from train_ear_agnostic import strip_ear, load_cache, align, combine
from train_v4 import bilateral_lookup, attach

THS = np.round(np.arange(0.10, 0.91, 0.01), 2)


def groups(names):
    acc, ppg = [], []
    for i, n in enumerate(names):
        has_acc, has_ppg = "acc" in n, "ppg" in n
        if has_acc and has_ppg:            # coherence: belongs to both
            acc.append(i); ppg.append(i)
        elif has_acc:
            acc.append(i)
        elif has_ppg:
            ppg.append(i)
        else:                              # has_both, n_ears: context for both
            acc.append(i); ppg.append(i)
    return acc, ppg


def main(a):
    L = load_cache(os.path.join(a.cache, f"{a.prefix}_meal_w{a.span}_left.npz"))
    R = load_cache(os.path.join(a.cache, f"{a.prefix}_meal_w{a.span}_right.npz"))
    ci_l, ci_r, names = align(L, R)
    F = np.concatenate([L["features"][:, ci_l], R["features"][:, ci_r]])
    y = np.concatenate([L["y"], R["y"]])
    part = np.concatenate([L["participant"].astype(str), R["participant"].astype(str)])
    t0 = np.concatenate([L["t0_ms"], R["t0_ms"]])
    bnames = []
    if a.bilateral:
        bil, bkey, bnames = bilateral_lookup(os.path.join(a.cache, f"v3_meal_w{a.span}.npz"))
        F = attach(part, t0, F, bil, bkey)
    all_names = list(names) + list(bnames)
    gi_acc, gi_ppg = groups(all_names)
    usable = y >= 0
    X = design.build(F, part, t0, 0, "both")
    half = F.shape[1]
    cols = {"acc": [i for i in gi_acc] + [i + half for i in gi_acc],
            "ppg": [i for i in gi_ppg] + [i + half for i in gi_ppg]}
    print(f"{len(y):,} ear-rows · accelerometer model {len(cols['acc']):,} cols · "
          f"PPG model {len(cols['ppg']):,} cols", flush=True)

    OUT, OB = {}, {}
    for tag in ("left", "right"):
        for p in sorted(glob.glob(os.path.join(a.cache, f"{a.prefix}_out_w{a.span}_{tag}",
                                               "*_outside_features.npz"))):
            with np.load(p, allow_pickle=False) as f:
                who = str(f["participant"][0])
                nm = [strip_ear(str(x)) for x in f["feature_names"]]
                ix = {n: i for i, n in enumerate(nm)}
                FF = f["features"][:, [ix[n] for n in names if n in ix]].astype(np.float64)
                FF = np.clip(np.nan_to_num(FF, nan=0.0, posinf=1e6, neginf=-1e6),
                             -1e6, 1e6).astype(np.float32)
                OUT.setdefault(who, []).append(
                    {"F": FF, "label": f["label"], "t0": f["t0_ms"]})
    for p in (sorted(glob.glob(os.path.join(a.cache, f"v3_out_w{a.span}",
                                            "*_outside_features.npz"))) if a.bilateral else []):
        with np.load(p, allow_pickle=False) as f:
            nm = [str(n) for n in f["feature_names"]]
            cc = [i for i, n in enumerate(nm) if n.startswith("bil_")] + [nm.index("has_both")]
            OB[str(f["participant"][0])] = (f["features"][:, cc].astype(np.float32),
                                            {int(t): i for i, t in enumerate(f["t0_ms"])})

    P = {k: np.full(len(y), np.nan) for k in cols}
    W = {k: [] for k in cols}; WK, WT = [], []
    for p, tr, te in splits.loso_folds(part, usable):
        t = time.time()
        odat = None
        if p in OUT and (p in OB or not a.bilateral):
            parts = []
            bmat, bidx = OB.get(p, (None, None))
            for st in OUT[p]:
                rows = np.flatnonzero(st["label"] == 0)
                sub = st["F"][rows]
                if a.bilateral:
                    ii = np.array([bidx.get(int(v), -1) for v in st["t0"][rows]])
                    add = np.zeros((len(rows), bmat.shape[1]), np.float32)
                    add[ii >= 0] = bmat[ii[ii >= 0]]
                    sub = np.concatenate([sub, add], axis=1)
                Z = (sub - sub.mean(0)) / (sub.std(0) + 1e-6)
                parts.append((np.concatenate([sub, Z], 1), st["t0"][rows], p))
            odat = parts
        for k, cc in cols.items():
            clf = M.make({"n_estimators": a.trees, "min_samples_leaf": 1,
                          "max_features": "sqrt", "seed": 0})
            clf.fit(X[np.ix_(tr, cc)], y[tr])
            P[k][te] = clf.predict_proba(X[np.ix_(te, cc)])[:, 1]
            if odat:
                for OD, tt, who in odat:
                    W[k].append(np.concatenate(
                        [clf.predict_proba(OD[s:s+4000][:, cc])[:, 1]
                         for s in range(0, len(OD), 4000)]))
        if odat:
            for OD, tt, who in odat:
                WK.append(np.full(len(OD), who)); WT.append(tt)
        print(f"  {p:5s} n={len(te):6,} ({time.time()-t:.0f}s)", flush=True)

    if not WK:                      # no daily-wear cache for this span: in-meal only
        ku, pu, cnt = combine(part, t0, P["acc"], usable)
        ylab = {f"{q}|{int(v)}": w for q, v, w in zip(part[usable], t0[usable], y[usable])}
        yu = np.array([ylab[k] for k in ku])
        # the two streams, so a later figure can score any fold or weight without a refit
        _, pa_, _ = combine(part, t0, P["acc"], usable)
        _, pp_, _ = combine(part, t0, P["ppg"], usable)
        np.savez(a.out.replace(".json", "_probs.npz"), key=ku, y=yu, n_ears=cnt,
                 p_acc=pa_, p_ppg=pp_)
        res = {}
        for nm2, w in [("accelerometer only", 1.0), ("PPG only", 0.0)] + \
                      [(f"{w:.2f} acc", w) for w in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8)]:
            _, pw_, _ = combine(part, t0, w * P["acc"] + (1 - w) * P["ppg"], usable)
            b = max(({"threshold": float(th), **metrics(yu, (pw_ >= th).astype(int))}
                     for th in THS), key=lambda r: r["f1_macro"])
            res[nm2] = {"best_in_meal": b, "at_targets": ["--", "--"]}
            print(f"{nm2:22s} in-meal f1m={b['f1_macro']:.4f} acc={b['accuracy']:.4f} "
                  f"(tau={b['threshold']:.2f})")
        json.dump(res, open(a.out, "w"), indent=1, default=float)
        print(f"\n-> {a.out}")
        return
    WK, WT = np.concatenate(WK), np.concatenate(WT)
    res = {}
    ku, _, cnt = combine(part, t0, P["acc"], usable)
    ylab = {f"{q}|{int(v)}": w for q, v, w in zip(part[usable], t0[usable], y[usable])}
    yu = np.array([ylab[k] for k in ku])
    pw = {}
    for k in cols:
        _, pw[k], _ = combine(part, t0, P[k], usable)
    _, wacc, _ = combine(WK, WT, np.concatenate(W["acc"]), np.ones(len(WK), bool))
    _, wppg, _ = combine(WK, WT, np.concatenate(W["ppg"]), np.ones(len(WK), bool))
    # keep the two probability streams so any later weighting costs no refit
    # wild keys are kept too, so the weight and threshold can be chosen per fold
    # from the OTHER participants only -- see the nested block below
    wk, _, _ = combine(WK, WT, np.concatenate(W["acc"]), np.ones(len(WK), bool))
    np.savez(a.out.replace(".json", "_probs.npz"), key=ku, y=yu, n_ears=cnt,
             p_acc=pw["acc"], p_ppg=pw["ppg"], w_acc=wacc, w_ppg=wppg, w_key=wk)
    rules = {"accelerometer only": (pw["acc"], wacc), "PPG only": (pw["ppg"], wppg),
             "product": (np.sqrt(pw["acc"] * pw["ppg"]), np.sqrt(wacc * wppg)),
             "min": (np.minimum(pw["acc"], pw["ppg"]), np.minimum(wacc, wppg))}
    for w in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
        rules[f"{w:.2f} acc"] = (w * pw["acc"] + (1 - w) * pw["ppg"],
                                 w * wacc + (1 - w) * wppg)
    print(f"\n{'rule':22s} {'best in-meal':>14s} {'@96%':>16s} {'@97%':>16s}")
    for nm2, (pu, wp) in rules.items():
        rows = [{"threshold": float(th), **metrics(yu, (pu >= th).astype(int)),
                 "wild": float((wp < th).mean())} for th in THS]
        b = max(rows, key=lambda r: r["f1_macro"])
        cells = []
        for tg in a.targets:
            ok = [r for r in rows if r["wild"] >= tg]
            bb = max(ok, key=lambda r: r["f1_macro"]) if ok else None
            cells.append(f"{bb['f1_macro']:.4f}/{bb['accuracy']:.4f}" if bb else "      --       ")
        res[nm2] = {"best_in_meal": b, "at_targets": cells}
        print(f"{nm2:22s} {b['f1_macro']:.4f}({b['wild']*100:4.1f}%) " + " ".join(cells))
    # ── nested: choose weight AND threshold on the other participants only ──
    wparts = np.array([k.split("|")[0] for k in wk])
    iparts = np.array([k.split("|")[0] for k in ku])
    WGRID = np.round(np.arange(0.40, 0.96, 0.05), 2)
    for target in a.targets:
        held_pred, held_y = [], []
        for q in sorted(set(iparts.tolist()), key=lambda x: int(x[1:])):
            tr_i, tr_w = iparts != q, wparts != q
            if tr_w.sum() == 0 or (wparts == q).sum() == 0:
                continue
            best = None
            for w in WGRID:
                pin = w * pw["acc"][tr_i] + (1 - w) * pw["ppg"][tr_i]
                win = w * wacc[tr_w] + (1 - w) * wppg[tr_w]
                for th in THS:
                    if float((win < th).mean()) < target:
                        continue
                    f = metrics(yu[tr_i], (pin >= th).astype(int))["f1_macro"]
                    if best is None or f > best[0]:
                        best = (f, float(w), float(th))
            if best is None:
                continue
            _, w, th = best
            te = iparts == q
            held_pred.append(((w * pw["acc"][te] + (1 - w) * pw["ppg"][te]) >= th).astype(int))
            held_y.append(yu[te])
        if held_y:
            m = metrics(np.concatenate(held_y), np.concatenate(held_pred))
            res[f"nested_at_{target}"] = m
            print(f"NESTED (weight+threshold chosen on the other participants), "
                  f"target wild>={target*100:.0f}%: f1m={m['f1_macro']:.4f} "
                  f"acc={m['accuracy']:.4f} bal={m['balanced_accuracy']:.4f}")
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", type=int, default=12)
    ap.add_argument("--cache", default=os.path.join(here, "cache"))
    ap.add_argument("--prefix", default="v2",
                    help="cache family: v2 (base blocks) or v2b (+rhythmicity, +PPG quality)")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--no-bilateral", dest="bilateral", action="store_false",
                    help="skip the v3 bilateral block (worth ~0.001, doubles cache time)")
    ap.add_argument("--targets", nargs="*", type=float, default=[0.96, 0.97])
    ap.add_argument("--out", default=os.path.join(here, "results", "v5_w12.json"))
    main(ap.parse_args())

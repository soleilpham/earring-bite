"""Everything the model section quotes, in one file.

The paper's tables and its figures must not be able to disagree, so both read
this. It is assembled from the stored run outputs -- per-window held-out
probabilities and the sweep JSONs -- and nothing here is typed by hand.

Operating points: the released one satisfies daily-wear specificity >= 0.96, and
a stricter alternative reaches >= 0.97. Each is the threshold maximising in-meal
macro-F1 subject to that constraint, with the sensor-fusion weight chosen the
same way.
"""
from __future__ import annotations

import argparse, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eon.metrics import metrics

THS = np.round(np.arange(0.10, 0.91, 0.01), 2)
WEIGHTS = np.round(np.arange(0.40, 0.96, 0.05), 2)


def prf(cm):
    (tn, fp), (fn, tp) = cm
    f = lambda a, b: a / b if b else 0.0
    p0, r0 = f(tn, tn + fn), f(tn, tn + fp)
    p1, r1 = f(tp, tp + fp), f(tp, tp + fn)
    return {"p0": p0, "r0": r0, "f0": f(2 * p0 * r0, p0 + r0) if p0 + r0 else 0.0,
            "p1": p1, "r1": r1, "f1": f(2 * p1 * r1, p1 + r1) if p1 + r1 else 0.0,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main(a):
    d = np.load(a.probs, allow_pickle=False)
    key = d["key"].astype(str); y = d["y"]; pa = d["p_acc"]; pp = d["p_ppg"]
    wkey = d["w_key"].astype(str); wa = d["w_acc"]; wp = d["w_ppg"]
    part = np.array([k.split("|")[0] for k in key])
    wpart = np.array([k.split("|")[0] for k in wkey])
    out = {"span_s": a.span, "n_windows": int(len(y)),
           "eating_frac": float((y == 1).mean()),
           "n_wild_windows": int(len(wa)),
           "participants": sorted(set(part.tolist()), key=lambda x: int(x[1:])),
           "wild_participants": sorted(set(wpart.tolist()), key=lambda x: int(x[1:]))}

    # ── the operating curve, over weight x threshold ────────────────────────
    curve = []
    for w in WEIGHTS:
        pi, wi = w * pa + (1 - w) * pp, w * wa + (1 - w) * wp
        for th in THS:
            m = metrics(y, (pi >= th).astype(int))
            curve.append({"weight": float(w), "threshold": float(th),
                          "f1_macro": m["f1_macro"], "accuracy": m["accuracy"],
                          "balanced_accuracy": m["balanced_accuracy"],
                          "wild": float((wi < th).mean())})
    out["curve"] = curve

    out["operating_points"] = {}
    for tag, target in (("released", 0.96), ("strict", 0.97)):
        ok = [r for r in curve if r["wild"] >= target]
        best = max(ok, key=lambda r: r["f1_macro"])
        w, th = best["weight"], best["threshold"]
        pi, wi = w * pa + (1 - w) * pp, w * wa + (1 - w) * wp
        m = metrics(y, (pi >= th).astype(int), pi)
        per, perw = {}, {}
        for q in out["participants"]:
            s = part == q
            mm = metrics(y[s], (pi[s] >= th).astype(int))
            per[q] = {"n": int(s.sum()), "f1_macro": mm["f1_macro"],
                      "accuracy": mm["accuracy"],
                      "balanced_accuracy": mm["balanced_accuracy"],
                      **prf(mm["confusion_matrix"])}
        for q in out["wild_participants"]:
            s = wpart == q
            fp = int((wi[s] >= th).sum())
            perw[q] = {"n": int(s.sum()), "fp": fp, "tn": int(s.sum()) - fp,
                       "accuracy": float(1 - fp / s.sum()),
                       "false_alarm_min_per_hour": float(fp / s.sum() * 60)}
        FP = sum(v["fp"] for v in perw.values()); N = sum(v["n"] for v in perw.values())
        out["operating_points"][tag] = {
            "target": target, "weight": w, "threshold": th,
            "in_meal": {**m, **prf(m["confusion_matrix"]), "per_participant": per},
            "wild": {"n": N, "fp": FP, "tn": N - FP, "accuracy": float(1 - FP / N),
                     "false_alarm_min_per_hour": float(FP / N * 60),
                     "per_participant": perw}}

    # ── each sensor alone, at its own best threshold ────────────────────────
    for tag, (pi, wi) in (("accelerometer", (pa, wa)), ("ppg", (pp, wp))):
        rows = [{"threshold": float(th), **metrics(y, (pi >= th).astype(int)),
                 "wild": float((wi < th).mean())} for th in THS]
        out.setdefault("single_sensor", {})[tag] = {
            "best_in_meal": max(rows, key=lambda r: r["f1_macro"]),
            "at_0.96": max([r for r in rows if r["wild"] >= .96],
                           key=lambda r: r["f1_macro"], default=None)}

    # ── what the two sensors disagree about ─────────────────────────────────
    A, P = (pa >= .45).astype(int), (pp >= .45).astype(int)
    fp, fn, tp = (A == 1) & (y == 0), (A == 0) & (y == 1), (A == 1) & (y == 1)
    out["disagreement"] = {
        "agreement_rate": float((A == P).mean()),
        "acc_fp": int(fp.sum()), "ppg_rescues": float((P[fp] == 0).mean()),
        "acc_fn": int(fn.sum()), "ppg_recovers": float((P[fn] == 1).mean()),
        "acc_tp": int(tp.sum()), "ppg_contradicts": float((P[tp] == 0).mean())}

    # ── the span sweep, from the per-span runs ──────────────────────────────
    spans = {}
    for p in sorted(glob.glob(os.path.join(a.results, "ear_agnostic_w*.json"))):
        s = int(os.path.basename(p).split("_w")[-1].split(".")[0])
        j = json.load(open(p))
        if "all windows" in j:
            spans[s] = {"f1_macro": j["all windows"]["f1_macro"],
                        "accuracy": j["all windows"]["accuracy"],
                        "n": j["all windows"]["n"]}
    out["span_sweep_in_meal"] = spans
    # the fused architecture, at the spans it was run on -- kept separate because
    # a single-model number and a sensor-split number are not the same quantity
    fused = {}
    for p in sorted(glob.glob(os.path.join(a.results, "v5_w*.json"))):
        base = os.path.basename(p)
        if "_probs" in base or "nested" in base:
            continue
        s_ = base.split("_w")[-1].split("_")[0].split(".")[0]
        if not s_.isdigit():
            continue
        j = json.load(open(p))
        best = max((v["best_in_meal"]["f1_macro"] for k, v in j.items()
                    if isinstance(v, dict) and "best_in_meal" in v), default=None)
        if best is not None:
            fused[int(s_)] = max(fused.get(int(s_), 0.0), best)
    out["span_sweep_fused"] = fused
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    op = out["operating_points"]
    print(f"span {a.span}s · {out['n_windows']:,} windows · "
          f"{out['n_wild_windows']:,} daily-wear windows")
    for tag, v in op.items():
        print(f"  {tag:9s} w={v['weight']:.2f} τ={v['threshold']:.2f}  "
              f"in-meal f1={v['in_meal']['f1_macro']:.4f} acc={v['in_meal']['accuracy']:.4f} "
              f"bal={v['in_meal']['balanced_accuracy']:.4f}  "
              f"wild {v['wild']['accuracy']*100:.2f}% "
              f"({v['wild']['false_alarm_min_per_hour']:.1f} min/h)")
    print(f"-> {a.out}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probs", default=os.path.join(here, "results", "v5_w16_v2b_bil_probs.npz"))
    ap.add_argument("--results", default=os.path.join(here, "results"))
    ap.add_argument("--span", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(here, "results", "final_model.json"))
    main(ap.parse_args())

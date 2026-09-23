"""One row per window: averaged per-ear evidence, plus what the ears disagree about.

The v2 cache made one row per (window, earring) and averaged the predictions.
That is the right way to get coverage and it doubles the training rows, but it
throws away the bilateral structure -- and the literature review puts L/R
asymmetry as the most promising untested discriminator for this hardware, because
chewing is unilateral while whole-head motion is not, and because chew rate
entrains to step rate (2:1) so frequency alone cannot separate chewing from gait.

So a row here is one WINDOW, holding:

  per-ear block   the v2 features, averaged over the earrings that recorded the
                  window -- always defined, so a one-eared window is scored by
                  the same model with the same columns
  bilateral block amplitude ratio, cross-correlation peak and lag, and chew-band
                  coherence between the two ears -- defined ONLY when both
                  recorded, zero-filled otherwise
  has_both        the flag that tells the estimator which of those two worlds it
                  is in, so it can route rather than average over them

That is the fusion component: one model, both inputs when they exist, either one
alone when they do not, and nothing imputed.
"""
from __future__ import annotations

import argparse, glob, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_v2 as V

BASE = ["ppg_ir", "ppg_green", "acc_x", "acc_y", "acc_z",
        "ppg_ir_no_wander", "ppg_green_no_wander",
        "ppg_ir_no_heartbeat_and_wander", "ppg_green_no_heartbeat_and_wander"]

# the bilateral column list is fixed up front, so a chunk that happens to hold no
# two-ear window still emits the same columns (zero-filled) and chunks stay
# concatenable -- the presence flag, not the column count, says which world a row
# is in
_D = np.zeros((2, len(BASE), 256), np.float32)
BIL_NAMES = V.bilateral_block(_D, _D, BASE)[1]


def finite(F):
    """New blocks divide (amplitude ratios, perfusion index) and take moments of
    near-constant windows, so they can emit inf or nan; trees reject both."""
    F = np.nan_to_num(np.asarray(F, np.float64), nan=0.0,
                      posinf=1e6, neginf=-1e6)
    return np.clip(F, -1e6, 1e6).astype(np.float32)


def read(path, ear):
    with np.load(path, allow_pickle=False) as f:
        cols = [f"{ear}_{c}" for c in BASE]
        if not all(c in f.files for c in cols):
            return None
        raw = np.stack([f[c] for c in cols], 1).astype(np.float32)
        out = {"raw": raw, "t0": f["time_ms"].astype(np.float64),
               "lab": f["eating_label"].astype(np.int64)}
        out["food"] = (f["food_label"].astype(str) if "food_label" in f.files
                       else np.full(len(out["lab"]), ""))
    ok = np.isfinite(raw).all(axis=(1, 2))
    return {k: v[ok] for k, v in out.items()}


def per_ear(raw):
    blocks = [V.per_channel(raw, BASE), V.abs_power(raw, BASE),
              V.coherence_block(raw, [f"R_{c}" for c in BASE]),
              V.rhythmicity_block(raw, BASE), V.ppg_quality_block(raw, BASE)]
    names = sum([list(b[1]) for b in blocks], [])
    return np.concatenate([b[0] for b in blocks], axis=1), names


def main(a):
    who_of = lambda p: "P" + os.path.basename(p).split("_P")[-1].split("__")[0].replace(".npz", "")
    lefts = {who_of(p): p for p in glob.glob(os.path.join(a.left, "Study_data_P*.npz"))}
    rights = {who_of(p): p for p in glob.glob(os.path.join(a.right, "Study_data_P*.npz"))}
    people = sorted(set(lefts) | set(rights), key=lambda x: int(x[1:]))
    if a.outside:
        os.makedirs(a.out, exist_ok=True)
    acc = {k: [] for k in ("features", "y", "label3", "participant", "t0_ms", "food")}
    names = None
    for who in people:
        t = time.time()
        L = read(lefts[who], "L") if who in lefts else None
        R = read(rights[who], "R") if who in rights else None
        keys = {}
        if L is not None:
            for i, k in enumerate(L["t0"]):
                keys.setdefault(int(k), [None, None])[0] = i
        if R is not None:
            for i, k in enumerate(R["t0"]):
                keys.setdefault(int(k), [None, None])[1] = i
        order = sorted(keys)
        li = np.array([keys[k][0] if keys[k][0] is not None else -1 for k in order])
        ri = np.array([keys[k][1] if keys[k][1] is not None else -1 for k in order])
        both = (li >= 0) & (ri >= 0)
        rows, lab3, food = [], [], []
        for s in range(0, len(order), a.chunk):
            sl = slice(s, s + a.chunk)
            lo, ro, bo = li[sl], ri[sl], both[sl]
            n = len(lo)
            FL = FR = None
            if (lo >= 0).any():
                FL, names_pe = per_ear(L["raw"][lo[lo >= 0]])
            if (ro >= 0).any():
                FR, names_pe = per_ear(R["raw"][ro[ro >= 0]])
            width = (FL if FL is not None else FR).shape[1]
            acc_pe = np.zeros((n, width), np.float32); cnt = np.zeros((n, 1), np.float32)
            if FL is not None:
                acc_pe[lo >= 0] += finite(FL); cnt[lo >= 0] += 1
            if FR is not None:
                acc_pe[ro >= 0] += finite(FR); cnt[ro >= 0] += 1
            mean_pe = acc_pe / np.maximum(cnt, 1)
            bil = np.zeros((n, len(BIL_NAMES)), np.float32); names_bi = BIL_NAMES
            if bo.any():
                bl, _ = V.bilateral_block(L["raw"][lo[bo]], R["raw"][ro[bo]], BASE)
                bil[bo] = finite(bl)
            rows.append(finite(np.concatenate(
                [mean_pe, bil, bo[:, None].astype(np.float32), cnt], axis=1)))
            names = names_pe + names_bi + ["has_both", "n_ears"]
            lab3.append(np.where(lo[:] >= 0, (L["lab"][np.maximum(lo, 0)] if L is not None else 0),
                                 (R["lab"][np.maximum(ro, 0)] if R is not None else 0)))
            food.append(np.where(lo[:] >= 0, (L["food"][np.maximum(lo, 0)] if L is not None else ""),
                                 (R["food"][np.maximum(ro, 0)] if R is not None else "")))
        F = np.concatenate(rows); lab3 = np.concatenate(lab3); food = np.concatenate(food)
        t0 = np.array(order, np.float64)
        if a.outside:
            np.savez(os.path.join(a.out, f"{who}_outside_features.npz"),
                     features=F, label=lab3, t0_ms=t0, participant=np.array([who]),
                     feature_names=np.array(names, dtype="<U80"))
        else:
            acc["features"].append(F); acc["y"].append(np.where(lab3 == 2, -1, lab3))
            acc["label3"].append(lab3); acc["participant"].append(np.full(len(lab3), who))
            acc["t0_ms"].append(t0); acc["food"].append(food)
        print(f"  {who:5s} {len(order):7,} windows x {F.shape[1]} feats "
              f"({int(both.sum()):,} two-ear, {int((~both).sum()):,} one-ear)  "
              f"({time.time()-t:.0f}s)", flush=True)
    if not a.outside:
        c = {k: np.concatenate(v) for k, v in acc.items()}
        c["feature_names"] = np.array(names, dtype="<U80")
        np.savez(a.out, **c)
        b = c["y"] >= 0
        print(f"\n{len(c['y']):,} windows x {c['features'].shape[1]} features · "
              f"{int(b.sum()):,} binary ({(c['y'][b]==1).mean()*100:.1f}% eating)")
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--outside", action="store_true")
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())

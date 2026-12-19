"""H3: fuse lateral mouth-stretch channels (from saved landmarks, nose-chin scaled) into the jaw signal.
Each channel: fill -> band-pass -> robust z -> /20 s RMS, sign and lag (+-0.3 s) set label-free per session
from its cross-correlation with the baseline jaw, then averaged with chin + jawOpen at weight w.
Weight chosen LOPO (max pooled label F1@0.15 on training participants; w=0 = baseline).
Also: per-chew discrimination (AUC) of the lateral features for true vs false baseline chews.
Writes results/h3_fusion.csv, results/h3_fusion_perpid.csv, results/h3_auc.csv."""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common as C

SIDS = C.sessions()
PIDS = sorted({C.pid(s) for s in SIDS}, key=lambda p: int(p[1:]))
CHANS = ["mouth_w", "cheek_w", "jaw_w", "corner_chin", "corner_nose", "lip_out"]
COMBOS = [[c] for c in CHANS] + [["mouth_w", "corner_chin"], ["mouth_w", "jaw_w", "corner_chin"]]
WEIGHTS = [0.25, 0.5, 1.0]


def run(args):
    sid, chans, w = args
    npz = os.path.join(C.OUT, sid, "landmarks.npz")
    lat, _ = C.lat_raw(npz)
    f, _ = C.detect_ext(npz, dict(extra_channels=[(c, w) for c in chans]), extra=lat)
    r = C.score(f.t.values, C.session_ref(sid)); r.update(sid=sid, pid=C.pid(sid), combo="+".join(chans), w=w)
    return r


def auc(pos, neg):
    from scipy.stats import mannwhitneyu
    if len(pos) < 5 or len(neg) < 5:
        return np.nan
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    return mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))


if __name__ == "__main__":
    # AUC of per-chew lateral features: baseline chews matched (label +-0.25 AND audio +-0.25) vs matched by neither
    rows = []
    for s in SIDS:
        f = pd.read_csv(os.path.join(C.RES, "feats", f"{s}.csv")); R = C.session_ref(s)
        f = f[(f.t >= R["lo"]) & (f.t <= R["hi"])].copy()
        f["lab"] = C.matched_mask(f.t.values, R["lab"], .25); f["aud"] = C.matched_mask(f.t.values, R["aud"], .25)
        rows.append(f)
    A = pd.concat(rows)
    pos, neg = A[A.lab & A.aud], A[~A.lab & ~A.aud]
    cols = [c for c in A.columns if c.startswith("lat_")] + ["rel_rms", "rel_amp", "amp_chin", "amp_jo", "prominence"]
    au = pd.DataFrame([dict(feature=c, auc_all=auc(pos[c], neg[c]),
                            auc_closed_mouth=auc(pos[c][pos.amp_jo < pos.amp_jo.quantile(.25)], neg[c][neg.amp_jo < pos.amp_jo.quantile(.25)]))
                       for c in cols])
    print(f"true (lab&aud) {len(pos)}  false (neither) {len(neg)}"); print(au.round(3).to_string(index=False))
    au.to_csv(os.path.join(C.RES, "h3_auc.csv"), index=False, float_format="%.4f")

    jobs = [(s, c, w) for c in COMBOS for w in WEIGHTS for s in SIDS]
    with Pool(3) as p:
        res = pd.DataFrame(p.map(run, jobs, chunksize=4))
    base = pd.DataFrame([dict(C.score(pd.read_csv(os.path.join(C.RES, "feats", f"{s}.csv")).t.values, C.session_ref(s)), sid=s, pid=C.pid(s))
                         for s in SIDS])
    res.to_csv(os.path.join(C.RES, "h3_fusion_raw.csv"), index=False)
    bp = C.pooled(base); bpp = {p: C.pooled(g)["f1_15"] for p, g in base.groupby("pid")}
    out, perp = [], []
    for combo, g in res.groupby("combo"):
        cache = {0.0: base, **{w: gg for w, gg in g.groupby("w")}}
        held, ch = [], {}
        for p in PIDS:
            best = max(cache, key=lambda w: C.pooled(cache[w][cache[w].pid != p])["f1_15"])
            ch[p] = best; held.append(cache[best][cache[best].pid == p])
        held = pd.concat(held); vp = C.pooled(held)
        d = np.array([C.pooled(gg)["f1_15"] - bpp[p] for p, gg in held.groupby("pid")])
        fixed = {w: C.pooled(gg) for w, gg in g.groupby("w")}
        row = dict(combo=combo, chosen_w=",".join(f"{v:g}" for v in sorted(set(ch.values()))),
                   **{f"d_{k}": vp[k] - bp[k] for k in ("f1_15", "f1_25", "f1_aud", "cnt_err")},
                   pids_up=int((d > 1e-4).sum()), pids_down=int((d < -1e-4).sum()),
                   **{f"fixed_w{w:g}_dF1": fixed[w]["f1_15"] - bp["f1_15"] for w in WEIGHTS},
                   **{f"fixed_w{w:g}_dAud": fixed[w]["f1_aud"] - bp["f1_aud"] for w in WEIGHTS})
        out.append(row)
    out = pd.DataFrame(out)
    print(out.round(4).to_string(index=False))
    out.to_csv(os.path.join(C.RES, "h3_fusion.csv"), index=False, float_format="%.4f")

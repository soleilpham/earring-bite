"""Participant-held-out evaluation of post-hoc chew filters (H1 amplitude floor, H2 post-bite settle).

For each variant (a keep-rule with one threshold), the threshold is chosen by leave-one-participant-out:
max pooled label F1@0.15 on the 13 training participants, applied to the held-out one. Variants are
scored per participant and pooled: label F1 at +-0.15 / +-0.25 s, median |count error|, audio-ensemble
agreement F1 (+-0.15 / +-0.25 s). Also: what happens to chews outside key-press runs.
Writes results/eval_posthoc.csv, results/eval_posthoc_perpid.csv, results/outside_runs.csv.
"""
import glob
import os

import numpy as np
import pandas as pd

import common as C

SIDS = C.sessions()
F = {s: pd.read_csv(os.path.join(C.RES, "feats", f"{s}.csv")) for s in SIDS}
REF = {s: C.session_ref(s) for s in SIDS}
PIDS = sorted({C.pid(s) for s in SIDS}, key=lambda p: int(p[1:]))


def bout_ids(t, gap=2.0):
    return np.r_[0, np.cumsum(np.diff(t) > gap)] if len(t) else np.array([], int)


def bout_median(f, col, gap=2.0):
    b = bout_ids(f.t.values, gap)
    return pd.Series(f[col].values).groupby(b).transform("median").values


VARIANTS = {
    # name: (rule(f, th) -> keep mask, grid). th = 0 / lowest grid point is ~baseline.
    "H1 rel_rms>=th (chew)": (lambda f, th: f.rel_rms.values >= th, [0, .05, .1, .125, .15, .175, .2, .25, .3, .4]),
    "H1 rel_rms>=th (bout median)": (lambda f, th: bout_median(f, "rel_rms") >= th, [0, .05, .1, .125, .15, .175, .2, .25, .3, .4]),
    "H1 rel_amp>=th (chew)": (lambda f, th: f.rel_amp.values >= th, [-9, 0, .05, .1, .15, .2, .3, .4, .5]),
    "H1 |amp_chin|>=th (IOD units)": (lambda f, th: np.abs(f.amp_chin.values) >= th, [0, .002, .004, .006, .008, .01, .015, .02]),
    "H2 drop if dt_wide10<th s": (lambda f, th: f.dt_wide10.values >= th, [0, .2, .3, .4, .5, .6, .8, 1.0, 1.2]),
    "H2 drop if dt_wide06<th s": (lambda f, th: f.dt_wide06.values >= th, [0, .2, .3, .4, .5, .6, .8, 1.0, 1.2]),
    "H2 drop if dt_wide10<1.2 & settle>th": (lambda f, th: ~((f.dt_wide10.values < 1.2) & (f.settle.values > th)), [99, 4, 3, 2.5, 2, 1.5, 1]),
}
G = [0, .1, .15, .2, .25, .3, .35, .4, .45, .5]
H1X = {
    "H1 bout(gap1.0) median rel_rms": (lambda f, th: bout_median(f, "rel_rms", 1.0) >= th, G),
    "H1 bout(gap3.0) median rel_rms": (lambda f, th: bout_median(f, "rel_rms", 3.0) >= th, G),
    "H1 bout(gap2.0) median rel_rms fine": (lambda f, th: bout_median(f, "rel_rms", 2.0) >= th, G),
    "H1 detector-seg median chew rel_rms": (lambda f, th: pd.Series(f.rel_rms.values).groupby(f.seg.values).transform("median").values >= th, G),
    "H1 detector-seg frame rel_rms": (lambda f, th: f.seg_rel_rms.values >= th, G),
    "H1 bout(gap2.0) median rel_amp": (lambda f, th: bout_median(f, "rel_amp", 2.0) >= th, [-9, 0, .2, .3, .4, .5, .6, .8, 1.0]),
    "H1 bout(gap2.0) max rel_rms": (lambda f, th: pd.Series(f.rel_rms.values).groupby(bout_ids(f.t.values)).transform("max").values >= th, G),
}
H1BEST = lambda f: bout_median(f, "rel_rms", 2.0) >= 0.3
LG = [0, .1, .2, .3, .4, .5, .6, .8]
H3G = {f"H3 gate {c}>=th": (lambda f, th, c=c: f[c].values >= th, LG) for c in ["lat_mouth_w", "lat_corner_chin", "lat_jaw_w"]}
H3G.update({f"H1best + H3 gate {c}>=th": (lambda f, th, c=c: H1BEST(f) & (f[c].values >= th), LG) for c in ["lat_mouth_w", "lat_corner_chin"]})
H3G["H1best + H3 gate max(mouth_w,corner_chin,amp)"] = (lambda f, th: H1BEST(f) & (np.maximum(f.lat_mouth_w.values, f.lat_corner_chin.values) >= th), LG)
H3G["H1best + H2 dt_wide10"] = (lambda f, th: H1BEST(f) & (f.dt_wide10.values >= th), [0, .2, .3, .4, .5, .6, .8])
H3G["H1best + chew rel_amp"] = (lambda f, th: H1BEST(f) & (f.rel_amp.values >= th), [-9, 0, .05, .1, .15, .2, .3])
import sys
if "--h3g" in sys.argv:
    VARIANTS = H3G
if "--h1x" in sys.argv:
    VARIANTS = H1X


def scores(keepfn, th, sids):
    rows = []
    for s in sids:
        f = F[s]
        det = f.t.values[keepfn(f, th)] if len(f) else np.array([])
        r = C.score(det, REF[s]); r["sid"] = s; r["pid"] = C.pid(s)
        rows.append(r)
    return pd.DataFrame(rows)


def lopo(keepfn, grid):
    held, chosen = [], {}
    cache = {th: scores(keepfn, th, SIDS) for th in grid}
    for p in PIDS:
        best = max(grid, key=lambda th: (C.pooled(cache[th][cache[th].pid != p])["f1_15"], -abs(grid.index(th))))
        chosen[p] = best
        held.append(cache[best][cache[best].pid == p])
    return pd.concat(held), chosen


def per_pid(df):
    return pd.DataFrame({p: C.pooled(g) for p, g in df.groupby("pid")}).T


def outside_runs(keepfn, chosen):
    """Chews outside key-press runs (before the first key press, or in pauses > 2 s): how many the
    variant removes, and how many of those the audio ensemble also hears (+-0.25 s)."""
    rows = []
    for s in SIDS:
        f, R = F[s], REF[s]
        th = chosen[C.pid(s)]
        t = f.t.values
        insp = (t >= R["lo"]) & (t <= R["hi"])
        runs = C.runs(R["lab"])
        inr = np.array([any(a - .3 <= x <= b + .3 for a, b in runs) for x in t], bool)
        aud = C.matched_mask(t, R["aud"], 0.25)
        lab = C.matched_mask(t, R["lab"], 0.25)
        k = keepfn(f, th) if len(f) else np.array([], bool)
        o = insp & ~inr
        first = R["lab"][0] if len(R["lab"]) else np.inf
        rows.append(dict(sid=s, out_n=int(o.sum()), out_pre_first=int((o & (t < first)).sum()), out_aud=int((o & aud).sum()),
                         out_removed=int((o & ~k).sum()), out_removed_aud=int((o & ~k & aud).sum()),
                         in_removed=int((insp & inr & ~k).sum()), in_removed_lab=int((insp & inr & ~k & lab).sum()),
                         in_removed_aud=int((insp & inr & ~k & aud).sum())))
    return pd.DataFrame(rows)


SUF = "_h1x" if "--h1x" in sys.argv else "_h3g" if "--h3g" in sys.argv else ""

if __name__ == "__main__":
    base = scores(lambda f, th: np.ones(len(f), bool), 0, SIDS)
    bp = C.pooled(base)
    bpp = per_pid(base)
    out, perp, outs = [], [], []
    print(f"baseline: {', '.join(f'{k} {v:.4f}' for k, v in bp.items() if isinstance(v, float))}  n_det {bp['n_det']} n_lab {bp['n_lab']}")
    for name, (fn, grid) in VARIANTS.items():
        held, chosen = lopo(fn, grid)
        vp = C.pooled(held)
        pp = per_pid(held)
        d = pp.f1_15 - bpp.f1_15
        o = outside_runs(fn, chosen).sum(numeric_only=True)
        row = dict(variant=name, chosen=",".join(f"{v:g}" for v in sorted(set(chosen.values()))),
                   **{f"d_{k}": vp[k] - bp[k] for k in ("f1_15", "f1_25", "f1_aud", "f1_aud25", "cnt_err", "cnt_err_pooled")},
                   n_removed=bp["n_det"] - vp["n_det"], pids_up=int((d > 1e-4).sum()), pids_down=int((d < -1e-4).sum()),
                   **{k: int(v) for k, v in o.items()})
        out.append(row)
        print(f"{name:40s} th {row['chosen']:14s} dF1.15 {row['d_f1_15']:+.4f} dF1.25 {row['d_f1_25']:+.4f} dAud {row['d_f1_aud']:+.4f} "
              f"dCnt {row['d_cnt_err']:+.4f} removed {row['n_removed']:4d} up/down {row['pids_up']}/{row['pids_down']} "
              f"| outside-run removed {row['out_removed']}/{row['out_n']} (audio-confirmed {row['out_removed_aud']}) "
              f"in-run removed {row['in_removed']} (lab {row['in_removed_lab']}, aud {row['in_removed_aud']})")
        pp = pp.assign(variant=name, base_f1_15=bpp.f1_15, base_f1_aud=bpp.f1_aud, base_cnt=bpp.cnt_err,
                       th=[chosen[p] for p in pp.index])
        perp.append(pp)
    pd.DataFrame(out).to_csv(os.path.join(C.RES, f"eval_posthoc{SUF}.csv"), index=False, float_format="%.4f")
    pd.concat(perp).rename_axis("pid").to_csv(os.path.join(C.RES, f"eval_posthoc_perpid{SUF}.csv"), float_format="%.4f")
    bpp.rename_axis("pid").to_csv(os.path.join(C.RES, "baseline_perpid.csv"), float_format="%.4f")

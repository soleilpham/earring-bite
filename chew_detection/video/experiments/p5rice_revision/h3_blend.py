"""H3 with re-extracted blendshapes (sample sessions in results/blend/). Same fusion as h3_fusion.py
(label-free sign/lag per session), weights {0.25, 0.5, 1}, plus per-chew AUC of each blendshape's
peak-to-trough excursion (true = label & audio matched, false = neither). Weight chosen leave-one-
participant-out within the sample. Writes results/h3_blend.csv, results/h3_blend_auc.csv."""
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import signal

import common as C
from h3_fusion import auc

SIDS = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(C.RES, "blend", "*.npz")))
PAIRS = {"stretch": ["mouthStretchLeft", "mouthStretchRight"], "dimple": ["mouthDimpleLeft", "mouthDimpleRight"],
         "press": ["mouthPressLeft", "mouthPressRight"], "cheeksquint": ["cheekSquintLeft", "cheekSquintRight"],
         "rolllower": ["mouthRollLower"], "shruglower": ["mouthShrugLower"], "mouthclose": ["mouthClose"]}
COMBOS = [[k] for k in PAIRS] + [["stretch", "dimple"], ["stretch", "press", "shruglower"]]
W = [0.25, 0.5, 1.0]


def chans(sid):
    d = np.load(os.path.join(C.RES, "blend", f"{sid}.npz"))
    names = list(d["names"]); bs = d["bs"]
    n = len(np.load(os.path.join(C.OUT, sid, "landmarks.npz"))["t"])
    assert len(bs) == n, (sid, len(bs), n)
    return {k: np.nanmean(bs[:, [names.index(c) for c in v]], axis=1) for k, v in PAIRS.items()}


def run(a):
    sid, combo, w = a
    f, _ = C.detect_ext(os.path.join(C.OUT, sid, "landmarks.npz"), dict(extra_channels=[(c, w) for c in combo]), extra=chans(sid))
    r = C.score(f.t.values, C.session_ref(sid)); r.update(sid=sid, pid=C.pid(sid), combo="+".join(combo), w=w)
    return r


if __name__ == "__main__":
    print(len(SIDS), "sessions:", SIDS)
    # AUC
    rows = []
    for s in SIDS:
        f = pd.read_csv(os.path.join(C.RES, "feats", f"{s}.csv")); R = C.session_ref(s)
        ch = chans(s); fps = float(np.load(os.path.join(C.OUT, s, "landmarks.npz"))["fps"]); b, a = C._bp(fps)
        t = np.load(os.path.join(C.OUT, s, "frame_times.npy"))
        pk, tr = np.searchsorted(t, f.open_t.values), np.searchsorted(t, f.trough_t.values)
        for k, v in ch.items():
            bp = signal.filtfilt(b, a, C.D._fill(v)[0]); sd = np.std(bp) + 1e-12
            f[f"bs_{k}"] = [np.ptp(bp[p:q + 1]) / sd for p, q in zip(pk, tr)]
        f = f[(f.t >= R["lo"]) & (f.t <= R["hi"])].copy()
        f["lab"] = C.matched_mask(f.t.values, R["lab"], .25); f["aud"] = C.matched_mask(f.t.values, R["aud"], .25)
        rows.append(f)
    A = pd.concat(rows); pos, neg = A[A.lab & A.aud], A[~A.lab & ~A.aud]
    cols = [c for c in A.columns if c.startswith("bs_") or c.startswith("lat_")] + ["rel_amp", "amp_jo"]
    au = pd.DataFrame([dict(feature=c, auc=auc(pos[c], neg[c])) for c in cols])
    print(f"true {len(pos)} false {len(neg)}"); print(au.round(3).to_string(index=False))
    au.to_csv(os.path.join(C.RES, "h3_blend_auc.csv"), index=False, float_format="%.4f")

    jobs = [(s, c, w) for c in COMBOS for w in W for s in SIDS]
    with Pool(3) as p:
        res = pd.DataFrame(p.map(run, jobs, chunksize=2))
    base = pd.DataFrame([dict(C.score(pd.read_csv(os.path.join(C.RES, "feats", f"{s}.csv")).t.values, C.session_ref(s)), sid=s, pid=C.pid(s)) for s in SIDS])
    bp = C.pooled(base); pids = sorted(base.pid.unique())
    out = []
    for combo, g in res.groupby("combo"):
        cache = {0.0: base, **{w: gg for w, gg in g.groupby("w")}}
        held = pd.concat([cache[max(cache, key=lambda w: C.pooled(cache[w][cache[w].pid != p])["f1_15"])].query("pid == @p") for p in pids])
        vp = C.pooled(held)
        d = [C.pooled(held[held.pid == p])["f1_15"] - C.pooled(base[base.pid == p])["f1_15"] for p in pids]
        out.append(dict(combo=combo, **{f"d_{k}": vp[k] - bp[k] for k in ("f1_15", "f1_25", "f1_aud", "cnt_err")},
                        pids_up=int(sum(x > 1e-4 for x in d)), pids_down=int(sum(x < -1e-4 for x in d)),
                        **{f"fixed_w{w:g}_dF1": C.pooled(gg)["f1_15"] - bp["f1_15"] for w, gg in g.groupby("w")}))
    out = pd.DataFrame(out); print(f"baseline on sample: F1 {bp['f1_15']:.4f} aud {bp['f1_aud']:.4f}")
    print(out.round(4).to_string(index=False))
    out.to_csv(os.path.join(C.RES, "h3_blend.csv"), index=False, float_format="%.4f")

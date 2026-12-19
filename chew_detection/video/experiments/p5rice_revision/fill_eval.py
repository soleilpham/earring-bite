"""Face-loss fill evaluation on top of H1.
base  = detector chews after H1 (bout median rel_rms >= 0.3, gap 2 s)
lost  = face-lost stretches: frames NOT 'tracked' (1 s mean of face_found <= 0.8, as in detect_chews), runs >= MIN_LOST_S
fill  = candidate chews from a source, kept only inside lost stretches and > 0.25 s from any base chew
Sources: 'audio' (ensemble chews, wav->video via offset), 'crop' / 'pad' (detector re-run on merged landmarks,
see fill_sources.py), 'flow' (mouth-ROI optical flow, mouth_motion.py). Thresholds chosen LOPO on label F1@0.15.
Per variant: held-out dF1 (+-0.15/0.25), audio F1 (circular for 'audio'), count error, per participant,
#chews added in lost time and how many match labels / audio; P5_rice 0-36 s vs the user's chews."""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

import common as C

MIN_LOST_S = 1.0
SIDS = C.sessions()
PIDS = sorted({C.pid(s) for s in SIDS}, key=lambda p: int(p[1:]))
REF = {s: C.session_ref(s) for s in SIDS}


def keep_h1(f):
    if not len(f):
        return np.zeros(0, bool)
    b = np.r_[0, np.cumsum(np.diff(f.t.values) > 2.0)]
    return pd.Series(f.rel_rms.values).groupby(b).transform("median").values >= 0.3


def base_chews(sid):
    f = pd.read_csv(os.path.join(C.RES, "feats", f"{sid}.csv"))
    return f.t.values[keep_h1(f)]


def lost_intervals(sid, min_s=MIN_LOST_S):
    d = np.load(os.path.join(C.OUT, sid, "landmarks.npz"))
    t = np.load(os.path.join(C.OUT, sid, "frame_times.npy"))
    fps = float(d["fps"])
    tracked = uniform_filter1d(d["found"].astype(float), int(fps)) > 0.8
    out, i, n = [], 0, len(t)
    while i < n:
        if not tracked[i]:
            j = i
            while j < n and not tracked[j]:
                j += 1
            if t[j - 1] - t[i] >= min_s:
                out.append((t[i], t[j - 1]))
            i = j
        else:
            i += 1
    return out


LOST = {s: lost_intervals(s) for s in SIDS}
BASE = {s: base_chews(s) for s in SIDS}


def inside(x, ivs):
    x = np.asarray(x, float)
    m = np.zeros(len(x), bool)
    for a, b in ivs:
        m |= (x >= a) & (x <= b)
    return m


def fill(sid, cand, score=None, th=None):
    cand = np.asarray(cand, float)
    if score is not None and th is not None:
        cand = cand[np.asarray(score) >= th]
    cand = cand[inside(cand, LOST[sid])]
    base = BASE[sid]
    if len(base) and len(cand):
        d = np.min(np.abs(cand[:, None] - base[None, :]), axis=1)
        cand = cand[d > 0.25]
    return np.sort(cand)


def score_variant(get_fill, th):
    rows = []
    for s in SIDS:
        add = get_fill(s, th)
        det = np.sort(np.r_[BASE[s], add])
        r = C.score(det, REF[s]); r.update(sid=s, pid=C.pid(s))
        R = REF[s]
        a = add[(add >= R["lo"]) & (add <= R["hi"])]
        r.update(n_add=len(a), add_lab=int(C.matched_mask(a, R["lab"], .25).sum()) if len(a) else 0,
                 add_aud=int(C.matched_mask(a, R["aud"], .25).sum()) if len(a) else 0)
        lab_l = R["lab"][inside(R["lab"], LOST[s])]
        r["lab_in_lost"] = len(lab_l)
        rows.append(r)
    return pd.DataFrame(rows)


def lopo(get_fill, grid):
    cache = {th: score_variant(get_fill, th) for th in grid}
    held, ch = [], {}
    for p in PIDS:
        best = max(grid, key=lambda th: C.pooled(cache[th][cache[th].pid != p])["f1_15"])
        ch[p] = best; held.append(cache[best][cache[best].pid == p])
    return pd.concat(held), ch, cache


def report(name, get_fill, grid, base_df, rows_out, perp_out):
    held, ch, cache = lopo(get_fill, grid)
    bp, vp = C.pooled(base_df), C.pooled(held)
    bpp = {p: C.pooled(g) for p, g in base_df.groupby("pid")}
    pp = {p: C.pooled(g) for p, g in held.groupby("pid")}
    d = np.array([pp[p]["f1_15"] - bpp[p]["f1_15"] for p in PIDS])
    row = dict(variant=name, chosen=",".join(f"{v:g}" for v in sorted(set(ch.values()))),
               **{f"d_{k}": vp[k] - bp[k] for k in ("f1_15", "f1_25", "f1_aud", "cnt_err", "cnt_err_pooled")},
               pids_up=int((d > 1e-4).sum()), pids_down=int((d < -1e-4).sum()),
               n_add=int(held.n_add.sum()), add_lab=int(held.add_lab.sum()), add_aud=int(held.add_aud.sum()),
               lab_in_lost=int(held.lab_in_lost.sum()))
    rows_out.append(row)
    for p in PIDS:
        perp_out.append(dict(variant=name, pid=p, th=ch[p], base_f1=bpp[p]["f1_15"], f1=pp[p]["f1_15"], d_f1=pp[p]["f1_15"] - bpp[p]["f1_15"],
                             base_aud=bpp[p]["f1_aud"], aud=pp[p]["f1_aud"], base_cnt=bpp[p]["cnt_err"], cnt=pp[p]["cnt_err"],
                             n_add=int(held[held.pid == p].n_add.sum()), add_lab=int(held[held.pid == p].add_lab.sum())))
    print(f"{name:34s} th {row['chosen']:12s} dF1.15 {row['d_f1_15']:+.4f} dF1.25 {row['d_f1_25']:+.4f} dAud {row['d_f1_aud']:+.4f} "
          f"dCnt {row['d_cnt_err']:+.4f}/{row['d_cnt_err_pooled']:+.4f} up/down {row['pids_up']}/{row['pids_down']} "
          f"added {row['n_add']} (lab {row['add_lab']}, aud {row['add_aud']}; labels in lost time {row['lab_in_lost']})", flush=True)
    return cache


def p5_check(get_fill, th, tag):
    sp = json.load(open(os.path.join(C.ROOT, "annotation_app", "v2", "annotations", "P5_rice", "SP.json")))
    user = np.array(sorted(c["t"] for c in sp["chews"] if c["t"] < 36.2))
    det = np.sort(np.r_[BASE["P5_rice"], get_fill("P5_rice", th)])
    det = det[det < 36.2]
    m = C.match(det, user, 0.25)
    print(f"  P5_rice 0-36 s [{tag}]: det {np.round(det, 2).tolist()}  user n={len(user)} matched(+-0.25) {m}")


if __name__ == "__main__":
    import fill_sources as FS
    base_df = score_variant(lambda s, th: np.array([]), 0)
    print("H1 base:", {k: round(v, 4) for k, v in C.pooled(base_df).items() if isinstance(v, float)})
    print("lost stretches >= 1 s:", sum(len(v) for v in LOST.values()), "total s",
          round(sum(b - a for v in LOST.values() for a, b in v), 1))
    rows, perp = [], []
    for name, (gf, grid) in FS.variants().items():
        report(name, gf, grid, base_df, rows, perp)
        p5_check(gf, grid[len(grid) // 2] if len(grid) > 1 else grid[0], name)
    pd.DataFrame(rows).to_csv(os.path.join(C.RES, "fill_eval.csv"), index=False, float_format="%.4f")
    pd.DataFrame(perp).to_csv(os.path.join(C.RES, "fill_eval_perpid.csv"), index=False, float_format="%.4f")

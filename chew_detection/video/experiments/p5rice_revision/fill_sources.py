"""Candidate chew sources for fill_eval.py. Each variant: name -> (get_fill(sid, th) -> times, threshold grid)."""
import os

import numpy as np
import pandas as pd

import common as C
import fill_eval as FE


def _aud(sid):
    return C.session_ref(sid)["aud"]


def _csv_times(folder, sid, col="t", score="score"):
    p = os.path.join(C.RES, folder, f"{sid}.csv")
    if not os.path.exists(p):
        return np.array([]), np.array([])
    d = pd.read_csv(p)
    return d[col].values, (d[score].values if score in d else np.ones(len(d)))


_CACHE = {}


def flow_cands(sid):
    """mouth-flow fallback chews (all rhythm levels; filtered by th later)."""
    if ("flow", sid) not in _CACHE:
        p = os.path.join(C.RES, "flow_sig", f"{sid}.npz")
        if not os.path.exists(p):
            _CACHE[("flow", sid)] = (np.array([]), np.array([]))
        else:
            import fallback as FB
            d = np.load(p)
            fps = float(np.load(os.path.join(C.OUT, sid, "landmarks.npz"))["fps"])
            _CACHE[("flow", sid)] = FB.fallback_chews(d["t"], d["sig"], d["valid"], fps, rhythm_th=-1.0)
    return _CACHE[("flow", sid)]


def merged_npz(sid):
    """landmarks.npz with crop-recovered lost frames filled in -> results/merged_crop/<sid>/"""
    out = os.path.join(C.RES, "merged_crop", sid, "landmarks.npz")
    cp = os.path.join(C.RES, "crop", f"{sid}.npz")
    if not os.path.exists(cp):
        return None
    if not os.path.exists(out):
        import shutil
        d = dict(np.load(os.path.join(C.OUT, sid, "landmarks.npz"), allow_pickle=False))
        c = np.load(cp); ok = c["found"].astype(bool); ix = c["idx"][ok]
        d["pts"] = d["pts"].copy(); d["pts"][ix] = c["pts"][ok]
        for k in ("jaw_open", "mouth_close"):
            d[k] = d[k].copy(); d[k][ix] = c[k][ok]
        d["found"] = d["found"].copy(); d["found"][ix] = 1
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, **d)
        shutil.copy(os.path.join(C.OUT, sid, "frame_times.npy"), os.path.join(os.path.dirname(out), "frame_times.npy"))
    return out


def crop_cands(sid):
    if ("crop", sid) not in _CACHE:
        p = merged_npz(sid)
        if p is None:
            _CACHE[("crop", sid)] = (np.array([]), np.array([]))
        else:
            f, _ = C.detect_ext(p)
            k = FE.keep_h1(f)
            _CACHE[("crop", sid)] = (f.t.values[k], f.rel_rms.values[k])
    return _CACHE[("crop", sid)]


def variants():
    V = {}
    V["c audio fill"] = (lambda s, th: FE.fill(s, _aud(s)), [0])
    V["a crop-MediaPipe fill"] = (lambda s, th: FE.fill(s, *crop_cands(s), th), [np.inf, 0.0, 0.3, 0.5])
    V["b mouth-flow fill"] = (lambda s, th: FE.fill(s, *flow_cands(s), th), [np.inf, 0.3, 0.375, 0.45, 0.5, 0.6, 0.7])
    if True:
        def gfa(s, th):   # flow where the audio ensemble agrees (+-0.25), else nothing
            t, sc = flow_cands(s)
            t = t[sc >= th] if len(t) else t
            a = _aud(s)
            if len(t) and len(a):
                t = t[np.min(np.abs(t[:, None] - a[None, :]), axis=1) <= 0.25]
            return FE.fill(s, t)
        V["d flow AND audio"] = (gfa, [np.inf, 0.0, 0.375, 0.5])
        def gfo(s, th):   # flow OR audio
            t, sc = flow_cands(s)
            t = t[sc >= th] if len(t) else t
            a = FE.fill(s, _aud(s)); f = FE.fill(s, t)
            if len(f) and len(a):
                f = f[np.min(np.abs(f[:, None] - a[None, :]), axis=1) > 0.25]
            return np.sort(np.r_[a, f])
        V["d audio + flow (union)"] = (gfo, [np.inf, 0.375, 0.5, 0.6, 0.7])
        def gco(s, th):   # crop OR audio
            a = FE.fill(s, _aud(s)); f = FE.fill(s, *crop_cands(s), th)
            if len(f) and len(a):
                f = f[np.min(np.abs(f[:, None] - a[None, :]), axis=1) > 0.25]
            return np.sort(np.r_[a, f])
        V["d audio + crop (union)"] = (gco, [np.inf, 0.0, 0.3])
    return V

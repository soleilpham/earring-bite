"""Video chew detector variants for the review app (read-only on the face pipeline).

Every variant runs the CURRENT detect_chews.detect() chain (rhythm gate, bout extension, prominence peaks,
mouth-open drop, jaw-closing trough - CHEW_SHIFT_S) on a different jaw signal:
  current   (ln z chin + ln z jawOpen) / 2                   = detect(); asserted equal to outputs/<sid>/chews.csv
  chin      ln z(chin-to-nasion distance) only
  jawopen   ln z(MediaPipe jawOpen blendshape) only
  lli_fill  closed-mouth variant FILL_lli_nt (re-implemented from the audit's cycle2/closed_mouth/step3_fusion19.py): the lower
            inner lip's height below the nose tip (lli_nt, eye-line face frame / 30 s median IOD) is mixed in with
            weight 0.5 only where the chin channel is weak (local +-1 s RMS < 0.5 x its median in the chewing bouts)
The helper functions and constants are imported from chew_detection/video/detect_chews.py (not modified)."""
import os, sys

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, os.path.join(ROOT, "chew_detection", "video"))
import detect_chews as D  # noqa: E402

METHODS = [
    ("current", "current detector", "chin-to-nose distance + jawOpen blendshape, fused (the pipeline's chews.csv)"),
    ("chin", "chin-to-nose only", "only the chin-to-nasion distance channel"),
    ("jawopen", "jawOpen only", "only MediaPipe's jawOpen blendshape channel"),
    ("lli_fill", "closed-mouth lip fill", "adds the lower inner lip vs nose tip where the chin channel is weak (closed-mouth chewing)"),
]


def _ln(z, fps):
    return z / (np.sqrt(np.maximum(uniform_filter1d(z ** 2, max(3, int(D.LN_WIN_S * fps))), 0)) + 1e-3)


def _bpz(x, miss, fps):
    b, a = signal.butter(D.BAND_ORDER, [D.BAND[0] / (fps / 2), D.BAND[1] / (fps / 2)], "band")
    xf, _ = D._fill(x)
    if len(xf) <= 30:
        return xf * 0
    return D._z(signal.filtfilt(b, a, xf), ~miss)


def _lli_nt(npz):
    """Lower inner lip below the nose tip, in the eye-line face frame / 30 s median IOD (cm_common.cand_signals)."""
    d = np.load(npz)
    names = list(d["key_names"]); fps = float(d["fps"])
    P = d["pts"][:, :, :2].astype(float) * np.array([float(d["width"]), float(d["height"])])
    g = lambda n: P[:, names.index(n)]
    iod = np.linalg.norm(g("eye_l_out") - g("eye_r_out"), axis=1)
    iod_ref = median_filter(D._fill(iod)[0], int(D.IOD_REF_S * fps) | 1, mode="nearest"); iod_ref[~np.isfinite(iod)] = np.nan
    ex = g("eye_r_out") - g("eye_l_out"); ex = ex / np.linalg.norm(ex, axis=1, keepdims=True)
    ey = np.stack([-ex[:, 1], ex[:, 0]], 1)
    sgn = np.sign(np.nanmedian(np.sum((g("chin") - g("nasion")) * ey, 1))); ey = ey * sgn
    return np.sum((g("lip_lo_in") - g("nose_tip")) * ey, 1) / iod_ref


def _chain(jaw, t, fps, tracked, lipr):
    """detect()'s chain after the fusion; returns (trough frames, opening-peak frames)."""
    rms = np.sqrt(np.maximum(uniform_filter1d(jaw ** 2, max(3, int(D.RMS_WIN_S * fps))), 0))
    active = (D.rhythmicity(jaw, fps, D.RHYTHM_WIN_S) > D.RHYTHM_TH) & tracked
    segs = D._segments(active, t, D.MIN_SEG_S)
    in_seg = np.zeros(len(t), bool)
    for i, j in segs:
        in_seg[i:j] = True
    pk, props = signal.find_peaks(jaw, distance=max(1, int(D.MIN_GAP_S * fps)), prominence=0)
    cand = props["prominences"] >= D.PROM_K * rms[pk]
    ext = in_seg.copy()
    for i, j in segs:
        m = pk[cand & (pk >= i) & (pk < j)]
        if len(m) < 3:
            continue
        p = int(round(D.BOUT_EXT_K * np.median(np.diff(m))))
        ext[max(0, i - p):i] = True; ext[j:min(len(t), j + p)] = True
    ext &= tracked | in_seg
    pk = pk[cand & ext[pk]]
    tr0, w = D.trough_frame(jaw, pk, fps), int(0.1 * fps)
    lp = np.array([np.nanmedian(lipr[max(0, a - w):b + w + 1]) if np.isfinite(lipr[max(0, a - w):b + w + 1]).any() else 0.0
                   for a, b in zip(pk, tr0)])
    pk = pk[lp <= D.MOUTH_OPEN_MAX]
    return D.trough_frame(jaw, pk, fps), pk


def compute(fdir):
    """{key: dict(chews, open, jaw)} in video time; jaw = the method's fused signal per frame (frame times t)."""
    npz = os.path.join(fdir, "landmarks.npz")
    s = D.raw_signals(npz); t, fps = s["t"], s["fps"]
    chin, miss = D._fill(s["chin_nasion"])
    tracked = uniform_filter1d((~miss).astype(float), int(fps)) > 0.8
    lipr = s["lip_gap_ref"]
    zc, zj = _bpz(s["chin_nasion"], miss, fps), _bpz(s["jaw_open"], miss, fps)
    jaws = {"current": (_ln(zc, fps) + _ln(zj, fps)) / 2.0, "chin": _ln(zc, fps), "jawopen": _ln(zj, fps)}
    # FILL_lli_nt (step3_fusion19.py)
    sig = os.path.join(fdir, "signals.csv")
    chewing = pd.read_csv(sig, usecols=["chewing"]).chewing.values.astype(bool) if os.path.exists(sig) else np.zeros(len(t), bool)
    if len(chewing) != len(t):
        chewing = np.zeros(len(t), bool)
    ac = np.sqrt(uniform_filter1d(zc ** 2, int(2 * fps)))
    acm = np.median(ac[chewing & ~miss]) if (chewing & ~miss).sum() > 30 else np.median(ac[~miss]) if (~miss).any() else 1.0
    wx = 0.5 * uniform_filter1d((ac < 0.5 * acm).astype(float), int(fps))
    zl = _bpz(_lli_nt(npz), miss, fps)
    jaws["lli_fill"] = (1 - wx) / 2 * _ln(zc, fps) + (1 - wx) / 2 * _ln(zj, fps) + wx * _ln(zl, fps)
    out = {}
    for k, _, _ in METHODS:
        tr, op = _chain(jaws[k], t, fps, tracked, lipr)
        out[k] = dict(chews=(t[tr] - D.CHEW_SHIFT_S).astype(float), open=t[op].astype(float), jaw=jaws[k].astype(np.float32), t=t)
    base = os.path.join(fdir, "chews.csv")
    if os.path.exists(base):
        ref = pd.read_csv(base).trough_t.values
        got = out["current"]["chews"] + D.CHEW_SHIFT_S
        assert len(ref) == len(got) and np.allclose(ref, got, atol=1e-3), f"{fdir}: current video method != chews.csv ({len(got)} vs {len(ref)})"
    return out


def _main():
    # run with the face pipeline's python (it has pandas / mediapipe deps):  <fdir> <out.npz>
    fdir, outp = sys.argv[1], sys.argv[2]
    o = compute(fdir)
    arrs = {"t": o["current"]["t"]}
    for k, v in o.items():
        arrs[k + "_chews"] = v["chews"]; arrs[k + "_open"] = v["open"]; arrs[k + "_jaw"] = v["jaw"]
    np.savez(outp + ".tmp.npz", **arrs); os.replace(outp + ".tmp.npz", outp)


# ----------------------------------------------------------------------------- step-by-step pipeline (adjustable)
PIPE_DEFAULTS = dict(rhythm_on=True, rhythm_th=D.RHYTHM_TH, minseg_on=True, minseg=D.MIN_SEG_S, ext_on=True, ext_k=D.BOUT_EXT_K,
                     prom_on=True, prom_k=D.PROM_K, gap_on=True, min_gap=D.MIN_GAP_S, mouth_on=True, mouth_max=D.MOUTH_OPEN_MAX)
_BASE = {}


def _base(fdir, method):
    key = (fdir, method)
    if key in _BASE:
        return _BASE[key]
    npz = os.path.join(fdir, "landmarks.npz")
    s = D.raw_signals(npz); t, fps = s["t"], s["fps"]
    chin, miss = D._fill(s["chin_nasion"])
    tracked = uniform_filter1d((~miss).astype(float), int(fps)) > 0.8
    zc, zj = _bpz(s["chin_nasion"], miss, fps), _bpz(s["jaw_open"], miss, fps)
    if method == "lli_fill":
        jaw = compute_jaws(fdir, s, miss, zc, zj, fps)["lli_fill"]
    else:
        jaw = {"current": (_ln(zc, fps) + _ln(zj, fps)) / 2.0, "chin": _ln(zc, fps), "jawopen": _ln(zj, fps)}[method]
    rh = D.rhythmicity(jaw, fps, D.RHYTHM_WIN_S)
    if len(_BASE) > 6:
        _BASE.clear()
    _BASE[key] = b = dict(t=t, fps=fps, s=s, miss=miss, tracked=tracked, zc=zc, zj=zj, jaw=jaw, rh=rh)
    return b


def compute_jaws(fdir, s, miss, zc, zj, fps):
    t = s["t"]
    sig = os.path.join(fdir, "signals.csv")
    chewing = pd.read_csv(sig, usecols=["chewing"]).chewing.values.astype(bool) if os.path.exists(sig) else np.zeros(len(t), bool)
    if len(chewing) != len(t):
        chewing = np.zeros(len(t), bool)
    ac = np.sqrt(uniform_filter1d(zc ** 2, int(2 * fps)))
    acm = np.median(ac[chewing & ~miss]) if (chewing & ~miss).sum() > 30 else np.median(ac[~miss]) if (~miss).any() else 1.0
    wx = 0.5 * uniform_filter1d((ac < 0.5 * acm).astype(float), int(fps))
    zl = _bpz(_lli_nt(os.path.join(fdir, "landmarks.npz")), miss, fps)
    return {"lli_fill": (1 - wx) / 2 * _ln(zc, fps) + (1 - wx) / 2 * _ln(zj, fps) + wx * _ln(zl, fps)}


def pipeline(fdir, method="current", params=None):
    p = dict(PIPE_DEFAULTS); p.update({k: v for k, v in (params or {}).items() if k in PIPE_DEFAULTS})
    b = _base(fdir, method); t, fps, jaw, tracked, s = b["t"], b["fps"], b["jaw"], b["tracked"], b["s"]
    rms = np.sqrt(np.maximum(uniform_filter1d(jaw ** 2, max(3, int(D.RMS_WIN_S * fps))), 0))
    active = ((b["rh"] > p["rhythm_th"]) if p["rhythm_on"] else np.ones(len(t), bool)) & tracked
    segs = D._segments(active, t, p["minseg"] if p["minseg_on"] else 0.0)
    in_seg = np.zeros(len(t), bool)
    for i, j in segs:
        in_seg[i:j] = True
    pk, props = signal.find_peaks(jaw, distance=max(1, int((p["min_gap"] if p["gap_on"] else 0) * fps)), prominence=0)
    prom = props["prominences"]
    cand = prom >= p["prom_k"] * rms[pk] if p["prom_on"] else np.ones(len(pk), bool)
    ext = in_seg.copy()
    if p["ext_on"]:
        for i, j in segs:
            m = pk[cand & (pk >= i) & (pk < j)]
            if len(m) < 3:
                continue
            q = int(round(p["ext_k"] * np.median(np.diff(m))))
            ext[max(0, i - q):i] = True; ext[j:min(len(t), j + q)] = True
    ext &= tracked | in_seg
    k1 = pk[cand]; k2 = k1[ext[k1]]
    tr0, w, lipr = D.trough_frame(jaw, k2, fps), int(0.1 * fps), s["lip_gap_ref"]
    lp = np.array([np.nanmedian(lipr[max(0, a - w):bb + w + 1]) if np.isfinite(lipr[max(0, a - w):bb + w + 1]).any() else 0.0
                   for a, bb in zip(k2, tr0)])
    okm = lp <= p["mouth_max"] if p["mouth_on"] else np.ones(len(k2), bool)
    k3 = k2[okm]
    tr = D.trough_frame(jaw, k3, fps)
    chews = t[tr] - D.CHEW_SHIFT_S
    is_def = all(p[k] == PIPE_DEFAULTS[k] for k in p)
    eq = None
    base = os.path.join(fdir, "chews.csv")
    if is_def and method == "current" and os.path.exists(base):
        ref = pd.read_csv(base).trough_t.values
        eq = bool(len(ref) == len(tr) and np.allclose(ref, t[tr], atol=1e-3))
        assert eq, f"{fdir}: pipeline defaults != chews.csv"
    dt = float((t[-1] - t[0]) / (len(t) - 1)) if len(t) > 1 else 1 / 30
    tu = t[0] + np.arange(len(t)) * dt
    U = lambda v: np.interp(tu, t, np.nan_to_num(np.asarray(v, float)))
    lanes = dict(raw_chin=U(s["chin_nasion"]), raw_jo=U(s["jaw_open"]), z_chin=U(_ln(b["zc"], fps)), z_jo=U(_ln(b["zj"], fps)),
                 jaw=U(jaw), rhythm=U(b["rh"]), tracked=U(tracked.astype(float)), bout=U(in_seg.astype(float)), ext=U(ext.astype(float)),
                 lip=U(np.nan_to_num(lipr)), thr=U(p["prom_k"] * rms))
    marks = dict(cand_pass=t[k1].tolist(), cand_fail=t[pk[~cand]].tolist(), out_of_bout=t[k1[~ext[k1]]].tolist(),
                 mouth_rej=t[k2[~okm]].tolist(), final=chews.tolist())
    counts = [["peaks", int(len(pk))], ["prominence", int(len(k1))], ["bouts", int(len(k2))], ["mouth", int(len(k3))]]
    return dict(params=p, defaults=PIPE_DEFAULTS, t0=float(t[0]), dt=dt, lanes=lanes, marks=marks, counts=counts,
                chews=chews.tolist(), is_default=is_def, equals_chews_csv=eq)


def _worker():
    """JSON-lines worker: {"fdir", "method", "params"} -> pipeline result (lanes as float16 base64)."""
    import base64, json
    for line in sys.stdin:
        try:
            q = json.loads(line)
            r = pipeline(q["fdir"], q.get("method", "current"), q.get("params"))
            r["lanes"] = {k: base64.b64encode(np.asarray(v, np.float16).tobytes()).decode() for k, v in r["lanes"].items()} if q.get("lanes", True) else {}
            out = dict(ok=True, result=r)
        except Exception as e:  # noqa: BLE001
            out = dict(ok=False, error=f"{type(e).__name__}: {e}")
        sys.stdout.write(json.dumps(out, default=float) + "\n"); sys.stdout.flush()


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker()
    else:
        _main()

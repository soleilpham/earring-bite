"""Per-frame features, weak labels and gold annotations for the learned video chew detector.

Read-only on every input. Everything is in VIDEO time (s).

Features (per video frame, at the real frame times frame_times.npy, ~30 fps):
  * scale-invariant landmark distances (divided by a 30 s rolling median of the mouth width, which
    survives eyes out of frame), each as a high-passed "motion" channel (x - 1.5 s running median,
    / session MAD) and a slow "level" channel ((x - session median) / MAD), plus the motion velocity,
  * chin position in a face-aligned frame (along / across the nasion->nose axis),
  * jawOpen / mouthClose blendshapes, head pitch / yaw / roll,
  * face_found mask (features are 0 where the face is lost),
  * optional rule-detector channels (signals.csv `jaw`, `chewing`) with --rule,
  * optional extra channels: extra/<name>/<sid>.npz with t (M,), x (M,k), valid (M,)
    -> interpolated onto the frame times, appended as x*valid plus the valid mask.
    (Hook for the mouth-motion signal for face-lost frames.)
"""
import glob, json, os, sys, wave

import numpy as np
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.dirname(os.path.dirname(HERE))              # chew_detection/video
ROOT = os.path.dirname(os.path.dirname(VID))              # repo root
OUT = os.path.join(VID, "outputs")
DATA = os.path.join(ROOT, "data", "raw_data")
ANN = os.path.join(ROOT, "annotation_app", "v2", "annotations")
AUDIO_PREDS = os.path.join(ROOT, "chew_detection", "audio", "outputs", "ensemble_best_preds.npz")
BASE = os.path.join(HERE, "baseline_snapshot")            # rule-detector chews.csv snapshot (frozen)
CACHE = os.path.join(HERE, "cache")
REVIEWED = os.path.join(HERE, "reviewed_windows.json")

BAD_SYNC = ("ambiguous", "auto_unreliable")
NAMES = ['nose_tip', 'nasion', 'chin', 'chin_up', 'lip_up_in', 'lip_lo_in', 'lip_up_out', 'lip_lo_out',
         'mouth_l', 'mouth_r', 'eye_l_out', 'eye_r_out', 'eye_l_in', 'eye_r_in', 'forehead', 'jaw_l',
         'jaw_r', 'cheek_l', 'cheek_r']
I = {n: i for i, n in enumerate(NAMES)}
DISTS = [("chin", "nasion"), ("chin", "nose_tip"), ("chin_up", "nose_tip"), ("lip_up_in", "lip_lo_in"),
         ("lip_up_out", "lip_lo_out"), ("mouth_l", "mouth_r"), ("jaw_l", "jaw_r"), ("cheek_l", "cheek_r"),
         ("chin", "jaw_l"), ("chin", "jaw_r"), ("lip_lo_out", "nose_tip"), ("mouth_l", "nose_tip"),
         ("mouth_r", "nose_tip"), ("chin", "mouth_l"), ("chin", "mouth_r"), ("cheek_l", "jaw_l"),
         ("cheek_r", "jaw_r")]


def sids():
    return sorted([os.path.basename(d) for d in glob.glob(os.path.join(OUT, "P*_*"))
                   if os.path.exists(os.path.join(d, "landmarks.npz"))],
                  key=lambda s: (int(s.split("_")[0][1:]), s))


def pid(sid):
    return sid.split("_")[0]


def sync_info(sid):
    d = json.load(open(os.path.join(OUT, sid, "audio_offset.json")))
    return d.get("offset_s"), d.get("sync", "")


def load_keys(txt):
    """Key presses (wav s), key-repeat bursts (< 0.2 s after the previous one) dropped, exactly like
    align_audio.load_labels / run_detect_all (the baseline's scoring)."""
    t = []
    with open(txt) as f:
        for line in f:
            p = line.split()
            if p:
                try:
                    t.append(float(p[0]))
                except ValueError:
                    pass
    t = np.asarray(sorted(t))
    if len(t) > 1:
        t = t[np.r_[True, np.diff(t) >= 0.2]]
    return t


def _robust(x, m):
    v = x[m]
    if len(v) < 10:
        return 0.0, 1.0
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) + 1e-6
    return med, mad


def _fill(x, m):
    """Linear-interpolate over not-found frames (for filtering only; masked again afterwards)."""
    if m.all() or not m.any():
        return x.copy()
    idx = np.arange(len(x))
    return np.interp(idx, idx[m], x[m])


def _rolling_median(x, m, win):
    xf = _fill(x, m)
    return median_filter(xf, size=win, mode="nearest")


def build(sid, rule=False, extra=None):
    d = np.load(os.path.join(OUT, sid, "landmarks.npz"))
    ft = np.load(os.path.join(OUT, sid, "frame_times.npy"))
    n = min(len(ft), len(d["found"]))
    ft = ft[:n]
    found = d["found"][:n].astype(bool)
    pts = d["pts"][:n, :, :2].astype(np.float64).copy()
    pts[..., 0] *= float(d["width"]) / float(d["height"])        # isotropic units
    fps = 1.0 / np.median(np.diff(ft))
    w15, w30 = int(round(1.5 * fps)) | 1, int(round(30 * fps)) | 1

    def dist(a, b):
        return np.linalg.norm(pts[:, I[a]] - pts[:, I[b]], axis=1)

    mw = dist("mouth_l", "mouth_r")
    scale = _rolling_median(mw, found, w30)
    scale = np.maximum(scale, 1e-3)
    chans, names = [], []
    for a, b in DISTS:
        x = dist(a, b) / scale
        xf = _fill(x, found)
        hp = xf - median_filter(xf, size=w15, mode="nearest")
        _, mad = _robust(hp, found)
        hp = np.clip(hp / mad, -8, 8)
        med, mad2 = _robust(x, found)
        lv = np.clip((xf - med) / mad2, -8, 8)
        vel = np.gradient(hp)
        chans += [hp, lv, vel]; names += [f"{a}-{b}:hp", f"{a}-{b}:lv", f"{a}-{b}:vel"]
    # chin in a face-aligned frame
    ax = pts[:, I["nose_tip"]] - pts[:, I["nasion"]]
    axn = np.linalg.norm(ax, axis=1, keepdims=True) + 1e-6
    u = ax / axn; v = np.stack([-u[:, 1], u[:, 0]], 1)
    for pt in ("chin", "lip_lo_out"):
        r = pts[:, I[pt]] - pts[:, I["nose_tip"]]
        for k, e in (("along", u), ("across", v)):
            x = (r * e).sum(1) / scale
            xf = _fill(x, found)
            hp = xf - median_filter(xf, size=w15, mode="nearest")
            _, mad = _robust(hp, found)
            chans += [np.clip(hp / mad, -8, 8), np.gradient(np.clip(hp / mad, -8, 8))]
            names += [f"{pt}_{k}:hp", f"{pt}_{k}:vel"]
    for k in ("jaw_open", "mouth_close"):
        x = d[k][:n].astype(float)
        xf = _fill(x, found)
        hp = xf - median_filter(xf, size=w15, mode="nearest")
        _, mad = _robust(hp, found)
        med, mad2 = _robust(x, found)
        chans += [np.clip(hp / mad, -8, 8), np.clip((xf - med) / mad2, -8, 8), np.gradient(np.clip(hp / mad, -8, 8))]
        names += [f"{k}:hp", f"{k}:lv", f"{k}:vel"]
    for k in ("pitch", "yaw", "roll"):
        x = d[k][:n].astype(float)
        xf = _fill(x, found)
        med, _ = _robust(x, found)
        chans += [np.clip((xf - med) / 15.0, -4, 4), np.clip(np.gradient(xf), -5, 5)]
        names += [f"{k}:lv", f"{k}:vel"]
    X = np.stack(chans, 1)
    X[~found] = 0.0
    X = np.concatenate([X, found[:, None].astype(float)], 1); names.append("found")
    if rule:
        import pandas as pd
        s = pd.read_csv(os.path.join(OUT, sid, "signals.csv"))
        jaw = np.interp(ft, s.t.values, np.nan_to_num(s.jaw.values))
        _, mad = _robust(jaw, found)
        ch = np.interp(ft, s.t.values, s.chewing.values.astype(float))
        X = np.concatenate([X, np.clip(jaw / mad, -8, 8)[:, None], ch[:, None]], 1)
        names += ["rule_jaw", "rule_chewing"]
    if extra:
        p = os.path.join(HERE, "extra", extra, sid + ".npz")
        if os.path.exists(p):
            e = np.load(p)
            ex = np.atleast_2d(e["x"].T).T
            exi = np.stack([np.interp(ft, e["t"], ex[:, j]) for j in range(ex.shape[1])], 1)
            val = np.interp(ft, e["t"], e["valid"].astype(float)) > 0.5
            k = ex.shape[1]
        else:
            k = 1; exi = np.zeros((n, 1)); val = np.zeros(n, bool)
        X = np.concatenate([X, exi * val[:, None], val[:, None].astype(float)], 1)
        names += [f"extra{j}" for j in range(k)] + ["extra_valid"]
    return dict(t=ft, X=X.astype(np.float32), found=found, names=names, fps=fps)


def session_meta(sid):
    """Key presses in video time inside the video/wav overlap span (like annotation_app core.session_data)."""
    off, sync = sync_info(sid)
    p = pid(sid)
    txt = os.path.join(DATA, f"Study_data_{p}", f"{sid}.txt")
    wav = os.path.join(DATA, f"Study_data_{p}", f"{sid}.wav")
    ft = np.load(os.path.join(OUT, sid, "frame_times.npy"))
    if off is None or not os.path.exists(txt):
        return dict(sid=sid, offset=None, sync=sync, keys=np.array([]), span=(0, 0), audio=np.array([]))
    with wave.open(wav, "rb") as w:
        wav_dur = w.getnframes() / w.getframerate()
    span = (max(0.0, off), min(float(ft[-1]), off + wav_dur))
    k = load_keys(txt) + off
    k = k[(k >= span[0]) & (k <= span[1])]
    au = np.array([])
    if os.path.exists(AUDIO_PREDS):
        a = np.load(AUDIO_PREDS)
        if sid in a.files:
            au = a[sid] + off
            au = au[(au >= span[0]) & (au <= span[1])]
    return dict(sid=sid, offset=off, sync=sync, keys=k, span=span, audio=au)


def rule_chews(sid):
    import pandas as pd
    p = os.path.join(BASE, sid + ".csv")
    return pd.read_csv(p).t.values if os.path.exists(p) else np.array([])


def load_annotations():
    """All gold annotation files -> {sid: [dict(by, chews (video s, user convention), windows)]}.
    Reviewed windows come from reviewed_windows.json ({sid: {INITIALS: [[t0, t1], ...]}}); if a file
    is not listed there, the window is [0, last user-touched chew + 0.7 s] (chews with a `by` field
    were added/moved/kept by the reviewer; untouched detector chews carry no `by`)."""
    cfg = json.load(open(REVIEWED)) if os.path.exists(REVIEWED) else {}
    asg = os.path.join(ANN, "assignments.json")
    reviewers = set(json.load(open(asg)).get("reviewers", {})) if os.path.exists(asg) else set()
    out = {}
    for f in sorted(glob.glob(os.path.join(ANN, "P*_*", "*.json"))):
        sid = os.path.basename(os.path.dirname(f)); who = os.path.basename(f)[:-5]
        if reviewers and who not in reviewers and who not in cfg.get(sid, {}):
            continue          # e.g. test files written by app tests (TA/TB)
        try:
            j = json.load(open(f))
        except Exception:
            continue
        ch = np.sort(np.array([c["t"] for c in j.get("chews", [])], float))
        wins = cfg.get(sid, {}).get(who)
        if wins is None:
            touched = [c["t"] for c in j.get("chews", []) if c.get("by")]
            dec_t = [v.get("to", v.get("from")) for v in (j.get("decisions") or {}).values()
                     if isinstance(v, dict) and (v.get("to", v.get("from")) is not None)]
            allt = touched + dec_t
            wins = [[0.0, max(allt) + 0.7]] if allt else []
        if wins:
            out.setdefault(sid, []).append(dict(by=who, chews=ch, windows=[tuple(w) for w in wins]))
    return out


def in_windows(t, wins):
    t = np.asarray(t, float)
    m = np.zeros(len(t), bool)
    for a, b in wins:
        m |= (t >= a) & (t <= b)
    return m


def estimate_phase(ann, metas):
    """Median (key press - gold chew) over gold chews matched to a key within 0.4 s, inside reviewed
    windows. Positive = the reviewer places chews BEFORE the key presses."""
    d = []
    for sid, lst in ann.items():
        k = metas[sid]["keys"] if sid in metas else np.array([])
        for a in lst:
            g = a["chews"][in_windows(a["chews"], a["windows"])]
            for t in g:
                if len(k):
                    j = np.argmin(np.abs(k - t))
                    if abs(k[j] - t) < 0.4:
                        d.append(k[j] - t)
    return (float(np.median(d)) if d else 0.18), len(d)


def get(sid, rule=False, extra=None):
    os.makedirs(CACHE, exist_ok=True)
    tag = f"{sid}_r{int(rule)}_{extra or ''}.npz"
    p = os.path.join(CACHE, tag)
    if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(os.path.join(OUT, sid, "landmarks.npz")) \
            and os.path.getmtime(p) > os.path.getmtime(__file__):
        z = np.load(p, allow_pickle=True)
        return dict(t=z["t"], X=z["X"], found=z["found"], names=list(z["names"]), fps=float(z["fps"]))
    r = build(sid, rule, extra)
    np.savez(p, t=r["t"], X=r["X"], found=r["found"], names=np.array(r["names"]), fps=r["fps"])
    return r


PEAK_PLUS = 0.05   # reviewer convention (annotation app, from 2026-12-18): jaw-wave opening peak + 50 ms


def jaw_peaks(sid):
    import pandas as pd
    from scipy.signal import find_peaks
    s = pd.read_csv(os.path.join(OUT, sid, "signals.csv"))
    j = np.nan_to_num(s.jaw.values)
    pk, _ = find_peaks(j, distance=6)
    return s.t.values[pk]


def to_reviewer(sid, times, phase, lo=0.45, hi=0.0):
    """Key-press-convention chew times -> reviewer convention: snap to the jaw opening peak in
    [t - lo, t + hi] (latest one) + 50 ms; if there is none (face lost / flat wave) use t - phase.
    Returns (times, snapped_mask)."""
    pk = jaw_peaks(sid)
    out, sn = [], []
    for t in np.asarray(times, float):
        c = pk[(pk >= t - lo) & (pk <= t + hi)]
        if len(c):
            out.append(c[-1] + PEAK_PLUS); sn.append(True)
        else:
            out.append(t - phase); sn.append(False)
    return np.array(out), np.array(sn, bool)

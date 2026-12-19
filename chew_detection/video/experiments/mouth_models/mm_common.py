"""Shared helpers for the mouth-model experiments (read-only on ../../outputs and the raw data)."""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.abspath(os.path.join(VID, "..", ".."))
OUT = os.path.join(VID, "outputs")
DATA = os.path.join(ROOT, "data", "raw_data")
RES = os.environ.get("MM_RES", os.path.join(HERE, "results"))
MODELS = os.path.join(HERE, "models")
AUDIO_NPZ = os.path.join(ROOT, "chew_detection", "audio", "outputs", "ensemble_best_preds.npz")

# MediaPipe face-mesh indices used for the mouth signal (visible when the face is cut at the nose)
LIP_UP_OUT, LIP_UP_IN, LIP_LO_IN, LIP_LO_OUT = 0, 13, 14, 17
MOUTH_L, MOUTH_R, CHIN, CHIN_UP, NOSE_TIP, SUBNASALE = 61, 291, 152, 199, 1, 2
# lower-face landmarks: lips, jaw line below the cheekbones, chin (used for the ROI when the upper face is gone)
LOWER = sorted(set([0, 13, 14, 17, 37, 39, 40, 61, 84, 91, 146, 181, 185, 267, 269, 270, 291, 314, 321, 375, 405, 409,
                    152, 148, 176, 149, 150, 136, 172, 58, 132, 377, 400, 378, 379, 365, 397, 288, 361, 199, 175,
                    2, 98, 327, 164]))


def video_of(sid):
    p = sid.split("_")[0]
    c = [v for v in sorted(glob.glob(os.path.join(DATA, f"Study_data_{p}", sid + "*.mov"))) if "copy" not in v]
    return c[0] if c else None


def frame_times(sid):
    return np.load(os.path.join(OUT, sid, "frame_times.npy"))


def landmarks(sid):
    return np.load(os.path.join(OUT, sid, "landmarks.npz"), allow_pickle=False)


def offset(sid):
    with open(os.path.join(OUT, sid, "audio_offset.json")) as f:
        return float(json.load(f)["offset_s"])


def labels_video(sid):
    """Key presses in video time (key repeats < 0.2 s dropped, as align_audio.load_labels)."""
    p = sid.split("_")[0]
    txt = os.path.join(DATA, f"Study_data_{p}", sid + ".txt")
    t = []
    with open(txt) as f:
        for line in f:
            q = line.split()
            if q:
                try:
                    t.append(float(q[0]))
                except ValueError:
                    pass
    t = np.sort(np.asarray(t))
    if len(t) > 1:
        t = t[np.r_[True, np.diff(t) >= 0.2]]
    return t + offset(sid)


def audio_video(sid):
    d = np.load(AUDIO_NPZ, allow_pickle=True)
    return np.sort(np.asarray(d[sid], float)) + offset(sid) if sid in d.files else None


def lost_runs(found, t, min_s=0.5):
    """(i, j) index runs of face-lost frames lasting >= min_s."""
    out, i, n = [], 0, len(found)
    while i < n:
        if not found[i]:
            j = i
            while j < n and not found[j]:
                j += 1
            if t[j - 1] - t[i] >= min_s:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def match(det, ref, tol):
    """Greedy one-to-one matching (nearest first). Returns tp."""
    det, ref = np.sort(det), np.sort(ref)
    if not len(det) or not len(ref):
        return 0
    pairs = []
    for i, x in enumerate(det):
        j = np.searchsorted(ref, x)
        for k in (j - 1, j, j + 1):
            if 0 <= k < len(ref) and abs(ref[k] - x) <= tol:
                pairs.append((abs(ref[k] - x), i, k))
    pairs.sort()
    ud, ur, tp = set(), set(), 0
    for _, i, k in pairs:
        if i not in ud and k not in ur:
            ud.add(i); ur.add(k); tp += 1
    return tp


def prf(nd, nr, tp):
    p = tp / nd if nd else 0.0
    r = tp / nr if nr else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

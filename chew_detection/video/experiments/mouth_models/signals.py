"""Per-frame mouth signals from results/track/<sid>.npz, on the full session frame grid.

mouth_signals(sid) -> dict of arrays (length = n frames of the session; NaN outside tracked/valid frames):
  chin_ul, chin_corners, chin_roi, chin_y   chin below upper lip / mouth corners / ROI centre / image height,
          projected on the face's down axis, / ROI side ref (up = jaw open)
  geo     chin(152) - upper-lip(0) distance / 30 s running median of the ROI side  (jaw opening, up = open)
  jo      jawOpen blendshape from the ROI-mesh landmarks
  width   mouth-corner distance / ROI side ref ("mouth stretch")
  gap     inner-lip gap / ROI side ref
  flow    cumulative chin-minus-upper-lip vertical optical flow (crop px; drift removed by the band-pass)
  diffe   mouth-box frame-difference energy
  valid   mouth found (mesh presence >= 0.5, lips and chin in frame)
and chewing-band versions via bandpass_valid().
"""
import os

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

from mm_common import RES, frame_times, landmarks

BAND = (0.7, 2.5)
GAP_FILL_S = 0.5     # gaps in `valid` up to this long are interpolated; longer ones split segments
MIN_SEG_S = 1.5


def load_track(sid, sub="track"):
    p = os.path.join(RES, sub, f"{sid}.npz")
    return np.load(p) if os.path.exists(p) else None


PRES_VALID = float(os.environ.get("MM_PRES", 0.5))


def mouth_signals(sid, sub="track", pres=None):
    d = load_track(sid, sub)
    t = frame_times(sid)
    n = len(t)
    lm0 = landmarks(sid)
    fps = float(lm0["fps"])
    out = {k: np.full(n, np.nan) for k in ("geo", "jo", "width", "gap", "flow", "diffe", "presence", "chin_ul",
                                           "chin_corners", "chin_roi", "chin_y")}
    out["valid"] = np.zeros(n, bool)
    out["tracked"] = np.zeros(n, bool)
    out["t"], out["fps"], out["mp_found"] = t, fps, lm0["found"].astype(bool)
    if d is None:
        return out
    idx = d["idx"]
    li = list(d["lower_idx"])
    L = d["lm"]
    g = lambda k: L[:, li.index(k), :2]
    pres = PRES_VALID if pres is None else pres
    H, W = float(d["height"]), float(d["width"])
    inside = (L[:, [li.index(k) for k in (0, 13, 14, 17, 61, 291, 152)], 1] > 0).all(1) \
        & (L[:, li.index(152), 1] < H) & (L[:, [li.index(61), li.index(291)], 0] > 0).all(1) \
        & (L[:, [li.index(61), li.index(291)], 0] < W).all(1)
    v = (d["presence"] >= pres) & inside
    side = d["roi"][:, 2].astype(float)
    sref = side.copy()
    sref[~v] = np.nan
    ok = np.isfinite(sref)
    if ok.sum() > 10:
        sref = np.interp(np.arange(len(sref)), np.flatnonzero(ok), sref[ok])
        sref = median_filter(sref, int(30 * fps) | 1, mode="nearest")
    else:
        sref = side
    bn = list(d["bs_names"])
    G = lambda ks: L[:, [li.index(k) for k in ks], :2].mean(1)
    ax = G([291]) - G([61])
    ax = ax / (np.linalg.norm(ax, axis=1, keepdims=True) + 1e-9)
    perp = np.c_[-ax[:, 1], ax[:, 0]]                       # face "down" direction (perpendicular to the mouth line)
    proj = lambda a, b: ((G(a) - G(b)) * perp).sum(1) / sref
    chin = [152, 148, 176, 377, 400, 175]
    vals = dict(
        chin_ul=proj([152], [0]),                        # chin below the upper lip
        chin_corners=proj(chin, [61, 291]),              # chin below the mouth corners (best under the synthetic cut)
        chin_roi=((G(chin) - d["roi"][:, :2]) * perp).sum(1) / sref,   # chin vs the (smoothed) tracking ROI
        chin_y=G(chin)[:, 1] / sref,                     # chin height in the image (static camera)
        geo=np.linalg.norm(g(152) - g(0), axis=1) / sref,
        jo=d["bs"][:, bn.index("jawOpen")].astype(float),
        width=np.linalg.norm(g(291) - g(61), axis=1) / sref,
        gap=np.linalg.norm(g(14) - g(13), axis=1) / sref,
        flow=np.nancumsum(np.nan_to_num(d["flow_jaw"].astype(float))),
        diffe=d["diff_energy"].astype(float),
        presence=d["presence"].astype(float),
    )
    for k, x in vals.items():
        y = x.copy()
        if k != "presence":
            y[~v] = np.nan
        out[k][idx] = y
    out["valid"][idx] = v
    out["tracked"][idx] = True
    return out


def valid_segments(valid, fps, gap_s=GAP_FILL_S, min_s=MIN_SEG_S):
    """(a, b) frame spans of `valid` after bridging gaps <= gap_s; spans shorter than min_s dropped."""
    v = valid.copy()
    n = len(v)
    i = 0
    while i < n:            # bridge short gaps between valid frames
        if not v[i]:
            j = i
            while j < n and not v[j]:
                j += 1
            if 0 < i and j < n and (j - i) <= gap_s * fps:
                v[i:j] = True
            i = j
        else:
            i += 1
    segs, i = [], 0
    while i < n:
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            if (j - i) >= min_s * fps:
                segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def bandpass_valid(x, valid, fps, segs=None):
    """1st-order zero-phase 0.7-2.5 Hz band-pass inside each valid segment (gaps interpolated), robust z over
    the valid frames, / 20 s rolling RMS (as detect_chews). NaN outside segments."""
    segs = valid_segments(valid, fps) if segs is None else segs
    b, a = signal.butter(1, [BAND[0] / (fps / 2), BAND[1] / (fps / 2)], "band")
    y = np.full(len(x), np.nan)
    for i, j in segs:
        s = x[i:j].astype(float)
        m = np.isfinite(s)
        if m.sum() < 10:
            continue
        s = np.interp(np.arange(len(s)), np.flatnonzero(m), s[m])
        s = s - s.mean()
        if len(s) > 3 * 2 + 1:
            y[i:j] = signal.filtfilt(b, a, s, padlen=min(len(s) - 1, 3 * 3))
    m = np.isfinite(y)
    if m.sum() > 30:
        med = np.median(y[m])
        mad = np.median(np.abs(y[m] - med)) * 1.4826 + 1e-9
        y = (y - med) / mad
        z = np.where(m, y, 0.0)
        w = max(3, int(20 * fps))
        den = np.sqrt(np.maximum(uniform_filter1d(z ** 2, w), 0) / np.maximum(uniform_filter1d(m.astype(float), w), 1e-3))
        y = y / (den + 1e-3)
    return y

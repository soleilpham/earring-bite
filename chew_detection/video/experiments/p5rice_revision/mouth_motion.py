"""Face-loss fill (b): mouth-focused motion fallback inside face-lost stretches.
ROI = lips + chin box from the nearest frame (in time) that has landmarks (original, or crop-recovered when
results/crop/<sid>.npz exists): x = mouth_l..mouth_r +- 0.5 mouth width, y = lip_up_out - 0.4 w .. chin + 0.3 w.
Per frame (grayscale ROI resized to 96 px wide): Farneback optical flow vs the previous frame;
  open_vel = mean vy (lower half: lower lip + chin) - mean vy (top quarter: upper lip)   (+ = mouth opening)
  diff     = mean |frame difference| in the ROI
open_pos = cumulative sum of open_vel (jaw-opening position), band-passed 0.7-2.5 Hz (1st order, zero-phase)
and z-scored per stretch; chews = closing troughs after peaks (min gap 0.33 s) - 0.08 s (detector convention);
score = peak-to-trough prominence in z units.
Output: results/fill_flow/<sid>.csv (t, score, stretch), results/flow_sig/<sid>.npz (per-frame signal + valid mask:
the integration point for any fallback jaw signal).
Run with the face venv (cv2):  ../../.venv/bin/python mouth_motion.py [--workers 3] [SID ...]"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
MARGIN_S = 1.0


def lost_ivs(found, t, fps, min_s=1.0):
    from scipy.ndimage import uniform_filter1d
    tracked = uniform_filter1d(found.astype(float), int(fps)) > 0.8
    out, i, n = [], 0, len(t)
    while i < n:
        if not tracked[i]:
            j = i
            while j < n and not tracked[j]:
                j += 1
            if t[j - 1] - t[i] >= min_s:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def one(sid):
    import cv2
    import pandas as pd
    from scipy import signal
    from extract_pad import video_of
    out_csv = os.path.join(HERE, "results", "fill_flow", f"{sid}.csv")
    if os.path.exists(out_csv):
        return sid, 0
    d = np.load(os.path.join(VID, "outputs", sid, "landmarks.npz"))
    t = np.load(os.path.join(VID, "outputs", sid, "frame_times.npy"))
    fps = float(d["fps"]); W, H = float(d["width"]), float(d["height"])
    names = list(d["key_names"]); P = d["pts"][:, :, :2].copy(); found = d["found"].astype(bool)
    cp = os.path.join(HERE, "results", "crop", f"{sid}.npz")
    have = found.copy()
    if os.path.exists(cp):
        c = np.load(cp); ok = c["found"].astype(bool)
        P[c["idx"][ok]] = c["pts"][ok][:, :, :2]; have[c["idx"][ok]] = True
    ivs = lost_ivs(found, t, fps)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results", "flow_sig"), exist_ok=True)
    if not ivs:
        pd.DataFrame(columns=["t", "score", "stretch"]).to_csv(out_csv, index=False)
        return sid, 0
    good = np.flatnonzero(have)
    g = lambda k, n: P[k, names.index(n)] * [W, H]
    m = int(MARGIN_S * fps)
    want = np.zeros(len(t), bool)
    for a, b in ivs:
        want[max(0, a - m):min(len(t), b + m)] = True
    # one FIXED lips+chin box per stretch (median over frames with landmarks inside the stretch +- margin,
    # else the nearest frame with landmarks): the face is near-static at the table, and a fixed box keeps the flow valid
    stretch_of = np.full(len(t), -1)
    boxes = {}
    for si, (a, b) in enumerate(ivs):
        lo, hi = max(0, a - m), min(len(t), b + m)
        stretch_of[lo:hi] = np.where(stretch_of[lo:hi] < 0, si, stretch_of[lo:hi])
        ks = good[(good >= lo) & (good < hi)]
        if not len(ks) and len(good):
            j = np.searchsorted(good, a); ks = np.array([good[x] for x in (j - 1, j) if 0 <= x < len(good)][:1])
        if not len(ks):
            continue
        bx = []
        for k in ks:
            ml, mr, lu, ch = g(k, "mouth_l"), g(k, "mouth_r"), g(k, "lip_up_out"), g(k, "chin")
            w = max(20.0, abs(mr[0] - ml[0]))
            bx.append((min(ml[0], mr[0]) - .5 * w, lu[1] - .4 * w, max(ml[0], mr[0]) + .5 * w, ch[1] + .3 * w))
        boxes[si] = tuple(int(v) for v in np.nanmedian(np.array(bx), axis=0))
    vel = np.full(len(t), np.nan); dif = np.full(len(t), np.nan)
    cap = cv2.VideoCapture(video_of(sid))
    prev, prev_box = None, None
    for i in range(len(t)):
        if not want[i]:
            ok = cap.grab(); prev = None
            if not ok:
                break
            continue
        ok, fr = cap.read()
        if not ok:
            break
        if not len(good):
            continue
        box = boxes.get(stretch_of[i])
        if box is None:
            prev = None; continue
        x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(fr.shape[1], box[2]), min(fr.shape[0], box[3])
        if x1 - x0 < 10 or y1 - y0 < 10:
            prev = None; continue
        roi = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(roi, (96, max(16, int(96 * (y1 - y0) / (x1 - x0)))), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None and prev.shape == roi.shape and prev_box == (x0, y0, x1, y1):
            fl = cv2.calcOpticalFlowFarneback(prev, roi, None, 0.5, 2, 9, 3, 5, 1.1, 0)
            hh = roi.shape[0]
            vel[i] = fl[hh // 2:, :, 1].mean() - fl[:hh // 4, :, 1].mean()
            dif[i] = np.abs(roi - prev).mean()
        prev, prev_box = roi, (x0, y0, x1, y1)
    cap.release()
    b_, a_ = signal.butter(1, [0.7 / (fps / 2), 2.5 / (fps / 2)], "band")
    sig = np.full(len(t), np.nan); rows = []
    for si, (a, b) in enumerate(ivs):
        lo, hi = max(0, a - m), min(len(t), b + m)
        v = vel[lo:hi].copy()
        if np.isfinite(v).sum() < fps * 1.5:
            continue
        v[~np.isfinite(v)] = 0.0
        pos = np.cumsum(v)
        if len(pos) <= 3 * 3:
            continue
        x = signal.filtfilt(b_, a_, pos)
        med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826 + 1e-9
        z = (x - med) / mad
        sig[lo:hi] = z
        pk, pr = signal.find_peaks(z, distance=max(1, int(0.33 * fps)), prominence=0)
        for p, prom in zip(pk, pr["prominences"]):
            seg = z[p:min(len(z), p + int(0.6 * fps))]
            rise = np.flatnonzero(np.diff(seg) > 0)
            tr = p + (int(np.argmin(seg[: rise[0] + 1])) if len(rise) else int(np.argmin(seg)))
            ct = t[lo + tr] - 0.08
            if t[a] <= ct <= t[b - 1]:
                rows.append(dict(t=ct, score=float(z[p] - z[tr]), prom=float(prom), stretch=si))
    pd.DataFrame(rows, columns=["t", "score", "prom", "stretch"]).to_csv(out_csv, index=False)
    valid = np.isfinite(sig)
    np.savez_compressed(os.path.join(HERE, "results", "flow_sig", f"{sid}.npz"), t=t, sig=np.nan_to_num(sig), valid=valid,
                        vel=vel, diff=dif)
    return sid, len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); ap.add_argument("sids", nargs="*")
    a = ap.parse_args()
    sids = a.sids
    if not sids:
        import pandas as pd
        sids = list(pd.read_csv(os.path.join(VID, "outputs", "summary.csv")).session)
    t0 = time.time()
    with Pool(a.workers) as p:
        for sid, n in p.imap_unordered(one, sids):
            print(sid, n, f"{time.time() - t0:.0f}s", flush=True)

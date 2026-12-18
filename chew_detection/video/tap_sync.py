"""Tap-based video<->wav sync: an independent check of audio_offset.json (audit 2026-11-24).

At the start of every food session the participant slapped the RIGHT earring three times. The three
tap times are annotated in the wav clock (web_app/tap_annotations.json). The same slaps are visible in
the video beside the participant's right ear (IMAGE LEFT on these unmirrored iPhone videos), so the
wav tap pattern -- three times with their own, irregular spacing -- can be slid over a per-frame
"slap contact" score to give an offset that does not depend on chewing sounds at all:

    video_time = wav_time + offset_s          (same convention as audio_offset.json)

Contact score per frame (240x160 gray, ROI beside the right ear from the face landmarks):
  stop_i = max(0, m[i-1] - m[i])      m = mean |frame diff| in the ROI (the hand is halted)
  flow_i = max(0, a[i-1] - a[i+1])    a = max(u, 0), u = mean Farneback x-flow in the ROI
                                     (+x = toward the face; contact ends the toward-face motion)
  score  = sqrt(norm(stop) * norm(flow)), capped    (stop alone also fires at the top of the
                                                     back-swing, half a slap cycle away)
Fit: S(o) = mean_k G*score(tap_k + o), over every o that puts the taps inside the first ~90 s
(independent of any prior offset). Per-tap contact = score-weighted centroid around the frame
nearest tap_k + o_best; offset = median(contact_k - tap_k), residuals = deviations.
Precision: after removing a +14 ms visual bias, tap - audio-confirmed offset has SD 9 ms (max 21 ms)
over the 55 sessions that agreed within 30 ms in the audit (54 tap_confirmed + P10_beef, later tap_consistent).
For ms precision, refine() takes the existing align_audio GCC-PHAT curve and picks its peak within
+-0.1 s of the tap offset (removes alias/ambiguity, keeps the audio precision).

Guard: apply a tap correction only if the label-free chew-train alignment (audio DSP bursts vs video
jaw troughs) does not get worse -- a participant who slaps 4+ times can give a one-slap alias with a
high fit (P8_beef, round 5).

Usage:  .venv/bin/python tap_sync.py P5_beef [P8_rice ...]   -> prints JSON
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))           # repo root
OUT = os.path.join(HERE, "outputs")
TAPS = os.path.join(ROOT, "web_app", "tap_annotations.json")     # written by the web app's tap UI
if not os.path.exists(TAPS):                                     # identical copy bundled with the raw data
    TAPS = os.path.join(ROOT, "data", "raw_data", "tap_annotations.json")
W, H, CS = 240, 160, 10
FRAME = 1 / 30

# acceptance (calibrated on the audit's 70 sessions)
MIN_RATIO = 1.25        # best / best-other-peak (>0.15 s away) of the pattern-scan curve
MIN_EVENT = 1.0         # each tap's contact score (units of the session's 99th percentile)
MAX_RES = 0.040         # each tap's residual after the median fit (s)
VIS_BIAS = 0.0143       # median (visual contact - audio-confirmed tap) over 55 agreeing sessions;
                        # subtracted so offset_tap_s is on the audio clock (scatter SD 9 ms, max 21 ms)


# ------------------------------------------------------------------------------------- inputs
def wav_taps(sid):
    p, food = sid.split("_")
    a = json.load(open(TAPS)).get(f"Study_data_{p}/{food}")
    return None if a is None else np.asarray(a["tap_times_s"], float)


def ear_box(sid, t_end):
    """ROI beside the participant's RIGHT ear: MediaPipe *_l points are image-left here."""
    d = np.load(os.path.join(OUT, sid, "landmarks.npz"))
    k = list(d["key_names"])
    f = d["found"].astype(bool)
    sel = f & (d["t"] <= t_end)
    if sel.sum() < 30:
        sel = f
    if sel.sum() < 30:
        return (40, 140, 0, 100)
    P = np.nanmedian(d["pts"][sel], axis=0)
    g = lambda n: P[k.index(n)]
    fw = abs(g("jaw_r")[0] - g("jaw_l")[0]) * W
    fh = abs(g("chin")[1] - g("forehead")[1]) * H
    sx = min(g("jaw_l")[0], g("eye_l_out")[0]) * W
    box = (sx - 0.9 * fw, sx + 0.25 * fw, g("forehead")[1] * H - 0.35 * fh, g("chin")[1] * H + 0.25 * fh)
    return (int(np.clip(box[0], 0, W - CS)), int(np.clip(box[1], CS, W)),
            int(np.clip(box[2], 0, H - CS)), int(np.clip(box[3], CS, H)))


def roi_series(video, box, t_end):
    """Decode 0..t_end at 240x160 gray; return ROI mean |diff| and mean x-flow per frame."""
    x0, x1, y0, y1 = box
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-t", f"{t_end:.3f}", "-i", video, "-an",
           "-vf", f"scale={W}:{H},format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    m, u, prev, prev_s = [], [], None, None
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H:
            break
        f8 = np.frombuffer(b, np.uint8).reshape(H, W)
        fs = cv2.resize(f8, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        if prev is None:
            m.append(0.0); u.append(0.0)
        else:
            m.append(float(np.abs(f8[y0:y1, x0:x1].astype(np.int16) - prev[y0:y1, x0:x1]).mean()))
            fl = cv2.calcOpticalFlowFarneback(prev_s, fs, None, 0.5, 2, 9, 3, 5, 1.1, 0)
            u.append(float(fl[y0 // 2:y1 // 2, x0 // 2:x1 // 2, 0].mean() * 2))
        prev, prev_s = f8, fs
    p.wait()
    return np.asarray(m), np.asarray(u)


# ------------------------------------------------------------------------------------- scoring
def _norm(x, cap):
    return np.minimum(x / (np.percentile(x, 99.0) + 1e-6), cap)


def contact_score(m, u):
    stop = np.zeros_like(m)
    stop[1:] = np.maximum(m[:-1] - m[1:], 0)
    a = np.maximum(u, 0)
    fl = np.zeros_like(a)
    fl[1:-1] = np.maximum(a[:-2] - a[2:], 0)
    return _norm(np.sqrt(_norm(fl, 10) * _norm(stop, 10)), 4.0)


def fit_taps(t, score, taps, t_end):
    sm = gaussian_filter1d(score, sigma=0.5, mode="constant")
    offs = np.arange(-taps[0] + 0.05, t_end - taps[-1] - 0.05, 0.002)
    curve = np.mean([np.interp(tk + offs, t, sm, left=0, right=0) for tk in taps], axis=0)
    i = int(np.argmax(curve))
    far = np.abs(offs - offs[i]) > 0.15
    ratio = curve[i] / (curve[far].max() + 1e-9) if far.any() else np.inf
    contact, ev = [], []
    for tk in taps:
        w = np.abs(t - (tk + offs[i])) <= 1.5 * FRAME
        j = np.flatnonzero(w)[np.argmax(score[w])]
        n = np.abs(t - t[j]) <= 1.1 * FRAME
        sw = score[n].sum()
        contact.append((t[n] * score[n]).sum() / sw if sw > 0 else t[j])
        ev.append(score[j])
    oe = np.asarray(contact) - taps
    o = float(np.median(oe))
    res = oe - o
    ok = bool(ratio >= MIN_RATIO and min(ev) >= MIN_EVENT and np.abs(res).max() <= MAX_RES)
    def support(off):   # scan-curve value at a candidate offset, relative to the peak
        m = np.abs(offs - (off + VIS_BIAS)) <= 0.02
        return float(curve[m].max() / curve[i]) if m.any() else float("nan")
    return dict(offset_tap_s=o - VIS_BIAS, residual_ms=np.round(res * 1e3, 1).tolist(), ratio=float(ratio),
                event_strength=np.round(ev, 2).tolist(), contact_video_s=np.round(contact, 4).tolist(), ok=ok,
                support=support)


def refine(video, wav, offset_tap, half=0.1):
    """Audio refinement near the tap offset using the existing align_audio estimators."""
    sys.path.insert(0, HERE)
    import align_audio as A
    a0 = A.audio_start_pts(video)
    xv, xw = A._load(video), A._load(wav)
    _, _, cc, lags = A._gcc_phat(A._onset(xv), A._onset(xw), 45.0)
    c = offset_tap - a0
    m = np.abs(lags - c) <= half
    k = np.flatnonzero(m)[np.argmax(cc[m])]
    bg = (np.abs(lags - c) <= 5.0) & (np.abs(lags - lags[k]) > 0.1)
    z = (cc[k] - cc[bg].mean()) / (cc[bg].std() + 1e-12)
    return float(lags[k] + a0), float(z)


def decide(tap, cur_offset, gcc=None, gcc_z=None):
    """Sync label from the tap fit, the current offset and the audio refinement.

    Never auto-apply a correction: participants often slap 4+ times, so the 3-tap pattern can
    alias by one slap (P4_broccoli, P5_rice). Corrections are proposals to confirm on a contact sheet.
    """
    d = tap["offset_tap_s"] - cur_offset
    sup = tap["support"](cur_offset)
    if not tap["ok"]:
        return cur_offset, ("tap_consistent" if sup >= 0.85 else "tap_unusable")
    if abs(d) <= 0.03:
        return cur_offset, "tap_confirmed"            # keep the audio-precise current offset
    if sup >= 0.85:
        return cur_offset, "tap_ambiguous"            # current is an equally good tap alignment
    if abs(d) <= 0.06:
        return cur_offset, "tap_supported"            # within ~1.5 frames
    if gcc is not None and gcc_z is not None and gcc_z >= 4 and abs(gcc - tap["offset_tap_s"]) <= 0.05:
        return gcc, "tap_corrected_audio"              # tap picks the peak, audio gives precision
    return tap["offset_tap_s"], "tap_corrected"        # frame-precision only


def tap_sync(sid, video, wav, cur_offset=None, t_min=90.0):
    taps = wav_taps(sid)
    if taps is None:
        return dict(sid=sid, status="no_taps")
    t_end = max(t_min, taps[-1] + (cur_offset or 0) + 6.0)
    box = ear_box(sid, t_end)
    m, u = roi_series(video, box, t_end)
    t = np.load(os.path.join(OUT, sid, "frame_times.npy"))[: len(m)]
    m, u = m[: len(t)], u[: len(t)]
    r = fit_taps(t, contact_score(m, u), taps, float(t[-1]))
    r.update(sid=sid, box=box)
    support = r.pop("support")
    if cur_offset is not None:
        g, gz = refine(video, wav, r["offset_tap_s"]) if r["ok"] else (None, None)
        r["offset_gcc_s"], r["gcc_z"] = g, gz
        r["support"] = support
        r["offset_s"], r["sync"] = decide(r, cur_offset, g, gz)
        r["tap_support_current"] = support(cur_offset)
        del r["support"]
    return r


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from run_extract_all import DATA, list_videos
    vids = list_videos()
    for sid in sys.argv[1:]:
        cur = json.load(open(os.path.join(OUT, sid, "audio_offset.json")))["offset_s"]
        p, food = sid.split("_")
        wav = os.path.join(DATA, f"Study_data_{p}", f"{sid}.wav")
        print(json.dumps(tap_sync(sid, vids[sid], wav, cur), indent=1))

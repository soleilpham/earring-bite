"""Stage 2 - turn face landmarks into a jaw-movement signal and mark each chew.

Signal ("jaw"), from two channels:
    * chin-to-nasion distance / 30 s running median of the inter-ocular distance  (chin moving down = up)
    * MediaPipe 'jawOpen' blendshape
  each: gaps interpolated -> 1st-order zero-phase band-pass 0.7-2.5 Hz (chewing is ~1-2.5 chews/s)
  -> robust z (face-found frames) -> / its own 20 s rolling RMS; then the two are averaged.

Chew time = jaw-closing trough of each cycle minus CHEW_SHIFT_S (audited 2026-11-23,
leave-one-participant-out: the trough is the most consistent anchor across people).

Chew = one jaw open/close cycle = one peak of the band-passed signal that
  * is >= MIN_GAP_S after the previous chew,
  * has prominence >= PROM_K * local amplitude (rolling RMS),
  * lies inside a "chewing" segment: rhythmic (peak autocorrelation at chew-period lags in a
    RHYTHM_WIN_S window > RHYTHM_TH), face tracked, at least MIN_SEG_S long.
"""
import os

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

BAND = (0.7, 2.5)    # audit: order-1 0.7-2.5 Hz beat order-3 0.7-3.0 Hz in 13/13 held-out folds
BAND_ORDER = 1
CHEW_SHIFT_S = 0.08  # chew time = trough - 0.08 s (LOPO choice in 12/13 folds) = annotator (label) convention
IOD_REF_S = 30.0     # chin-nasion is divided by a 30 s running median of the inter-ocular distance
BURST_SHIFT_S = 0.12 # physical chew (audio burst peak) = trough - 0.12 s, label-free audit finding
MIN_GAP_S = 0.33
PROM_K = 0.6
RMS_WIN_S = 3.0
RHYTHM_TH = 0.375    # audit round 14 (with LN_WIN_S); was 0.35. rhythm: peak autocorrelation at chew-like lag (frames int(0.33 fps)..int(1.4 fps)-1 = 0.30-1.33 s) in a RHYTHM_WIN_S window
RHYTHM_WIN_S = 2.0   # audit round 2: 2 s beat 3 s in 13/13 held-out folds (+0.005 F1)
LN_WIN_S = 20.0      # audit round 14: each z-scored channel / its own 20 s rolling RMS before fusing
MIN_SEG_S = 1.5      # shortest chewing bout kept
BOUT_EXT_K = 0.5     # cycle-2 FP/FN audit: each bout extended on both sides by 0.5 x its median inter-chew interval
                     # (tracked frames only): first / last chews of a bout are the most common in-face misses
MOUTH_OPEN_MAX = 0.04  # cycle-2 FP/FN audit: a cycle whose median inner-lip gap / 30 s median IOD (opening peak - 0.1 s
                       # .. trough + 0.1 s) exceeds this is a bite / fork closure / talk / laugh, not a chew
BITE_WIN_S = 2.0     # a big opening in the first BITE_WIN_S of a bout ...
BITE_K = 1.8         # ... with prominence > BITE_K * bout median is a bite, not a chew
LOW_AMP_BOUT_K = 0.3   # 2026-12-18 (H1): drop a chew group whose median pre-normalisation jaw RMS (3 s) is < 0.3 x the
LOW_AMP_GAP_S = 2.0    # session's chewing RMS; group = chews < 2 s apart. LOPO: threshold 0.3 in 14/14 folds, label F1
                       # +0.0054 (13/14 participants up, 0 down), audio-ensemble F1 +0.0054, count error better;
                       # removes 411 of the 1792 chews outside key-press runs (18 audio-supported)
FILL_MIN_LOST_S = 1.0  # face-lost stretch (1 s mean face_found <= 0.8, as `tracked`) at least this long can be filled
FILL_MIN_SEP_S = 0.25  # a filled chew must be > this from every detector chew


def _fill(x):
    x = np.asarray(x, float).copy()
    m = ~np.isfinite(x)
    if m.all():
        return np.zeros_like(x), m
    if m.any():
        x[m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), x[~m])
    return x, m


def _z(x, ref=None):
    """Robust z-score. Median / MAD come from `ref` frames (the face-found ones) when given:
    long interpolated face-lost stretches are flat, so a MAD over all frames can collapse to
    ~0 and blow the signal up (P2: |jaw| reached 2.5e8) and skew the chin/jawOpen fusion."""
    r = x[ref] if ref is not None and ref.sum() > 30 else x
    med = np.median(r)
    mad = np.median(np.abs(r - med)) * 1.4826 + 1e-9
    return (x - med) / mad


def raw_signals(npz):
    d = np.load(npz, allow_pickle=False)
    names = list(d["key_names"])
    P = d["pts"][:, :, :2] * np.array([float(d["width"]), float(d["height"])], np.float32)
    g = lambda n: P[:, names.index(n)]
    iod = np.linalg.norm(g("eye_l_out") - g("eye_r_out"), axis=1)
    # scale reference for chin-nasion: a 30 s running median of the inter-ocular distance. The per-frame
    # IOD carries ~20% of chin-nasion's 0.7-2.5 Hz variance as uncorrelated landmark noise (audit round 10);
    # the slow median keeps invariance to the participant moving toward / away from the camera.
    fps = float(d["fps"])
    iod_ref = median_filter(_fill(iod)[0], int(IOD_REF_S * fps) | 1, mode="nearest")
    iod_ref[~np.isfinite(iod)] = np.nan
    t = d["t"]
    side = os.path.join(os.path.dirname(npz), "frame_times.npy")   # real PTS (see retime_frames.py)
    if os.path.exists(side):
        tp = np.load(side)
        if len(tp) == len(t):
            t = tp
    return dict(
        t=t, fps=fps, found=d["found"].astype(bool),
        chin_nasion=np.linalg.norm(g("chin") - g("nasion"), axis=1) / iod_ref,
        lip_gap=np.linalg.norm(g("lip_up_in") - g("lip_lo_in"), axis=1) / iod,
        lip_gap_ref=np.linalg.norm(g("lip_up_in") - g("lip_lo_in"), axis=1) / iod_ref,
        jaw_open=d["jaw_open"].astype(float), pitch=d["pitch"].astype(float),
    )


def rhythmicity(x, fps, win_s=RMS_WIN_S, step=3):
    """Per-frame periodicity: max normalised autocorrelation at chew-period lags
    (frames int(0.33 fps) to int(1.4 fps) - 1, i.e. 0.30-1.33 s at ~30 fps) of the signal in a centred win_s window."""
    n, w = len(x), int(win_s * fps)
    l0, l1 = int(0.33 * fps), int(1.4 * fps)
    centres = np.arange(0, n, step)
    out = np.zeros(len(centres))
    for k, c in enumerate(centres):
        a, b = max(0, c - w // 2), min(n, c + w // 2)
        seg = x[a:b] - x[a:b].mean()
        if len(seg) < l1 + 5:
            continue
        den = np.dot(seg, seg) + 1e-9
        ac = [np.dot(seg[:-L], seg[L:]) / den * len(seg) / (len(seg) - L) for L in range(l0, l1)]
        out[k] = max(ac)
    return np.interp(np.arange(n), centres, out)


def trough_frame(jaw, pk, fps):
    """Frame of the jaw-closing trough that follows each opening peak (first local minimum
    within int(0.6 fps) frames, i.e. about 0.53 s, after the peak). With correct audio sync, labels sit ~0.08 s before this trough, ~0.09 s
    after half-closing and ~0.25 s after the opening peak."""
    out = np.empty(len(pk), int)
    for n, i in enumerate(pk):
        seg = jaw[i:min(len(jaw), i + int(0.6 * fps))]
        rise = np.flatnonzero(np.diff(seg) > 0)
        out[n] = i + int(np.argmin(seg[: rise[0] + 1])) if len(rise) else i + int(np.argmin(seg))
    return out


def _segments(mask, t, min_len):
    segs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if t[j - 1] - t[i] >= min_len:
                segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def _rate(chew_t, peak_frame, segs):
    """Instantaneous chew rate (Hz); NaN for the first chew of each bout so the gap between bouts
    is not counted as a chew interval (it biased summary median_rate_hz by up to 0.3 Hz)."""
    r = np.r_[np.nan, 1 / np.diff(chew_t)]
    for i, j in segs:
        m = np.flatnonzero((peak_frame >= i) & (peak_frame < j))
        if len(m):
            r[m[0]] = np.nan
    return r


def lost_intervals(t, found, fps, min_s=FILL_MIN_LOST_S):
    """[(t_start, t_end)] of face-lost stretches (frames not `tracked`: 1 s mean of face_found <= 0.8) >= min_s."""
    tracked = uniform_filter1d(np.asarray(found, float), int(fps)) > 0.8
    return [(t[i], t[j - 1]) for i, j in _segments(~tracked, t, min_s)]


def fallback_chews(t, sig, valid, fps):
    """INTEGRATION POINT for a face-lost fallback jaw/mouth signal (e.g. lip-ROI optical flow, a mouth model):
    per-frame `sig` (band-passed, mouth OPENING = up) with a boolean `valid` mask, on the video frame clock `t`.
    Each valid run >= 1.5 s is robust-z-scored and gated like the main detector (rhythmicity > RHYTHM_TH,
    prominence >= PROM_K x 3 s RMS, MIN_GAP_S); chew = closing trough - CHEW_SHIFT_S. Returns chew times."""
    out = []
    for i, j in _segments(np.asarray(valid, bool), t, 1.5):
        x = np.asarray(sig[i:j], float)
        x = _z(x)
        rms = np.sqrt(np.maximum(uniform_filter1d(x ** 2, max(3, int(RMS_WIN_S * fps))), 0))
        rh = rhythmicity(x, fps, RHYTHM_WIN_S)
        pk, pr = signal.find_peaks(x, distance=max(1, int(MIN_GAP_S * fps)), prominence=0)
        pk = pk[(pr["prominences"] >= PROM_K * rms[pk]) & (rh[pk] > RHYTHM_TH)]
        if len(pk):
            out.append(t[i + trough_frame(x, pk, fps)] - CHEW_SHIFT_S)
    return np.sort(np.concatenate(out)) if out else np.array([])


def fill_face_lost(chews, bouts, t, found, fps, cand_t, source):
    """Add candidate chews (video time) that fall inside face-lost stretches and > FILL_MIN_SEP_S from every
    chew already in `chews`, tagged `source`; returns (chews, bouts) renumbered. Filled rows: trough_t = t + CHEW_SHIFT_S,
    open_t = t - 0.25 (typical label-after-opening-peak lag), burst_t = trough_t - BURST_SHIFT_S, prominence 0,
    rate_hz empty. Runs of filled chews (gaps <= 2 s, >= 2 chews) become bouts with the same source."""
    cand = np.sort(np.asarray(cand_t, float))
    ivs = lost_intervals(t, found, fps)
    m = np.zeros(len(cand), bool)
    for a, b in ivs:
        m |= (cand >= a) & (cand <= b)
    cand = cand[m]
    if len(chews) and len(cand):
        cand = cand[np.min(np.abs(cand[:, None] - chews.t.values[None, :]), axis=1) > FILL_MIN_SEP_S]
    if "source" not in chews:
        chews = chews.assign(source="video")
    if "source" not in bouts:
        b2 = bouts.assign(source="video"); b2.attrs = bouts.attrs; bouts = b2
    if not len(cand):
        return chews, bouts
    tr = cand + CHEW_SHIFT_S
    add = pd.DataFrame(dict(chew=0, frame=np.clip(np.searchsorted(t, tr), 0, len(t) - 1), t=cand, open_t=cand - 0.25,
                            trough_t=tr, burst_t=tr - BURST_SHIFT_S, prominence=0.0, rate_hz=np.nan, source=source))
    out = pd.concat([chews, add], ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)
    out["chew"] = np.arange(1, len(out) + 1)
    grp = np.r_[0, np.cumsum(np.diff(cand) > 2.0)]
    nb = [dict(start_s=cand[grp == g][0] - CHEW_SHIFT_S, end_s=cand[grp == g][-1] + CHEW_SHIFT_S,
               n_chews=int((grp == g).sum()), source=source) for g in np.unique(grp) if (grp == g).sum() >= 2]
    attrs = bouts.attrs
    bouts = pd.concat([bouts, pd.DataFrame(nb, columns=bouts.columns)], ignore_index=True).sort_values("start_s").reset_index(drop=True) \
        if nb else bouts
    bouts.attrs = attrs
    return out, bouts


def detect(npz):
    s = raw_signals(npz)
    t, fps = s["t"], s["fps"]
    b, a = signal.butter(BAND_ORDER, [BAND[0] / (fps / 2), BAND[1] / (fps / 2)], "band")
    chin, miss = _fill(s["chin_nasion"])
    jo, _ = _fill(s["jaw_open"])
    lip, _ = _fill(s["lip_gap"])
    f = lambda x: signal.filtfilt(b, a, x) if len(x) > 30 else x * 0
    chin_bp, jo_bp, lip_bp = f(chin), f(jo), f(lip)
    # keep the chin / jawOpen balance when one channel's amplitude drifts within a session (audit round 14)
    ln = lambda z: z / (np.sqrt(np.maximum(uniform_filter1d(z ** 2, max(3, int(LN_WIN_S * fps))), 0)) + 1e-3)
    zc, zj = _z(chin_bp, ~miss), _z(jo_bp, ~miss)
    jaw = (ln(zc) + ln(zj)) / 2.0

    win = max(3, int(RMS_WIN_S * fps))
    rms = np.sqrt(np.maximum(uniform_filter1d(jaw ** 2, win), 0))   # clamp float round-off
    # long gaps without a face are never "chewing"
    tracked = uniform_filter1d((~miss).astype(float), int(fps)) > 0.8
    # chewing bouts: rhythmic jaw motion (the audit tested relative-RMS, absolute-RMS and no gate: all worse)
    active = (rhythmicity(jaw, fps, RHYTHM_WIN_S) > RHYTHM_TH) & tracked
    segs = _segments(active, t, MIN_SEG_S)
    in_seg = np.zeros(len(t), bool)
    for i, j in segs:
        in_seg[i:j] = True

    pk, props = signal.find_peaks(jaw, distance=max(1, int(MIN_GAP_S * fps)), prominence=0)
    cand = props["prominences"] >= PROM_K * rms[pk]
    # extend each bout by BOUT_EXT_K x its own median chew interval (only over tracked frames)
    ext = in_seg.copy()
    for i, j in segs:
        m = pk[cand & (pk >= i) & (pk < j)]
        if len(m) < 3:
            continue
        p = int(round(BOUT_EXT_K * np.median(np.diff(m))))
        ext[max(0, i - p):i] = True
        ext[j:min(len(t), j + p)] = True
    ext &= tracked | in_seg
    keep = cand & ext[pk]
    pk, prom = pk[keep], props["prominences"][keep]
    # drop wide-open-mouth cycles (bite / fork closure, talking, laughing)
    tr0, w, lipr = trough_frame(jaw, pk, fps), int(0.1 * fps), s["lip_gap_ref"]
    lp = np.array([np.nanmedian(lipr[max(0, a - w):b + w + 1]) if np.isfinite(lipr[max(0, a - w):b + w + 1]).any() else 0.0
                   for a, b in zip(pk, tr0)])
    ok = lp <= MOUTH_OPEN_MAX
    pk, prom = pk[ok], prom[ok]
    # bouts as reported = the extended spans, so every kept chew is counted in a bout
    segs = _segments(ext, t, 0.0)
    in_seg = ext

    # tag the bite (large mouth opening that starts a bout) separately from chews
    is_bite = np.zeros(len(pk), bool)
    for i, j in segs:
        m = np.flatnonzero((pk >= i) & (pk < j))
        if len(m) < 3:
            continue
        med = np.median(prom[m])
        early = m[t[pk[m]] - t[i] <= BITE_WIN_S]
        big = early[prom[early] > BITE_K * med]
        is_bite[big] = True
    peak_frame = pk
    pk = trough_frame(jaw, pk, fps)
    chew_t = t[pk] - CHEW_SHIFT_S

    # drop low-amplitude bouts (2026-12-18 P5_rice revision, H1): the 20 s RMS normalisation blows tiny
    # still-face ripples up to chew size. rel = 3 s RMS of the fused jaw BEFORE that normalisation at each
    # opening peak / its median over the session's chewing frames; chews closer than LOW_AMP_GAP_S form a
    # group and a group whose median rel < LOW_AMP_BOUT_K is dropped.
    if len(chew_t):
        pre = (zc + zj) / 2.0
        pre_rms = np.sqrt(np.maximum(uniform_filter1d(pre ** 2, win), 0))
        ref = np.median(pre_rms[in_seg]) if in_seg.any() else np.median(pre_rms)
        rel = pre_rms[peak_frame] / (ref + 1e-9)
        grp = np.r_[0, np.cumsum(np.diff(chew_t) > LOW_AMP_GAP_S)]
        ok = pd.Series(rel).groupby(grp).transform("median").values >= LOW_AMP_BOUT_K
        peak_frame, pk, chew_t, prom, is_bite = peak_frame[ok], pk[ok], chew_t[ok], prom[ok], is_bite[ok]
        # bouts left without chews are dropped (and their frames no longer flagged as chewing)
        keep_segs = [(i, j) for i, j in segs if ((peak_frame >= i) & (peak_frame < j)).any()]
        for i, j in segs:
            if (i, j) not in keep_segs:
                in_seg[i:j] = False
        segs = keep_segs
    bites = t[peak_frame[is_bite]]   # tag only: bites stay in the chew list (audit: most tagged bites are mid-bout chews)

    sig = pd.DataFrame(dict(
        t=t, face_found=s["found"].astype(int), chin_nasion=s["chin_nasion"], jaw_open=s["jaw_open"],
        lip_gap=s["lip_gap"], pitch=s["pitch"], chin_bp=chin_bp, jaw_open_bp=jo_bp, lip_bp=lip_bp,
        jaw=jaw, rms=rms, chewing=in_seg.astype(int)))
    chews = pd.DataFrame(dict(chew=np.arange(1, len(pk) + 1), frame=pk, t=chew_t, open_t=t[peak_frame],
                              trough_t=t[pk], burst_t=t[pk] - BURST_SHIFT_S, prominence=prom,
                              rate_hz=_rate(chew_t, peak_frame, segs) if len(pk) else []))
    # count by opening peak: every kept peak lies in a bout (its trough may fall just after it)
    bouts = pd.DataFrame([dict(start_s=t[i], end_s=t[j - 1], n_chews=int(((peak_frame >= i) & (peak_frame < j)).sum()))
                          for i, j in segs], columns=["start_s", "end_s", "n_chews"])
    bouts.attrs["bites"] = bites
    return sig, chews, bouts

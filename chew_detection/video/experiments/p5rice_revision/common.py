"""Shared harness for the P5_rice-inspired revision experiments (read-only on outputs/).

detect_ext(npz, cfg) mirrors detect_chews.detect() step by step; with cfg={} it must reproduce
outputs/<sid>/chews.csv exactly (checked by verify_baseline.py). Hooks:
  cfg["extra_channels"]: list of (name, weight) lateral channels fused into the jaw signal (H3)
  cfg["lat_sign"]: "corr" -> each lateral channel's sign/lag is set label-free from its correlation with the baseline jaw
It also returns per-chew features used by the post-hoc filters (H1, H2, H3-gate).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.abspath(os.path.join(VID, "..", ".."))
OUT = os.path.join(VID, "outputs")
DATA = os.path.join(ROOT, "data", "raw_data")
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, VID)
import detect_chews as D  # noqa: E402
from align_audio import load_labels  # noqa: E402

AUDIO_NPZ = os.path.join(ROOT, "chew_detection", "audio", "outputs", "ensemble_best_preds.npz")


def sessions(eval_only=True):
    s = pd.read_csv(os.path.join(OUT, "summary.csv"))
    if eval_only:
        s = s[s.tp.notna() & ~s.sync.isin(["ambiguous", "auto_unreliable", "corrected_video"])]
    return list(s.session)


def pid(sid):
    return sid.split("_")[0]


def lat_raw(npz):
    """Lateral (mouth-stretch) geometry from saved landmarks, scaled by a 30 s running median of
    nose_tip-chin (valid when the eyes are cut off; IOD is not)."""
    d = np.load(npz, allow_pickle=False)
    names = list(d["key_names"])
    P = d["pts"][:, :, :2] * np.array([float(d["width"]), float(d["height"])], np.float32)
    g = lambda n: P[:, names.index(n)]
    dist = lambda a, b: np.linalg.norm(g(a) - g(b), axis=1)
    fps = float(d["fps"])
    sc = dist("nose_tip", "chin")
    sc_ref = median_filter(D._fill(sc)[0], int(30 * fps) | 1, mode="nearest")
    out = dict(
        mouth_w=dist("mouth_l", "mouth_r"),
        cheek_w=dist("cheek_l", "cheek_r"),
        jaw_w=dist("jaw_l", "jaw_r"),
        corner_chin=(dist("mouth_l", "chin") + dist("mouth_r", "chin")) / 2,
        corner_nose=(dist("mouth_l", "nose_tip") + dist("mouth_r", "nose_tip")) / 2,
        lip_out=dist("lip_up_out", "lip_lo_out"),
        nose_chinup=dist("nose_tip", "chin_up"),
    )
    return {k: v / sc_ref for k, v in out.items()}, sc_ref


def _bp(fps):
    return signal.butter(D.BAND_ORDER, [D.BAND[0] / (fps / 2), D.BAND[1] / (fps / 2)], "band")


def detect_ext(npz, cfg=None, extra=None):
    """detect_chews.detect() with hooks. extra: dict name -> per-frame raw array (lateral / blendshape)."""
    cfg = cfg or {}
    s = D.raw_signals(npz)
    t, fps = s["t"], s["fps"]
    b, a = _bp(fps)
    chin, miss = D._fill(s["chin_nasion"])
    jo, _ = D._fill(s["jaw_open"])
    f = lambda x: signal.filtfilt(b, a, x) if len(x) > 30 else x * 0
    chin_bp, jo_bp = f(chin), f(jo)
    ln = lambda z: z / (np.sqrt(np.maximum(uniform_filter1d(z ** 2, max(3, int(D.LN_WIN_S * fps))), 0)) + 1e-3)
    zc, zj = D._z(chin_bp, ~miss), D._z(jo_bp, ~miss)
    jaw0 = (ln(zc) + ln(zj)) / 2.0
    pre = (zc + zj) / 2.0            # fused signal BEFORE the 20 s RMS normalisation (session-z units)
    jaw = jaw0
    chans = cfg.get("extra_channels") or []
    if chans:
        acc, wsum = ln(zc) + ln(zj), 2.0
        for name, wgt in chans:
            x, _ = D._fill(extra[name])
            z = ln(D._z(f(x), ~miss))
            # label-free sign + lag: max |xcorr| with the baseline jaw within +-0.3 s
            L = int(0.3 * fps)
            best = max(range(-L, L + 1), key=lambda l: abs(np.dot(np.roll(z, l)[L:-L], jaw0[L:-L])))
            r = np.dot(np.roll(z, best)[L:-L], jaw0[L:-L])
            acc = acc + wgt * np.sign(r) * np.roll(z, best)
            wsum += wgt
        jaw = acc / wsum

    win = max(3, int(D.RMS_WIN_S * fps))
    rms = np.sqrt(np.maximum(uniform_filter1d(jaw ** 2, win), 0))
    tracked = uniform_filter1d((~miss).astype(float), int(fps)) > 0.8
    rh = D.rhythmicity(jaw, fps, D.RHYTHM_WIN_S)
    active = (rh > cfg.get("rhythm_th", D.RHYTHM_TH)) & tracked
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
        ext[max(0, i - p):i] = True
        ext[j:min(len(t), j + p)] = True
    ext &= tracked | in_seg
    keep = cand & ext[pk]
    pk, prom = pk[keep], props["prominences"][keep]
    tr0, w, lipr = D.trough_frame(jaw, pk, fps), int(0.1 * fps), s["lip_gap_ref"]
    lp = np.array([np.nanmedian(lipr[max(0, a - w):b + w + 1]) if np.isfinite(lipr[max(0, a - w):b + w + 1]).any() else 0.0
                   for a, b in zip(pk, tr0)])
    ok = lp <= D.MOUTH_OPEN_MAX
    pk, prom, lp = pk[ok], prom[ok], lp[ok]
    tr = D.trough_frame(jaw, pk, fps)
    chew_t = t[tr] - D.CHEW_SHIFT_S

    # ---- per-chew features ----
    pre_rms = np.sqrt(np.maximum(uniform_filter1d(pre ** 2, win), 0))
    seg_frames = ext.copy()
    chew_ref = np.median(pre_rms[seg_frames]) if seg_frames.any() else np.median(pre_rms)
    amp_pre = pre[pk] - pre[tr]                     # peak-to-trough in session-z units (no 20 s RMS)
    amp_chin = chin_bp[pk] - chin_bp[tr]            # chin-nasion / IOD units
    amp_jo = jo_bp[pk] - jo_bp[tr]                  # jawOpen units
    lipg = s["lip_gap_ref"]
    jor = s["jaw_open"]
    w1 = int(1.0 * fps)
    pre_lip = np.array([np.nanmax(lipg[max(0, p - w1):p + 1]) if np.isfinite(lipg[max(0, p - w1):p + 1]).any() else 0 for p in pk])
    pre_jo = np.array([np.nanmax(jor[max(0, p - w1):p + 1]) if np.isfinite(jor[max(0, p - w1):p + 1]).any() else 0 for p in pk])
    feats = pd.DataFrame(dict(t=chew_t, open_t=t[pk], trough_t=t[tr], prominence=prom, rms=rms[pk],
                              amp_pre=amp_pre, rel_amp=amp_pre / (chew_ref + 1e-9),
                              rel_rms=pre_rms[pk] / (chew_ref + 1e-9),
                              amp_chin=amp_chin, amp_jo=amp_jo, lip_med=lp, pre_lip=pre_lip, pre_jo=pre_jo,
                              rhythm=rh[pk]))
    # H2: seconds since the mouth was last wide open (inner-lip gap / IOD_ref > G) before the opening peak
    for G in (0.06, 0.1, 0.15):
        wide = np.flatnonzero(np.nan_to_num(lipg, nan=0.0) > G)
        idx = np.searchsorted(wide, pk, side="right") - 1
        feats[f"dt_wide{int(G * 100):02d}"] = np.where(idx >= 0, t[pk] - t[wide[np.maximum(idx, 0)]], 99.0) if len(wide) else 99.0
    # chin still descending from a big opening: chin-nasion (raw, /IOD) 0.5 s before the peak minus at the trough,
    # relative to the session's chewing peak-to-trough chin amplitude
    h = int(0.5 * fps)
    cn = D._fill(s["chin_nasion"])[0]
    med_amp = np.median(np.abs(amp_chin)) + 1e-9
    feats["settle"] = (cn[np.maximum(pk - h, 0)] - cn[tr]) / med_amp
    segx = D._segments(ext, t, 0.0)
    sid_of = np.full(len(t), -1)
    for k, (i, j) in enumerate(segx):
        sid_of[i:j] = k
    feats["seg"] = sid_of[pk]
    feats["seg_dur"] = [t[segx[k][1] - 1] - t[segx[k][0]] if k >= 0 else 0 for k in sid_of[pk]]
    # segment-level amplitude: median pre-RMS over the whole segment's frames / chew_ref
    feats["seg_rel_rms"] = [np.median(pre_rms[segx[k][0]:segx[k][1]]) / (chew_ref + 1e-9) if k >= 0 else 0 for k in sid_of[pk]]
    sess_amp = dict(chew_ref=float(chew_ref))
    return feats, dict(t=t, fps=fps, jaw=jaw, ext=ext, miss=miss, **sess_amp)


def match(det, lab, tol):
    det, lab = np.sort(np.asarray(det, float)), np.sort(np.asarray(lab, float))
    i = j = tp = 0
    while i < len(det) and j < len(lab):
        if lab[j] < det[i] - tol:
            j += 1
        elif det[i] < lab[j] - tol:
            i += 1
        else:
            tp += 1; i += 1; j += 1
    return tp


def matched_mask(det, ref, tol):
    """bool per det: has a one-to-one partner in ref within tol (same sweep as match)."""
    o = np.argsort(det); d = np.asarray(det, float)[o]; r = np.sort(np.asarray(ref, float))
    m = np.zeros(len(d), bool); i = j = 0
    while i < len(d) and j < len(r):
        if r[j] < d[i] - tol:
            j += 1
        elif d[i] < r[j] - tol:
            i += 1
        else:
            m[i] = True; i += 1; j += 1
    out = np.zeros(len(d), bool); out[o] = m
    return out


_AUD = None


def session_ref(sid):
    """labels (video time, key repeats dropped), audio ensemble chews (video time), span, offset."""
    global _AUD
    if _AUD is None:
        _AUD = dict(np.load(AUDIO_NPZ, allow_pickle=True))
    off = json.load(open(os.path.join(OUT, sid, "audio_offset.json")))["offset_s"]
    p = pid(sid)
    import wave
    with wave.open(os.path.join(DATA, f"Study_data_{p}", f"{sid}.wav")) as w:
        wav_dur = w.getnframes() / w.getframerate()
    lab = load_labels(os.path.join(DATA, f"Study_data_{p}", f"{sid}.txt")) + off
    ft = np.load(os.path.join(OUT, sid, "frame_times.npy"))
    lo, hi = max(0.0, off), min(float(ft[-1]), off + wav_dur)
    lab = lab[(lab >= lo) & (lab <= hi)]
    aud = np.asarray(_AUD.get(sid, np.array([])), float) + off
    aud = aud[(aud >= lo) & (aud <= hi)]
    return dict(lab=lab, aud=aud, lo=lo, hi=hi, off=off)


def runs(times, gap=2.0, min_n=3):
    t = np.sort(np.asarray(times, float)); out, i = [], 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and t[j + 1] - t[j] <= gap:
            j += 1
        if j - i >= min_n - 1:
            out.append((t[i], t[j]))
        i = j + 1
    return out


def score(det, ref):
    """counts for one session: det = chew times (video), ref from session_ref."""
    det = np.asarray(det, float)
    d = det[(det >= ref["lo"]) & (det <= ref["hi"])]
    lab, aud = ref["lab"], ref["aud"]
    return dict(n_det=len(d), n_lab=len(lab), n_aud=len(aud),
                tp15=match(d, lab, 0.15), tp25=match(d, lab, 0.25), tpa=match(d, aud, 0.15), tpa25=match(d, aud, 0.25))


def pooled(rows):
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    nd, nl, na = df.n_det.sum(), df.n_lab.sum(), df.n_aud.sum()
    return dict(f1_15=2 * df.tp15.sum() / max(1, nd + nl), f1_25=2 * df.tp25.sum() / max(1, nd + nl),
                f1_aud=2 * df.tpa.sum() / max(1, nd + na), f1_aud25=2 * df.tpa25.sum() / max(1, nd + na),
                cnt_err=float(np.median(np.abs(df.n_det - df.n_lab) / df.n_lab.clip(lower=1))),
                cnt_err_pooled=float(np.abs(df.n_det - df.n_lab).sum() / max(1, nl)),
                n_det=int(nd), n_lab=int(nl))

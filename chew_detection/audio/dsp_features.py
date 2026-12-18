"""Step 2: hand-built detection functions (DFs) at 100 Hz from filtered / amplified audio.

For each recording:
  1. amplitude normalisation variants of the raw signal
       raw     : as recorded
       peak    : scaled so |x|_max (99.99th pct) = 1      (classic "normalize")
       rms     : scaled to unit RMS                        (loudness match)
       agc     : divided by a 3 s rolling RMS               (automatic gain control,
                                                             amplifies quiet stretches)
     (raw/peak/rms are a single gain per file, so after a log they differ only by a
      constant -- they matter for absolute thresholds, not for per-file z-scored DFs.)
  2. Butterworth band-pass (4th order, zero-phase) into several bands
  3. envelope per band: log RMS over 32 ms (hop 10 ms) and Teager-Kaiser energy
  4. extra DFs: log-mel spectral flux, whitened multi-band sum

All DFs are saved per recording to features/<rid>_dsp.npz, then dsp_detect.py tunes
peak picking on them.
"""
import os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d
from common import recordings, load, logmel, robust_norm, FEATS, SR, HOP

BANDS = {"b30_150": (30, 150), "b60_250": (60, 250), "b100_400": (100, 400),
         "b250_1k": (250, 1000), "b1k_3k": (1000, 3000), "b2k_4k": (2000, 4000),
         "b3k_8k": (3000, 7900), "b30_8k": (30, 7900)}


def frame_rms(y, win=512):
    e = uniform_filter1d(y.astype(np.float64) ** 2, win)
    n = len(y) // HOP + 1
    return np.sqrt(e[np.minimum(np.arange(n) * HOP, len(y) - 1)] + 1e-14)


def teager(y):
    t = np.empty_like(y); t[1:-1] = y[1:-1] ** 2 - y[:-2] * y[2:]; t[0] = t[-1] = 0
    return np.abs(t)


def one(rid):
    out = os.path.join(FEATS, f"{rid}_dsp.npz")
    if os.path.exists(out):
        return rid
    x, _ = load(rid)
    x = x - x.mean()
    agc_gain = 1.0 / (np.sqrt(uniform_filter1d(x.astype(np.float64) ** 2, 3 * SR)) + 1e-6)
    df = {}
    for name, (lo, hi) in BANDS.items():
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        y = sosfiltfilt(sos, x).astype(np.float32)
        y_peak = y / (np.percentile(np.abs(y), 99.99) + 1e-9)      # normalised to full scale
        df[f"{name}_logrms"] = np.log10(frame_rms(y))               # raw gain
        df[f"{name}_logrms_peak"] = np.log10(frame_rms(y_peak))    # peak-normalised, abs scale
        df[f"{name}_agc"] = np.log10(frame_rms(y * agc_gain))      # AGC-amplified
        df[f"{name}_tkeo"] = np.log10(uniform_filter1d(teager(y.astype(np.float64)), 512)[
            np.minimum(np.arange(len(y) // HOP + 1) * HOP, len(y) - 1)] + 1e-14)
    M = logmel(rid).astype(np.float32)
    n = min(len(M), len(df["b30_8k_logrms"]))
    df = {k: v[:n] for k, v in df.items()}
    Mn = robust_norm(M[:n])
    flux = np.r_[0, np.clip(np.diff(M[:n], axis=0), 0, None).sum(1)]
    df["mel_flux"] = flux
    df["mel_whitened_sum"] = Mn.mean(1)                           # every band equal weight
    df["mel_whitened_low"] = Mn[:, :16].mean(1)
    df["mel_whitened_high"] = Mn[:, 40:].mean(1)
    np.savez(out, **{k: v.astype(np.float32) for k, v in df.items()})
    return rid


if __name__ == "__main__":
    os.makedirs(FEATS, exist_ok=True)
    rids = [r for r, _ in recordings()]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(one, rids):
            print(r, flush=True)

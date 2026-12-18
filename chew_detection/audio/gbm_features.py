"""Frame-level (100 fps) feature matrices for the gradient-boosting chew detector.

Per recording, all features are robust-normalised (median / IQR) within the recording.
Groups:
  base   : 16 pooled log-mel bands + 8 band log-RMS + 8 band AGC + mel_flux + 3 whitened mel
  short  : a subset (16 mel + 6 key DSP signals) sampled at temporal offsets
           OFFSETS (frames, 10 ms) -> local shape of the burst/dip around the frame
  peak   : key signals minus their rolling max over 0.3 / 0.6 s (is this frame a local max?)
  long   : 2 s / 4 s rolling mean+std of 4 coarse mel bands + 8 band log-RMS, and
           envelope periodicity in the chewing range (autocorr lags 0.4-1.0 s over 4 s)
"""
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from common import logmel, robust_norm, FEATS
import os

BANDS = ["b30_150", "b60_250", "b100_400", "b250_1k", "b1k_3k", "b2k_4k", "b3k_8k", "b30_8k"]
OFFSETS = [-15, -9, -6, -4, -2, 0, 3, 8, 15]
KEY = ["b30_150_logrms", "b60_250_logrms", "b1k_3k_logrms", "b3k_8k_logrms",
       "b30_8k_logrms", "mel_flux"]


def shift(x, k):
    """y[t] = x[t+k] with edge padding (x: (T,) or (T,F))."""
    if k == 0:
        return x
    y = np.roll(x, -k, axis=0)
    if k > 0:
        y[-k:] = x[-1]
    else:
        y[:-k] = x[0]
    return y


def periodicity(e, win=400, lags=range(40, 101, 5)):
    """Rolling normalised autocorrelation of a (high-passed) envelope; max over lags + argmax."""
    e = e - uniform_filter1d(e, 50)          # remove < ~2 Hz trend
    den = uniform_filter1d(e * e, win) + 1e-6
    R = np.stack([uniform_filter1d(e * shift(e, -l), win) / den for l in lags], 1)
    return np.stack([R.max(1), np.array(list(lags))[R.argmax(1)] / 100.0, R.mean(1)], 1)


def build(rid, long_ctx=True):
    M = logmel(rid).astype(np.float32)
    T = len(M)
    mel16 = robust_norm(M.reshape(T, 16, 4).mean(2))
    d = np.load(os.path.join(FEATS, f"{rid}_dsp.npz"))
    sig = {}
    for b in BANDS:
        sig[b + "_logrms"] = d[b + "_logrms"]
        sig[b + "_agc"] = d[b + "_agc"]
    for k in ["mel_flux", "mel_whitened_sum", "mel_whitened_low", "mel_whitened_high"]:
        sig[k] = d[k]
    sig = {k: robust_norm(v[:T].astype(np.float32)) for k, v in sig.items()}
    names, cols = [], []
    for i in range(16):
        names.append(f"mel{i}"); cols.append(mel16[:, i])
    for k, v in sig.items():
        names.append(k); cols.append(v)
    # short context
    S = np.concatenate([mel16, np.stack([sig[k] for k in KEY], 1)], 1)
    snames = [f"mel{i}" for i in range(16)] + KEY
    for o in OFFSETS:
        if o == 0:
            continue
        Y = shift(S, o)
        for j, n in enumerate(snames):
            names.append(f"{n}@{o:+d}"); cols.append(Y[:, j])
    # local-peak features
    for k in KEY:
        for w in (30, 60):
            names.append(f"{k}_minus_max{w}")
            cols.append(sig[k] - maximum_filter1d(sig[k], w + 1))
    if long_ctx:
        coarse = mel16.reshape(T, 4, 4).mean(2)
        L = np.concatenate([coarse, np.stack([sig[b + "_logrms"] for b in BANDS], 1)], 1)
        lnames = [f"melc{i}" for i in range(4)] + [b + "_logrms" for b in BANDS]
        for w in (200, 400):
            mu = uniform_filter1d(L, w, axis=0)
            sd = np.sqrt(np.maximum(uniform_filter1d(L * L, w, axis=0) - mu * mu, 0))
            for j, n in enumerate(lnames):
                names += [f"{n}_mean{w}", f"{n}_std{w}"]; cols += [mu[:, j], sd[:, j]]
        for k in ["b30_150_logrms", "b30_8k_logrms", "b1k_3k_logrms"]:
            P = periodicity(sig[k])
            names += [f"{k}_acmax", f"{k}_aclag", f"{k}_acmean"]; cols += list(P.T)
    X = np.stack(cols, 1).astype(np.float32)
    return X, names

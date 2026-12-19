"""Chews from a per-frame FALLBACK jaw/mouth signal with a valid mask (the integration point for any
face-lost fallback: mouth optical flow here, or another model's signal later).
fallback_chews(t, sig, valid, fps): band-passed, opening-positive signal -> per valid run: robust z,
detector-style gates (rhythmicity > rhythm_th in a 2 s window, prominence >= prom_k x 3 s RMS, min gap 0.33 s),
chew = closing trough after each kept peak - 0.08 s. Returns (times, prominence/rms score)."""
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

import common as C

D = C.D


def runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def fallback_chews(t, sig, valid, fps, rhythm_th=D.RHYTHM_TH, prom_k=D.PROM_K):
    T, S = [], []
    for a, b in runs(valid):
        if b - a < int(1.5 * fps):
            continue
        x = np.asarray(sig[a:b], float)
        med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826 + 1e-9
        z = (x - med) / mad
        rms = np.sqrt(np.maximum(uniform_filter1d(z ** 2, max(3, int(D.RMS_WIN_S * fps))), 0))
        rh = D.rhythmicity(z, fps, D.RHYTHM_WIN_S)
        pk, pr = signal.find_peaks(z, distance=max(1, int(D.MIN_GAP_S * fps)), prominence=0)
        ok = (pr["prominences"] >= prom_k * rms[pk]) & (rh[pk] > rhythm_th)
        pk = pk[ok]
        if not len(pk):
            continue
        tr = D.trough_frame(z, pk, fps)
        T.append(t[a + tr] - D.CHEW_SHIFT_S); S.append(rh[pk])
    if not T:
        return np.array([]), np.array([])
    return np.concatenate(T), np.concatenate(S)

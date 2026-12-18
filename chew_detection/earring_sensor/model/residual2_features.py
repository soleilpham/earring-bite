"""New residual2-focused features for chew_count, built to answer a
specific question raised from visualizing residual2 = residual1 -
smooth_residual_envelope(residual1) (fitted_ppg_decomposition.py; originally
food_classification/src/texture_features.py, no longer in the repo): the screenshots this module was written against show
residual2 is mostly "flat lines with fine noise" but visibly erupts into
large excursions exactly around some chew ticks. `smooth_residual_features`
(texture_features.py) already summarizes residual2 with three whole-window
scalars (std/rms/ptp) -- too coarse to capture that "erupts near a few
specific moments, flat elsewhere" structure, since a window with one huge
spike and a window with many small ones can have similar std.

Every feature here is computed ONLY from the window's own raw ppg_ir/
ppg_green/acc arrays -- no ground-truth label (chew_times_ms, eating_label)
is read anywhere in this module. That is a hard requirement, not a style
choice: an earlier version of this scaffold's mega_combo_search.py gated
its H/P/Q heuristics with `if row["eating_label"] == "1"`, and
eating_label turns out to be EXACTLY 1{chew_count > 0} in this dataset (0
mismatches across 70079 rows checked) -- so that gate was directly leaking
the sign of the regression target into a LOSO test evaluation. The whole
point of the burst/envelope features below is to let a model discover "this
window is quiet" from the signal's own flatness, the same information the
oracle gate was smuggling in for free.

Families:
  1. Burst/sub-window structure: split residual2 into fixed sub-windows
     (default 1s), take each sub-window's std/rms -- a per-window PROFILE,
     not one scalar. Summarizing that profile (max, std-of-stds =
     "burstiness", count of sub-windows exceeding a robust multiple of the
     window's own median) is a direct numeric encoding of "erupts here and
     there vs uniformly noisy."
  2. Hilbert envelope-of-envelope: residual2 is already itself an envelope
     residual (see texture_features.py's module docstring, stage 2); taking
     the analytic-signal magnitude of THAT (scipy.signal.hilbert) gives a
     smooth amplitude-vs-time curve whose own peaks correspond to bursts of
     activity, without needing to hand-pick a sub-window size. Peak-count
     and peak-spacing statistics on this envelope are a second, complementary
     way to count discrete "chewing-like" events directly from the signal
     (contrast with mega_combo_search.py's compute_p, which peak-counts
     residual2 itself, oracle-gated -- this is un-gated and one level
     smoother).
  3. Chew-band (1-2 Hz, matching texture_features.py's own mastication-band
     choice) short-time spectral energy: an STFT over residual2, band-summed
     per frame, then summarized (mean/max/std across frames = "spectral
     flux" -- does the chew-band energy fluctuate over the window, which is
     what visually distinguishes a few sharp bursts from steady noise).
  4. Cross-modal timing: lag cross-correlation between the accelerometer
     jerk-magnitude envelope (physical jaw motion) and the residual2
     Hilbert envelope (PPG disturbance) -- tests the physical hypothesis
     that jaw motion mechanically causes the PPG artifact, so the two
     envelopes should be highly correlated at some small lag if chewing is
     really what's driving residual2's bursts.
"""
from __future__ import annotations

import numpy as np

FS_HZ = 50.0


def _safe_std(x):
    return float(np.std(x)) if x.size else 0.0


def subwindow_burst_features(residual2: np.ndarray, fs: float = FS_HZ, sub_s: float = 1.0,
                              prefix: str = "res2_burst") -> dict[str, float]:
    arr = np.asarray(residual2, dtype=float)
    n = arr.size
    keys = ["max_std", "std_of_std", "n_hot_subwindows", "hot_frac", "max_over_median_std", "energy_cv"]
    if n < int(2 * sub_s * fs):
        return {f"{prefix}_{k}": 0.0 for k in keys}

    step = max(1, int(round(sub_s * fs)))
    n_sub = n // step
    stds = np.array([_safe_std(arr[i * step:(i + 1) * step]) for i in range(n_sub)])
    energies = stds ** 2
    med = float(np.median(stds)) if stds.size else 0.0
    max_std = float(stds.max()) if stds.size else 0.0
    std_of_std = float(stds.std()) if stds.size else 0.0
    hot_thresh = 2.0 * med if med > 0 else max_std
    n_hot = int(np.sum(stds > hot_thresh)) if hot_thresh > 0 else 0
    hot_frac = n_hot / n_sub if n_sub else 0.0
    max_over_median = (max_std / med) if med > 1e-9 else 0.0
    energy_cv = float(energies.std() / (energies.mean() + 1e-9))
    return {
        f"{prefix}_max_std": max_std,
        f"{prefix}_std_of_std": std_of_std,
        f"{prefix}_n_hot_subwindows": float(n_hot),
        f"{prefix}_hot_frac": hot_frac,
        f"{prefix}_max_over_median_std": max_over_median,
        f"{prefix}_energy_cv": energy_cv,
    }


def hilbert_envelope_features(residual2: np.ndarray, fs: float = FS_HZ,
                               prefix: str = "res2_env") -> dict[str, float]:
    from scipy.signal import find_peaks, hilbert

    arr = np.asarray(residual2, dtype=float)
    n = arr.size
    keys = ["mean", "std", "max", "ptp", "n_peaks", "peak_rate_hz", "ici_cv", "kurtosis"]
    if n < 16:
        return {f"{prefix}_{k}": 0.0 for k in keys}

    envelope = np.abs(hilbert(arr - arr.mean()))
    mean_env = float(envelope.mean())
    std_env = float(envelope.std())
    max_env = float(envelope.max())
    ptp_env = float(envelope.max() - envelope.min())

    from scipy import stats as sstats
    kurt = float(sstats.kurtosis(envelope)) if std_env > 0 else 0.0

    min_distance = max(1, int(0.3 * fs))
    thresh = mean_env + 0.5 * std_env
    peaks, _ = find_peaks(envelope, distance=min_distance, height=thresh)
    n_peaks = int(len(peaks))
    peak_rate_hz = n_peaks / (n / fs)
    if n_peaks >= 3:
        ici = np.diff(peaks) / fs
        ici_cv = float(ici.std() / (ici.mean() + 1e-9))
    else:
        ici_cv = 0.0

    return {
        f"{prefix}_mean": mean_env, f"{prefix}_std": std_env, f"{prefix}_max": max_env,
        f"{prefix}_ptp": ptp_env, f"{prefix}_n_peaks": float(n_peaks),
        f"{prefix}_peak_rate_hz": peak_rate_hz, f"{prefix}_ici_cv": ici_cv, f"{prefix}_kurtosis": kurt,
    }


def chew_band_stft_features(residual2: np.ndarray, fs: float = FS_HZ, band=(1.0, 2.0),
                             nperseg_s: float = 0.5, prefix: str = "res2_stft") -> dict[str, float]:
    from scipy.signal import stft

    arr = np.asarray(residual2, dtype=float)
    n = arr.size
    keys = ["band_energy_mean", "band_energy_std", "band_energy_max", "flux_mean", "flux_max", "n_frames"]
    nperseg = max(8, int(round(nperseg_s * fs)))
    if n < 2 * nperseg:
        return {f"{prefix}_{k}": 0.0 for k in keys}

    noverlap = nperseg // 2
    f, _t, Zxx = stft(arr, fs=fs, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)
    band_mask = (f >= band[0]) & (f <= band[1])
    if not np.any(band_mask):
        return {f"{prefix}_{k}": 0.0 for k in keys}
    band_energy = (mag[band_mask, :] ** 2).sum(axis=0)  # per-frame
    flux = np.abs(np.diff(band_energy)) if band_energy.size > 1 else np.array([0.0])
    return {
        f"{prefix}_band_energy_mean": float(band_energy.mean()),
        f"{prefix}_band_energy_std": float(band_energy.std()),
        f"{prefix}_band_energy_max": float(band_energy.max()),
        f"{prefix}_flux_mean": float(flux.mean()),
        f"{prefix}_flux_max": float(flux.max()),
        f"{prefix}_n_frames": float(band_energy.size),
    }


def acc_residual2_lag_correlation(jerk_mag: np.ndarray, residual2: np.ndarray, fs: float = FS_HZ,
                                   max_lag_s: float = 1.0, prefix: str = "acc_res2_link") -> dict[str, float]:
    """Cross-correlates the accelerometer jerk-magnitude ENVELOPE (Hilbert,
    physical jaw-motion vigor over time) against residual2's own Hilbert
    envelope, searching +/-max_lag_s. Physical hypothesis: if chewing
    mechanically drives the PPG disturbance, the two envelopes should show
    a peak correlation near zero (or a small, roughly consistent) lag."""
    from scipy.signal import hilbert

    a = np.asarray(jerk_mag, dtype=float)
    b = np.asarray(residual2, dtype=float)
    n = min(a.size, b.size)
    keys = ["max_xcorr", "best_lag_s"]
    if n < 16:
        return {f"{prefix}_{k}": 0.0 for k in keys}
    a, b = a[:n], b[:n]

    env_a = np.abs(hilbert(a - a.mean()))
    env_b = np.abs(hilbert(b - b.mean()))
    sa, sb = env_a.std(), env_b.std()
    if sa < 1e-9 or sb < 1e-9:
        return {f"{prefix}_{k}": 0.0 for k in keys}
    za = (env_a - env_a.mean()) / sa
    zb = (env_b - env_b.mean()) / sb

    max_lag = max(1, int(round(max_lag_s * fs)))
    max_lag = min(max_lag, n - 1)
    best_corr, best_lag = 0.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = za[lag:], zb[:n - lag]
        else:
            x, y = za[:n + lag], zb[-lag:]
        if x.size < 4:
            continue
        c = float(np.mean(x * y))
        if abs(c) > abs(best_corr):
            best_corr, best_lag = c, lag
    return {f"{prefix}_max_xcorr": best_corr, f"{prefix}_best_lag_s": best_lag / fs}


def residual2_shape_features(residual2: np.ndarray, prefix: str = "res2_shape") -> dict[str, float]:
    from scipy import stats as sstats
    arr = np.asarray(residual2, dtype=float)
    keys = ["skew", "kurtosis", "zcr", "mad"]
    if arr.size < 8:
        return {f"{prefix}_{k}": 0.0 for k in keys}
    centered = arr - arr.mean()
    signs = np.sign(centered)
    signs[signs == 0] = 1
    zcr = float(np.sum(np.diff(signs) != 0) / max(len(arr) - 1, 1))
    mad = float(np.mean(np.abs(centered)))
    return {
        f"{prefix}_skew": float(sstats.skew(arr)),
        f"{prefix}_kurtosis": float(sstats.kurtosis(arr)),
        f"{prefix}_zcr": zcr,
        f"{prefix}_mad": mad,
    }


def compute_all_residual2_features(ppg_ir: np.ndarray, ppg_green: np.ndarray,
                                    acc_x: np.ndarray, acc_y: np.ndarray, acc_z: np.ndarray,
                                    fs: float = FS_HZ) -> dict[str, float]:
    """Top-level entry point: computes residual1/residual2 for BOTH PPG
    channels internally (no oracle gating, no target leakage) and returns
    the full flat feature dict for one window."""
    from fitted_ppg_decomposition import remove_dominant_cosine, smooth_residual_envelope

    feats = {}
    jerk_mag = None
    ax, ay, az = np.asarray(acc_x, float), np.asarray(acc_y, float), np.asarray(acc_z, float)
    n_acc = min(ax.size, ay.size, az.size)
    if n_acc > 1:
        jx, jy, jz = np.diff(ax[:n_acc]), np.diff(ay[:n_acc]), np.diff(az[:n_acc])
        jerk_mag = np.sqrt(jx ** 2 + jy ** 2 + jz ** 2)

    for name, ppg in (("ppg_ir", ppg_ir), ("ppg_green", ppg_green)):
        arr = np.asarray(ppg, dtype=float)
        if arr.size < 20:
            feats.update(subwindow_burst_features(np.array([]), prefix=f"{name}_res2_burst"))
            feats.update(hilbert_envelope_features(np.array([]), prefix=f"{name}_res2_env"))
            feats.update(chew_band_stft_features(np.array([]), prefix=f"{name}_res2_stft"))
            feats.update(residual2_shape_features(np.array([]), prefix=f"{name}_res2_shape"))
            feats[f"{name}_acc_res2_link_max_xcorr"] = 0.0
            feats[f"{name}_acc_res2_link_best_lag_s"] = 0.0
            continue

        residual1, f0 = remove_dominant_cosine(arr, fs=fs)
        if np.isnan(f0):
            residual2 = arr - arr.mean()
        else:
            _smoothed, residual2 = smooth_residual_envelope(residual1, fs=fs)

        feats.update(subwindow_burst_features(residual2, fs=fs, prefix=f"{name}_res2_burst"))
        feats.update(hilbert_envelope_features(residual2, fs=fs, prefix=f"{name}_res2_env"))
        feats.update(chew_band_stft_features(residual2, fs=fs, prefix=f"{name}_res2_stft"))
        feats.update(residual2_shape_features(residual2, prefix=f"{name}_res2_shape"))
        if jerk_mag is not None and jerk_mag.size >= 16:
            feats.update(acc_residual2_lag_correlation(jerk_mag, residual2, fs=fs, prefix=f"{name}_acc_res2_link"))
        else:
            feats[f"{name}_acc_res2_link_max_xcorr"] = 0.0
            feats[f"{name}_acc_res2_link_best_lag_s"] = 0.0

    return feats

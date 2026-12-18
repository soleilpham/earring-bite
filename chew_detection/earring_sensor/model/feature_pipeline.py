"""Leak-free, per-window tabular feature extraction for chew_count
regression. Deliberately self-contained (does not import
food_classification, whose extract_features() bundles chew_timing_features
-- computed straight from chew_times_ms, i.e. the label -- alongside the
signal features).

Hard rule enforced throughout this module: nothing here ever reads
`eating_label` or `chew_times_ms`. A prior experiment in this same
scaffold (mega_combo_search.py's compute_h/p/q) gated its heuristic
predictors with `if row["eating_label"] == "1"`, and eating_label turns
out to be EXACTLY 1{chew_count > 0} in this dataset (verified: 0
mismatches across all 70079 8s-window rows) -- so that gate was direct
test-label leakage into a LOSO evaluation, not a legitimate "upstream
eating classifier" proxy. Every feature below must be derivable from a
window's own raw acc_x/y/z, ppg_ir, ppg_green, temperature (+ the
already-computed sp_* columns, which are also pure functions of the raw
signal) alone -- exactly what's available at real inference time for an
unseen participant.

Feature families:
  - signal_stats: generic time+frequency-domain summary (mean/std/skew/
    kurtosis/zcr/jerk/dominant-freq/band-energies/spectral-entropy),
    applied to acc_x/y/z, acc_mag, ppg_ir, ppg_green.
  - mastication_band_features / ppg_deformation_envelope_features /
    velocity / temperature (texture_features.py-style, reimplemented here
    to avoid the food_classification dependency).
  - residual1 (cosine-removed) stats for ppg_ir/green.
  - residual2 (this session's new features -- burst/envelope/STFT/
    cross-modal-lag; residual2_features.py), for ppg_ir/green.
  - Hjorth/spectral-entropy/HVG/cross-channel-link (signal_structure_features.py).
  - the already-baked sp_* columns (signal_structure_features.extract_sp_features).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sstats
from scipy.signal import butter, filtfilt

import residual2_features as R2F
import signal_structure_features as SSF
from fitted_ppg_decomposition import remove_dominant_cosine

FS_HZ = 50.0


def _floats(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split()]) if s and s.strip() else np.array([])


def _butter_filtfilt(x, fs, low=None, high=None, order=4):
    nyq = fs / 2.0
    if low is not None and high is not None:
        b, a = butter(order, [low / nyq, high / nyq], btype="band")
    elif low is not None:
        b, a = butter(order, low / nyq, btype="high")
    elif high is not None:
        b, a = butter(order, high / nyq, btype="low")
    else:
        return x
    padlen = 3 * (max(len(a), len(b)) - 1)
    if len(x) <= padlen:
        return x
    return filtfilt(b, a, x)


def _band_energy(fft_mag, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    return float(np.sum(fft_mag[mask] ** 2))


def signal_stats(arr, prefix, fs=FS_HZ, spectral=True):
    feats = {}
    arr = np.asarray(arr, dtype=float)
    n = arr.size
    keys = ["mean", "std", "min", "max", "ptp", "rms", "skew", "kurtosis", "zcr", "jerk_std", "jerk_rms"]
    if spectral:
        keys += ["dom_freq", "energy_low", "energy_mid", "energy_high", "spec_entropy"]
    if n < 4 or not np.all(np.isfinite(arr)):
        return {f"{prefix}_{k}": 0.0 for k in keys}

    feats[f"{prefix}_mean"] = float(arr.mean())
    feats[f"{prefix}_std"] = float(arr.std())
    feats[f"{prefix}_min"] = float(arr.min())
    feats[f"{prefix}_max"] = float(arr.max())
    feats[f"{prefix}_ptp"] = float(arr.max() - arr.min())
    feats[f"{prefix}_rms"] = float(np.sqrt(np.mean(arr ** 2)))
    feats[f"{prefix}_skew"] = float(sstats.skew(arr))
    feats[f"{prefix}_kurtosis"] = float(sstats.kurtosis(arr))

    centered = arr - arr.mean()
    signs = np.sign(centered)
    signs[signs == 0] = 1
    feats[f"{prefix}_zcr"] = float(np.sum(np.diff(signs) != 0) / max(n - 1, 1))

    d = np.diff(arr)
    feats[f"{prefix}_jerk_std"] = float(d.std()) if d.size else 0.0
    feats[f"{prefix}_jerk_rms"] = float(np.sqrt(np.mean(d ** 2))) if d.size else 0.0

    if spectral:
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        fft_mag = np.abs(np.fft.rfft(centered))
        if freqs.size > 1:
            dom_idx = int(np.argmax(fft_mag[1:])) + 1
            feats[f"{prefix}_dom_freq"] = float(freqs[dom_idx])
            total = float(np.sum(fft_mag ** 2)) + 1e-12
            feats[f"{prefix}_energy_low"] = _band_energy(fft_mag, freqs, 0.5, 4.0) / total
            feats[f"{prefix}_energy_mid"] = _band_energy(fft_mag, freqs, 4.0, 10.0) / total
            feats[f"{prefix}_energy_high"] = _band_energy(fft_mag, freqs, 10.0, fs / 2) / total
            p = fft_mag[1:] ** 2
            p = p / (p.sum() + 1e-12)
            feats[f"{prefix}_spec_entropy"] = float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))
        else:
            for k in ["dom_freq", "energy_low", "energy_mid", "energy_high", "spec_entropy"]:
                feats[f"{prefix}_{k}"] = 0.0
    return feats


def mastication_band_features(acc_mag, fs=FS_HZ, prefix="acc_mag_masticate"):
    arr = np.asarray(acc_mag, dtype=float)
    keys = ["rms", "peak_count", "peak_amp_mean"]
    if arr.size < 20:
        return {f"{prefix}_{k}": 0.0 for k in keys}
    filtered = _butter_filtfilt(arr, fs, low=1.0, high=2.0)
    rms = float(np.sqrt(np.mean(filtered ** 2)))
    thresh = 0.5 * rms
    above = filtered > thresh
    rising_edges = np.where(np.diff(above.astype(int)) == 1)[0]
    n_peaks = int(len(rising_edges))
    peak_amp_mean = float(np.mean(np.abs(filtered[rising_edges]))) if n_peaks else 0.0
    return {f"{prefix}_rms": rms, f"{prefix}_peak_count": float(n_peaks), f"{prefix}_peak_amp_mean": peak_amp_mean}


def ppg_deformation_envelope_features(ppg, fs=FS_HZ, prefix="ppg_deform"):
    arr = np.asarray(ppg, dtype=float)
    keys = ["std", "ptp", "slope"]
    if arr.size < 20:
        return {f"{prefix}_{k}": 0.0 for k in keys}
    envelope = _butter_filtfilt(arr, fs, high=0.5)
    t = np.arange(len(envelope), dtype=float)
    slope = float(np.polyfit(t, envelope, 1)[0]) if len(envelope) > 1 else 0.0
    return {f"{prefix}_std": float(envelope.std()), f"{prefix}_ptp": float(envelope.max() - envelope.min()),
            f"{prefix}_slope": slope}


def velocity_stats(acc_axis, fs=FS_HZ, prefix="vel"):
    arr = np.asarray(acc_axis, dtype=float)
    keys = ["std", "ptp", "rms"]
    if arr.size < 4:
        return {f"{prefix}_{k}": 0.0 for k in keys}
    centered = arr - arr.mean()
    vel = np.cumsum(centered) / fs
    vel = vel - vel.mean()
    return {f"{prefix}_std": float(vel.std()), f"{prefix}_ptp": float(vel.max() - vel.min()),
            f"{prefix}_rms": float(np.sqrt(np.mean(vel ** 2)))}


def temperature_features(temp, prefix="temp"):
    arr = np.asarray(temp, dtype=float)
    keys = ["mean", "std", "delta", "slope"]
    if arr.size < 2:
        return {f"{prefix}_{k}": 0.0 for k in keys}
    t = np.arange(len(arr), dtype=float)
    slope = float(np.polyfit(t, arr, 1)[0])
    return {f"{prefix}_mean": float(arr.mean()), f"{prefix}_std": float(arr.std()),
            f"{prefix}_delta": float(arr[-1] - arr[0]), f"{prefix}_slope": slope}


def ppg_cosine_residual1_features(ppg, fs=FS_HZ, prefix="ppg_res1"):
    residual, f0 = remove_dominant_cosine(ppg, fs=fs)
    keys = ["std", "rms", "ptp", "zcr", "spec_entropy", "removed_freq_hz"]
    residual = np.asarray(residual, dtype=float)
    if residual.size < 20 or np.isnan(f0):
        return {f"{prefix}_{k}": 0.0 for k in keys}
    centered = residual - residual.mean()
    signs = np.sign(centered)
    signs[signs == 0] = 1
    zcr = float(np.sum(np.diff(signs) != 0) / max(len(residual) - 1, 1))
    fft_mag = np.abs(np.fft.rfft(centered))
    p = fft_mag[1:] ** 2
    spec_entropy = 0.0
    if p.sum() > 0:
        p = p / p.sum()
        spec_entropy = float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))
    return {f"{prefix}_std": float(residual.std()), f"{prefix}_rms": float(np.sqrt(np.mean(residual ** 2))),
            f"{prefix}_ptp": float(residual.max() - residual.min()), f"{prefix}_zcr": zcr,
            f"{prefix}_spec_entropy": spec_entropy, f"{prefix}_removed_freq_hz": float(f0)}


def extract_row_features(row: dict, fs: float = FS_HZ) -> dict:
    feats = {}
    ax, ay, az = _floats(row["acc_x"]), _floats(row["acc_y"]), _floats(row["acc_z"])
    ir, green = _floats(row["ppg_ir"]), _floats(row["ppg_green"])
    temp = _floats(row.get("temperature", ""))

    for sig_name, arr in (("acc_x", ax), ("acc_y", ay), ("acc_z", az)):
        feats.update(signal_stats(arr, sig_name, fs=fs))
        feats.update(mastication_band_features(arr, fs=fs, prefix=f"{sig_name}_masticate"))
        feats.update(velocity_stats(arr, fs=fs, prefix=f"vel_{sig_name[-1]}"))

    n = min(ax.size, ay.size, az.size)
    if n > 0:
        mag = np.sqrt(ax[:n] ** 2 + ay[:n] ** 2 + az[:n] ** 2)
        feats.update(signal_stats(mag, "acc_mag", fs=fs))
        feats.update(mastication_band_features(mag, fs=fs))
        jx, jy, jz = np.diff(ax[:n]), np.diff(ay[:n]), np.diff(az[:n])
        jerk_mag = np.sqrt(jx ** 2 + jy ** 2 + jz ** 2) if jx.size else np.array([])
        feats.update(signal_stats(jerk_mag, "jerk_mag", fs=fs, spectral=False))
    else:
        feats.update(signal_stats(np.array([]), "acc_mag", fs=fs))
        feats.update(mastication_band_features(np.array([]), fs=fs))
        feats.update(signal_stats(np.array([]), "jerk_mag", fs=fs, spectral=False))

    for sig_name, arr in (("ppg_ir", ir), ("ppg_green", green)):
        feats.update(signal_stats(arr, sig_name, fs=fs))
        feats.update(ppg_deformation_envelope_features(arr, fs=fs, prefix=f"{sig_name}_deform"))
        feats.update(ppg_cosine_residual1_features(arr, fs=fs, prefix=f"{sig_name}_res1"))

    feats.update(temperature_features(temp))

    feats.update(R2F.compute_all_residual2_features(ir, green, ax, ay, az, fs=fs))
    feats.update(SSF.compute_new_features(ir, green, fs=fs))
    feats.update(SSF.extract_sp_features(row))

    return feats


def extract_row_features_safe(row: dict, fs: float = FS_HZ) -> dict:
    try:
        return extract_row_features(row, fs=fs)
    except Exception:
        return None

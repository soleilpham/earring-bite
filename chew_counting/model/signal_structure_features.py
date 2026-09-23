"""New scalar features for chew_count, grounded in specific signal-
processing/physics/graph-theory concepts NOT yet tried in this scaffold's
existing predictors (H/C/P/E, the two-stage-decomposition heuristics in
heuristic_feature_research.py). Two families:

1. COMPUTED HERE (cheap, O(n) or O(n log n), safe at full-dataset scale):
   - Hjorth parameters (activity/mobility/complexity) -- a 3-number
     "shape" fingerprint from EEG signal processing, directly applicable
     to any time series. activity = variance (signal power). mobility =
     sqrt(var(x') / var(x)) -- proportional to the signal's mean
     frequency (a spectral-moment identity: mobility^2 equals the ratio
     of the 2nd to 0th spectral moment for a stationary process).
     complexity = mobility(x') / mobility(x) -- how much the frequency
     content itself is changing shape-to-shape; complexity=1 for a pure
     sinusoid, grows with irregularity/noisiness. This is literally "how
     do I quantify shape and noise in a few variables": 3 numbers that
     jointly summarize power, dominant rate, and waveform irregularity.
   - Spectral entropy: Shannon entropy of the normalized power spectrum.
     A pure tone -> low entropy (all power in one bin); white noise ->
     high entropy (power spread evenly). Directly quantifies "how noisy"
     a signal is in the frequency domain, independent of Hjorth's
     time-domain complexity.
   - Horizontal Visibility Graph (HVG) degree stats: two samples i<j are
     graph-connected iff every intermediate sample is strictly lower than
     both (an unobstructed horizontal line of sight -- see
     web/graph_network.py for the reference O(n^2) networkx version used
     interactively in the web viewer). This module reimplements degree
     counting with the O(n) amortized monotonic-stack algorithm from the
     HVG literature (each point is pushed/popped from the stack once),
     which is what makes it tractable across a 70k-row dataset. The
     mathematical link between "shape" and "graph" the exercise asked
     for: a signal's HVG degree sequence is a provable function of its
     local extrema structure -- periodic signals produce periodic/
     bounded degree sequences, i.i.d. random signals produce a
     degree distribution with a known (exponential-tailed) universal
     form (Luque et al. 2008/2011) -- so mean/std of the degree sequence
     is a graph-theoretic complexity measure, distinct from (and
     complementary to) the time- and frequency-domain ones above.
   - Cross-channel (ppg_ir vs ppg_green) linking: max cross-correlation
     and mean spectral coherence, physically motivated by the two
     channels sensing the SAME underlying blood-volume pulse through two
     different light wavelengths with different tissue-penetration depth
     (green: shallow, more sensitive to capillary bed / more prone to
     motion artifact from surface tissue deformation like jaw motion;
     infrared: deeper, more dominated by the arterial pulse, relatively
     motion-robust -- both facts are standard in the wearable-PPG motion-
     artifact literature). Under that physical picture, if chewing
     specifically disturbs the green channel more than the IR channel
     (a testable prediction, not assumed), the two channels' short-term
     coupling (coherence/correlation) should measurably drop during
     chewing relative to quiet periods -- a physically motivated way to
     "link" the two channels into one feature instead of treating them
     as independent inputs.

2. PULLED FROM EXISTING BAKED sp_* COLUMNS (see food_classification/src/
   parsing.py, web/sp_helpers.py) -- an older, already-computed signal-
   processing pipeline's output that has never been tested against
   chew_count specifically:
   - sp_prv_metrics: n_peaks, mean_ppi_ms, sdnn_ms, rmssd_ms, hr_bpm --
     classic pulse-rate-variability features (sdnn/rmssd are standard
     heart-rate-variability statistics; hr_bpm is instantaneous heart
     rate). NOTE hr_bpm is exactly the kind of feature likely to be
     near-constant per participant (resting/eating heart rate is a
     stable personal trait) -- flagged and checked for the same
     between-participant-average confound found for f0_hz/period_s.
   - sp_dwt_level_energy: 5 discrete-wavelet-transform level energies --
     a genuine multi-resolution "shape in a few numbers" representation
     that already exists in this dataset.
   - sp_fft_dominant_freq_hz: independently confirms the SAME 0.125Hz
     window-length artifact found in remove_dominant_cosine (this column
     comes from an entirely different, now-retired pipeline -- strong
     corroborating evidence this is a structural property of doing FFT-
     peak search on 8s-window PPG, not a bug in this session's own code).
   - sp_stft_spectral_centroid_hz, sp_vpg, sp_apg: arrays, summarized
     here as mean/std (centroid) or RMS (VPG/APG, the 1st/2nd-derivative
     "velocity"/"acceleration" PPG signals used in clinical pulse-wave
     analysis) since the ML pipeline throughout this scaffold wants one
     scalar per window, not a raw array.
"""
from __future__ import annotations

import numpy as np

PRV_KEYS = ["n_peaks", "mean_ppi_ms", "sdnn_ms", "rmssd_ms", "hr_bpm"]


# ---------------------------------------------------------------------------
# 1. Computed directly from ppg_ir / ppg_green
# ---------------------------------------------------------------------------
def hjorth_params(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return 0.0, 0.0, 0.0
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_x, var_dx, var_ddx = x.var(), dx.var(), ddx.var()
    activity = var_x
    mobility = np.sqrt(var_dx / var_x) if var_x > 0 else 0.0
    mobility_dx = np.sqrt(var_ddx / var_dx) if var_dx > 0 else 0.0
    complexity = mobility_dx / mobility if mobility > 0 else 0.0
    return float(activity), float(mobility), float(complexity)


def spectral_entropy(x: np.ndarray, fs: float = 50.0) -> float:
    x = np.asarray(x, dtype=float)
    if x.size < 4:
        return 0.0
    centered = x - x.mean()
    psd = np.abs(np.fft.rfft(centered)) ** 2
    total = psd.sum()
    if total <= 0:
        return 0.0
    p = psd / total
    p = p[p > 0]
    ent = -np.sum(p * np.log(p))
    return float(ent / np.log(len(p))) if len(p) > 1 else 0.0  # normalized to [0,1]


def hvg_degree_sequence(y: np.ndarray) -> np.ndarray:
    """O(n) amortized monotonic-stack construction of the horizontal
    visibility graph's degree sequence -- see module docstring."""
    y = np.asarray(y, dtype=float)
    n = y.size
    degree = np.zeros(n, dtype=np.int32)
    stack: list[int] = []
    for i in range(n):
        while stack and y[stack[-1]] < y[i]:
            j = stack.pop()
            degree[j] += 1
            degree[i] += 1
        if stack:
            j = stack[-1]
            degree[j] += 1
            degree[i] += 1
        stack.append(i)
    return degree


def hvg_degree_stats(y: np.ndarray) -> tuple[float, float]:
    deg = hvg_degree_sequence(y)
    if deg.size == 0:
        return 0.0, 0.0
    return float(deg.mean()), float(deg.std())


def cross_channel_link(ir: np.ndarray, green: np.ndarray, fs: float = 50.0) -> tuple[float, float]:
    """(xcorr_max, coherence_mean) between the two PPG wavelengths --
    physically motivated, see module docstring."""
    ir = np.asarray(ir, dtype=float)
    green = np.asarray(green, dtype=float)
    n = min(ir.size, green.size)
    if n < 8:
        return 0.0, 0.0
    ir, green = ir[:n], green[:n]
    a = (ir - ir.mean()) / (ir.std() + 1e-9)
    b = (green - green.mean()) / (green.std() + 1e-9)
    xcorr_max = float(np.max(np.abs(np.correlate(a, b, mode="full"))) / n)

    from scipy.signal import coherence as scipy_coherence
    nperseg = min(64, n)
    if nperseg < 8:
        coherence_mean = 0.0
    else:
        _, cxy = scipy_coherence(a, b, fs=fs, nperseg=nperseg)
        coherence_mean = float(np.mean(cxy))
    return xcorr_max, coherence_mean


def compute_new_features(ir: np.ndarray, green: np.ndarray, fs: float = 50.0) -> dict[str, float]:
    out = {}
    for name, arr in (("ppg_ir", ir), ("ppg_green", green)):
        act, mob, comp = hjorth_params(arr)
        out[f"{name}_hjorth_activity"] = act
        out[f"{name}_hjorth_mobility"] = mob
        out[f"{name}_hjorth_complexity"] = comp
        out[f"{name}_spectral_entropy"] = spectral_entropy(arr, fs=fs)
        deg_mean, deg_std = hvg_degree_stats(arr)
        out[f"{name}_hvg_degree_mean"] = deg_mean
        out[f"{name}_hvg_degree_std"] = deg_std
    xcorr_max, coherence_mean = cross_channel_link(ir, green, fs=fs)
    out["ir_green_xcorr_max"] = xcorr_max
    out["ir_green_coherence_mean"] = coherence_mean
    return out


# ---------------------------------------------------------------------------
# 2. Pulled from existing baked sp_* columns
# ---------------------------------------------------------------------------
def _parse_array(cell) -> np.ndarray:
    if not cell or not cell.strip():
        return np.array([], dtype=float)
    return np.fromstring(cell, sep=" ", dtype=float)


def _parse_prv(cell) -> dict[str, float]:
    out = {k: np.nan for k in PRV_KEYS}
    if not cell:
        return out
    for part in cell.strip().split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        if k in out:
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def extract_sp_features(row: dict) -> dict[str, float]:
    out = {}
    prv = _parse_prv(row.get("sp_prv_metrics", ""))
    for k in PRV_KEYS:
        v = prv[k]
        out[f"sp_prv_{k}"] = 0.0 if (v is None or np.isnan(v)) else float(v)

    dwt = _parse_array(row.get("sp_dwt_level_energy", ""))
    for i in range(5):
        out[f"sp_dwt_level{i}_energy"] = float(dwt[i]) if i < dwt.size else 0.0

    fft_freq = row.get("sp_fft_dominant_freq_hz", "")
    try:
        out["sp_fft_dominant_freq_hz"] = float(fft_freq)
    except (TypeError, ValueError):
        out["sp_fft_dominant_freq_hz"] = 0.0

    centroid = _parse_array(row.get("sp_stft_spectral_centroid_hz", ""))
    out["sp_stft_centroid_mean"] = float(centroid.mean()) if centroid.size else 0.0
    out["sp_stft_centroid_std"] = float(centroid.std()) if centroid.size else 0.0

    vpg = _parse_array(row.get("sp_vpg", ""))
    apg = _parse_array(row.get("sp_apg", ""))
    out["sp_vpg_rms"] = float(np.sqrt((vpg ** 2).mean())) if vpg.size else 0.0
    out["sp_apg_rms"] = float(np.sqrt((apg ** 2).mean())) if apg.size else 0.0
    return out

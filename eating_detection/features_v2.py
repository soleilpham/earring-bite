"""Feature blocks for the regenerated windows, for one earring or two.

Four blocks, each switched on only when the channels it needs are present:

  per-channel   the released \\num{36} statistics, computed for whatever channels
                the file holds -- so the same code serves the 20-channel
                both-earring build and the 10-channel right-only build
  abs power     band power on the UNNORMALISED window. The released band features
                divide by total power and the spectrogram is z-scored per window,
                so "how much energy sits at 0.5-2 Hz" is inexpressible in them
  coherence     magnitude-squared coherence between each accelerometer axis and
                each PPG channel of the SAME ear, in the chew band. This is the
                block aimed at the false-alarm tail: chewing deforms the ear, so
                jaw motion and the PPG modulate together at the same rate, while
                walking or head motion produces accelerometer energy with no
                coherent PPG response. It is eating-specific by construction and
                needs no daily-wear data to define
  cross-ear     the released lr block, only when both earrings are present

Nothing here is fitted, so no quantity can carry information across a fold.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import coherence, spectrogram as _spec

from eon import features as F, signals as D

BANDS = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0),
         (3.0, 5.0), (5.0, 8.0), (8.0, D.FREQ_MAX)]
CHEW = (0.8, 3.0)


def stft_params(T):
    """The released geometry is a 128-sample (2.56 s) segment, which does not fit
    in a 2 s window. Short spans fall back to the longest power-of-two segment the
    window holds, so the frequency grid coarsens with the window instead of the
    call failing -- 0.39 Hz bins at 8 s and above, 0.78 Hz at 2 s."""
    nper = min(D.NPERSEG, 1 << int(np.floor(np.log2(T))))
    return nper, max(1, min(D.HOP, nper // 4))


def per_channel(raw, names):
    """The released statistics, vectorised over an arbitrary channel count."""
    x = raw.astype(np.float64)
    x = x - x.mean(-1, keepdims=True)
    d = np.diff(x, axis=-1)
    q = np.percentile(x, [10, 25, 75, 90], axis=-1)
    sd = x.std(-1) + 1e-12
    nper, hop = stft_params(raw.shape[-1])
    mu = raw.mean(-1, keepdims=True); s2 = raw.std(-1, keepdims=True) + 1e-6
    _, _, sxx = _spec((raw - mu) / s2, fs=D.FS, nperseg=nper,
                      noverlap=nper - hop, mode="magnitude", axis=-1)
    f0 = np.fft.rfftfreq(nper, d=1 / D.FS); keep = f0 <= D.FREQ_MAX
    spec = np.log1p(sxx[:, :, keep, :]); freqs = f0[keep]
    p = spec.astype(np.float64).mean(axis=-1)
    out, lab = [], []
    def add(a, n): out.append(a); lab.append(n)
    add(sd, "std"); add(x.min(-1), "min"); add(x.max(-1), "max")
    add(x.max(-1) - x.min(-1), "range"); add(np.median(x, -1), "median")
    add(q[1], "q25"); add(q[2], "q75"); add(q[2] - q[1], "iqr")
    add(q[0], "q10"); add(q[3], "q90")
    add(np.sqrt((x ** 2).mean(-1)), "rms"); add(np.abs(x).mean(-1), "mad")
    add(np.abs(d).mean(-1), "mean_abs_diff")
    add((np.diff(np.signbit(x), axis=-1) != 0).mean(-1), "zcr")
    add((np.diff(np.signbit(d), axis=-1) != 0).mean(-1), "d_zcr")
    add(((x / sd[..., None]) ** 3).mean(-1), "skew")
    add(((x / sd[..., None]) ** 4).mean(-1), "kurtosis")
    for arr, n in zip(F.hjorth(x), ("hjorth_mobility", "hjorth_complexity")):
        add(arr, n)
    for arr, n in zip(F.autocorr_features(x),
                      ("acf_peak", "acf_lag_s", "acf_prominence", "acf_mean")):
        add(arr, n)
    total = p.sum(-1) + 1e-9
    cent = (p * freqs).sum(-1) / total
    add(cent, "spec_centroid")
    add(np.sqrt((p * (freqs - cent[..., None]) ** 2).sum(-1) / total), "spec_bandwidth")
    add(freqs[p.argmax(-1)], "peak_freq"); add(p.max(-1), "peak_power")
    pn = p / total[..., None]
    add(-(pn * np.log(pn + 1e-12)).sum(-1), "spec_entropy")
    for lo, hi in BANDS:
        add(p[..., (freqs >= lo) & (freqs < hi)].sum(-1) / total, f"band_{lo}_{hi}")
    cols = np.stack(out, axis=-1)                      # (n, C, S)
    names_out = [f"{c}__{s}" for c in names for s in lab]
    return cols.reshape(len(raw), -1).astype(np.float32), names_out


def abs_power(raw, names):
    nper, hop = stft_params(raw.shape[-1])
    x = raw - raw.mean(axis=-1, keepdims=True)
    _, _, sxx = _spec(x, fs=D.FS, nperseg=nper, noverlap=nper - hop,
                      mode="magnitude", axis=-1)
    f = np.fft.rfftfreq(nper, d=1 / D.FS); keep = f <= D.FREQ_MAX
    p = sxx[:, :, keep, :].mean(axis=-1); f = f[keep]
    out, lab = [], []
    for ci, ch in enumerate(names):
        for lo, hi in BANDS:
            out.append(np.log1p(p[:, ci, (f >= lo) & (f < hi)].sum(-1)))
            lab.append(f"{ch}__abs_band_{lo}_{hi}")
        out.append(np.log1p(p[:, ci].sum(-1))); lab.append(f"{ch}__abs_total")
        out.append(np.log1p(p[:, ci].max(-1))); lab.append(f"{ch}__abs_peak")
    return np.stack(out, axis=1).astype(np.float32), lab


def coherence_block(raw, names, nperseg=128):
    """Chew-band coupling between jaw motion and the PPG of the same ear.

    Chewing deforms the ear, so the accelerometer and the PPG should modulate
    together at the chew rate; motion that merely resembles chewing has no reason
    to drag the PPG with it. Reported as the mean and the max coherence in the
    band, plus the frequency of the maximum.
    """
    idx = {n: i for i, n in enumerate(names)}
    pairs = []
    for ear in ("R", "L"):
        accs = [f"{ear}_acc_{ax}" for ax in ("x", "y", "z")]
        ppgs = [f"{ear}_ppg_ir", f"{ear}_ppg_green",
                f"{ear}_ppg_ir_no_wander", f"{ear}_ppg_green_no_wander"]
        for a in accs:
            for p_ in ppgs:
                if a in idx and p_ in idx:
                    pairs.append((a, p_))
    if not pairs:
        return np.zeros((len(raw), 0), np.float32), []
    out, lab = [], []
    for a, p_ in pairs:
        f, c = coherence(raw[:, idx[a]], raw[:, idx[p_]], fs=D.FS,
                         nperseg=stft_params(raw.shape[-1])[0], axis=-1)
        band = (f >= CHEW[0]) & (f < CHEW[1])
        cb = c[:, band]
        out += [cb.mean(-1), cb.max(-1), f[band][cb.argmax(-1)]]
        lab += [f"coh_{a}_{p_}__mean", f"coh_{a}_{p_}__max", f"coh_{a}_{p_}__peak_hz"]
    return np.stack(out, axis=1).astype(np.float32), lab


# ── blocks added from the literature review ────────────────────────────────
def bilateral_block(rawL, rawR, base_names, nperseg=None):
    """What the two earrings disagree about.

    Chewing is unilateral -- people have a dominant chewing side -- so the two
    ears see unequal, phase-offset chew-band signals. Whole-head motion
    (walking, nodding, riding in a car) translates both earrings nearly in phase
    with matched amplitude. Asymmetry is therefore one of the few chewing-specific
    discriminators that survives the fact that chew rate ENTRAINS to step rate
    (Hamanaka 2020: a 2:1 chew:step lock), which makes frequency-domain
    separation of chewing from gait impossible in principle when they co-occur.

    Defined only when both earrings recorded the window; the caller supplies a
    presence flag so one model can serve both cases.
    """
    nper = stft_params(rawL.shape[-1])[0]
    out, lab = [], []
    for ci, ch in enumerate(base_names):
        a = rawL[:, ci] - rawL[:, ci].mean(-1, keepdims=True)
        b = rawR[:, ci] - rawR[:, ci].mean(-1, keepdims=True)
        ea, eb = np.abs(a).mean(-1) + 1e-9, np.abs(b).mean(-1) + 1e-9
        out += [np.log(ea / eb), np.abs(np.log(ea / eb))]
        lab += [f"bil_{ch}__log_ratio", f"bil_{ch}__abs_log_ratio"]
        # normalised cross-correlation: peak height and its lag
        sa = a / (a.std(-1, keepdims=True) + 1e-9)
        sb = b / (b.std(-1, keepdims=True) + 1e-9)
        n = a.shape[-1]
        lags = min(int(0.5 * D.FS), n - 1)          # +/-0.5 s covers a chew cycle
        cc = np.stack([(sa[:, max(0, l):n + min(0, l)] *
                        sb[:, max(0, -l):n + min(0, -l)]).mean(-1)
                       for l in range(-lags, lags + 1)], axis=1)
        out += [cc.max(-1), (np.argmax(cc, -1) - lags) / D.FS, cc[:, lags]]
        lab += [f"bil_{ch}__xcorr_max", f"bil_{ch}__xcorr_lag_s", f"bil_{ch}__xcorr_0"]
        f, c = coherence(a, b, fs=D.FS, nperseg=nper, axis=-1)
        band = (f >= CHEW[0]) & (f < CHEW[1])
        out += [c[:, band].mean(-1)]
        lab += [f"bil_{ch}__coh_chew"]
    return np.stack(out, axis=1).astype(np.float32), lab


def rhythmicity_block(raw, names):
    """Chewing is quasi-periodic; gait is metronomic.

    Stride-time coefficient of variation is under 3% in healthy adults, while
    masticatory cycle duration is markedly more variable and comes in runs of
    5-15 cycles punctuated by swallows. Band power cannot express that difference
    because both processes put their energy in the same 1-2 Hz bin, so this
    measures the INTERVAL sequence instead of the spectrum: how many peaks, how
    regular their spacing, and how long the longest near-periodic run is.
    """
    from scipy.signal import find_peaks
    out, lab = [], []
    for ci, ch in enumerate(names):
        x = raw[:, ci] - raw[:, ci].mean(-1, keepdims=True)
        sd = x.std(-1) + 1e-9
        n_pk, cv, run, med = [], [], [], []
        for i in range(len(x)):
            pk, _ = find_peaks(x[i] / sd[i], prominence=0.5,
                               distance=max(1, int(0.3 * D.FS)))
            d = np.diff(pk) / D.FS
            n_pk.append(len(pk))
            if len(d) >= 2:
                cv.append(float(d.std() / (d.mean() + 1e-9)))
                med.append(float(np.median(d)))
                ok = np.abs(d - np.median(d)) < 0.25 * np.median(d)
                best = cur = 0
                for v in ok:
                    cur = cur + 1 if v else 0
                    best = max(best, cur)
                run.append(best)
            else:
                cv.append(0.0); med.append(0.0); run.append(0)
        out += [np.array(n_pk, np.float32), np.array(cv, np.float32),
                np.array(run, np.float32), np.array(med, np.float32)]
        lab += [f"{ch}__n_peaks", f"{ch}__interval_cv",
                f"{ch}__periodic_run", f"{ch}__median_interval_s"]
    return np.stack(out, axis=1).astype(np.float32), lab


def ppg_quality_block(raw, names):
    """Perfusion index and spectral shape on the PPG channels.

    The perfusion mechanism the literature attributes to chewing (masseter and
    temporalis blood volume rising through a bout) lives in the BASELINE WANDER,
    which `no_wander` removes -- so the raw channel's AC/DC ratio carries
    something its filtered copies cannot. Spectral kurtosis and skewness are
    reported to be what distinguishes chewing from confounding activities.
    """
    from scipy.stats import kurtosis, skew
    out, lab = [], []
    for ci, ch in enumerate(names):
        if "ppg" not in ch:
            continue
        x = raw[:, ci]
        # Perfusion index is AC/DC and is only defined where there IS a DC: the
        # `no_wander` and `no_heartbeat_and_wander` derivatives have had the
        # baseline removed by construction, so their mean is ~0 and the ratio
        # explodes. That baseline is also precisely where the literature puts the
        # chewing perfusion effect (masseter/temporalis blood volume rising
        # through a bout), so the raw channel is the only one that can carry it.
        if "no_wander" not in ch and "no_heartbeat" not in ch:
            dc = np.abs(x.mean(-1)) + 1e-9
            ac = x.max(-1) - x.min(-1)
            out += [ac / dc, np.log1p(dc)]
            lab += [f"{ch}__perfusion_index", f"{ch}__log_dc"]
        nper, hop = stft_params(x.shape[-1])
        xm = x - x.mean(-1, keepdims=True)
        _, _, sxx = _spec(xm, fs=D.FS, nperseg=nper, noverlap=nper - hop,
                          mode="magnitude", axis=-1)
        f = np.fft.rfftfreq(nper, d=1 / D.FS)
        p = sxx[:, f <= D.FREQ_MAX, :].mean(-1)
        # a near-constant spectrum makes both moments diverge; report 0 there,
        # which is what "no shape" should mean rather than 1e38
        flat = p.std(-1) < 1e-12
        k, sk = kurtosis(p, axis=-1), skew(p, axis=-1)
        out += [np.where(flat, 0.0, k), np.where(flat, 0.0, sk)]
        lab += [f"{ch}__spec_kurtosis", f"{ch}__spec_skew"]
    if not out:
        return np.zeros((len(raw), 0), np.float32), []
    return np.stack(out, axis=1).astype(np.float32), lab

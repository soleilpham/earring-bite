"""WHAT a 2-D image is built from: one chew, a run of chews, or the whole span.

THE OBSERVATION THIS IMPLEMENTS. The signal's character changes as chews
accumulate -- the pattern a whole mouthful makes is not the pattern of any one
chew in it, and the two are not even the same kind of picture. A 250 ms chew
window is 12 samples at 50 Hz: a Gramian field of it is a 12x12 surface and a
spectrogram of it is meaningless (12 samples cannot resolve a spectrum). A
whole burst is 20-40 seconds: a spectrogram of THAT is a real time-frequency
picture, and a Gramian field of it is a self-similarity map of the entire
mouthful.

So "which representation" and "over what extent" are not independent choices,
and this module makes the extent an explicit axis:

    scale=chew      one image per chew, from its own micro-window
                    T' = n_chews, S = seg_samples(seg_ms)        [UNCHANGED]

    scale=window    one image per run of `scale_chews` chews, built from the
                    CONTIGUOUS signal spanning that run
                    T' = ceil(n_chews / scale_chews), S = span_samples

    scale=span      ONE image for the whole block, first chew to last chew
                    T' = 1, S = span_samples

`scale=chew` delegates to `data2.build_views` unchanged and is byte-identical
to it, so turning this module on with its default changes nothing.

THE RESAMPLING DECISION, which is the whole difficulty. Spans have wildly
different real durations (a 2-chew group spans ~1.4 s, a 32-chew burst ~25 s)
and a CNN needs a fixed input width. Two honest options, both provided:

    stretch   resample the span to `span_samples`. Every image is then in
              CHEW-RELATIVE time, and a fast chewer's image is directly
              comparable to a slow one's -- but the absolute rate is GONE from
              the image. It is not gone from the model: `dt` carries the span's
              real duration, so rhythm reaches the sequence model by the same
              route it always did.

    crop      take `span_samples` real samples from the span (centred), padding
              short spans. Absolute time survives, but a long burst is
              truncated and only its middle is seen.

`stretch` is the default because the food, not the chewing rate, is the target
and chewing rate is strongly person-specific -- but the choice is recorded in
the ledger and `search.py` sweeps it, because "chewing rate IS the food signal"
is a live hypothesis this dataset cannot rule out.
"""
from __future__ import annotations

import numpy as np

import data2 as D
from fp import config as C

SCALES = ("chew", "window", "span")
RESAMPLE_MODES = ("stretch", "crop")

DEFAULT_SPAN_SAMPLES = 128
DEFAULT_PAD_MS = 250.0


def _resample_stretch(x: np.ndarray, n: int) -> np.ndarray:
    """(C, T) -> (C, n) by linear interpolation onto a normalised time axis.

    Linear rather than cubic: `Rep2DFront._resample` uses bicubic to
    INTERPOLATE UP a 12-sample window, where smoothness is the point. Here the
    common case is DOWN-sampling a 1200-sample span to 128, and cubic
    overshoots at the sharp chew impacts that are the signal.
    """
    c, t = x.shape
    if t == n:
        return x.astype(np.float32)
    if t < 2:
        return np.repeat(x.astype(np.float32), n, axis=1)[:, :n]
    src = np.linspace(0.0, 1.0, t)
    dst = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(dst, src, x[i]) for i in range(c)]).astype(np.float32)


def _resample_crop(x: np.ndarray, n: int) -> np.ndarray:
    """Centre crop / zero-pad to exactly `n` samples, preserving real time."""
    c, t = x.shape
    out = np.zeros((c, n), dtype=np.float32)
    if t >= n:
        lo = (t - n) // 2
        out[:] = x[:, lo:lo + n]
    else:
        lo = (n - t) // 2
        out[:, lo:lo + t] = x
    return out


def _span(feats: np.ndarray, t_lo_ms: float, t_hi_ms: float, pad_ms: float,
          n: int, mode: str) -> np.ndarray:
    """The contiguous signal between two chew times, as a fixed-width window."""
    lo = int(round((t_lo_ms - pad_ms) / 1000.0 * C.FS))
    hi = int(round((t_hi_ms + pad_ms) / 1000.0 * C.FS))
    lo = max(0, min(lo, feats.shape[1] - 1))
    hi = max(lo + 1, min(hi, feats.shape[1]))
    seg = feats[:, lo:hi]
    return _resample_stretch(seg, n) if mode == "stretch" else _resample_crop(seg, n)


def token_count(n_chews: int, scale: str, scale_chews: int) -> int:
    """How many tokens a block of `n_chews` chews produces at this scale.

    Exposed because the model's sequence length, the padding mask and the
    per-chew loss all have to agree with it, and because `search.py` prints it
    when budgeting a configuration.
    """
    if scale == "chew":
        return int(n_chews)
    if scale == "span":
        return 1
    if scale == "window":
        return max(1, -(-int(n_chews) // max(1, int(scale_chews))))
    raise ValueError(f"unknown scale {scale!r}; have {SCALES}")


def build_scaled_views(blocks, samples: list[dict], feature_names: list[str],
                       n_chews: int, seg_ms_list, cache=None,
                       scale: str = "chew", scale_chews: int = 4,
                       span_samples: int = DEFAULT_SPAN_SAMPLES,
                       resample: str = "stretch", pad_ms: float = DEFAULT_PAD_MS):
    """-> (views, valid, dt), the same contract `data2.build_views` returns.

      views : list of (N, T', C, S), one per entry in `seg_ms_list`
      valid : (N, T') bool
      dt    : (N, T') float32, ms since the previous TOKEN

    At `scale=chew` this is `data2.build_views` verbatim. At the other two
    scales `seg_ms_list` no longer means anything -- the window is defined by
    chew boundaries, not by a fixed duration -- so it is collapsed to a single
    view and the caller is expected to have recorded `span_samples` instead.
    That collapse is deliberate and loud rather than silent: a multi-resolution
    run at `scale=span` would otherwise produce three IDENTICAL views and
    report a fusion result that is really one branch measured three times.
    """
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}; have {SCALES}")
    if scale == "chew":
        return D.build_views(blocks, samples, feature_names, n_chews, seg_ms_list, cache)
    if resample not in RESAMPLE_MODES:
        raise ValueError(f"unknown resample mode {resample!r}; have {RESAMPLE_MODES}")
    cache = cache or D.FeatureCache(blocks)

    T = token_count(n_chews, scale, scale_chews)
    N, Cn, S = len(samples), len(feature_names), int(span_samples)
    view = np.zeros((N, T, Cn, S), dtype=np.float32)
    valid = np.zeros((N, T), dtype=bool)
    dt = np.zeros((N, T), dtype=np.float32)

    for r, smp in enumerate(samples):
        feats = cache.get(smp["block"], feature_names)
        ct = np.asarray(smp["chew_times"], dtype=np.float64)
        if len(ct) == 0:
            continue
        if scale == "span":
            groups = [(0, len(ct))]
        else:
            k = max(1, int(scale_chews))
            groups = [(a, min(a + k, len(ct))) for a in range(0, len(ct), k)]
        prev_t0 = None
        for gi, (a, b) in enumerate(groups[:T]):
            if b <= a:
                continue
            valid[r, gi] = True
            # dt is the gap between TOKEN starts, which at scale=chew is the
            # inter-chew interval and at the others is the inter-group
            # interval -- the same quantity one level up, so the learned dt
            # embedding keeps meaning "how fast is this going".
            dt[r, gi] = 0.0 if prev_t0 is None else float(ct[a] - prev_t0)
            prev_t0 = float(ct[a])
            view[r, gi] = _span(feats, float(ct[a]), float(ct[b - 1]),
                                pad_ms, S, resample)
    return [view], valid, dt


def describe(scale: str, scale_chews: int, span_samples: int, resample: str,
             n_chews: int) -> str:
    if scale == "chew":
        return f"scale=chew: {n_chews} tokens, one per chew (the historical path)"
    T = token_count(n_chews, scale, scale_chews)
    what = ("the whole block, first chew to last" if scale == "span"
            else f"runs of {scale_chews} chews")
    return (f"scale={scale}: {T} token(s) per block over {what}; each token is "
            f"{span_samples} samples, {resample}-resampled from its real span")

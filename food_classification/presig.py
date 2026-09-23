"""1-D signal operations applied BEFORE the 2-D encoding.

The 2-D fronts (`encoders.Rep2DFront`, `encoders.SpecFront`) turn a 1-D window
into an image. What that image says depends entirely on what the 1-D window
carries, and every representation in this package is invariant to *some* of it:

  * `gaf` and `rp` are invariant to a per-window affine map (min-max scaling is
    the first step of both), so an amplitude change is literally not encodable.
  * `mtf` quantises into 8 bins, so it is invariant to any monotone map.

That means the ONLY way to make amplitude, trend or derivative structure
visible to those fronts is to change the 1-D signal before they see it. That is
what this module is: a small, composable set of maps

    (N, T, C, S) -> (N, T, C, S')

applied to the built views, per (row, token, channel) window, in the order the
caller names them.

WHY NUMPY AND NOT A TORCH LAYER. These are deterministic and input-independent
of the label, so they belong outside the training loop -- applied once per fold
when the views are built, not once per minibatch. The cost is that they cannot
be learned, which is the point: this stage exists to test which fixed
transforms expose food structure, so a learned one would answer a different
question.

WHERE THEY SIT relative to normalisation: BEFORE it. `data2.normalize_views`
z-scores per channel across the whole split, and several ops here (`diff`,
`detrend`, `hilbert_env`) change a channel's scale by orders of magnitude.
Running them after normalisation would leave the model with wildly
different per-channel variances; running them before means the normaliser sees
what the model will actually be fed. `train2.run_fold` calls `apply_ops` right
after `build_views` for exactly that reason.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# The primitives. Every one takes and returns (..., S) and operates on the last
# axis only, so they compose regardless of how many leading axes there are.
# ---------------------------------------------------------------------------


def _last(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def op_identity(x):
    return _last(x)


def op_demean(x):
    x = _last(x)
    return x - x.mean(axis=-1, keepdims=True)


def op_standardize(x):
    """Per-window z-score. Distinct from `data2.normalize_views`, which uses ONE
    statistic per channel for the whole split: this removes each window's own
    level and gain, which is what makes two chews of different absolute
    perfusion comparable."""
    x = _last(x)
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-6)


def op_minmax(x):
    x = _last(x)
    lo = x.min(axis=-1, keepdims=True); hi = x.max(axis=-1, keepdims=True)
    return (x - lo) / (hi - lo + 1e-6)


def op_detrend(x):
    """Remove the best-fit line, not just the mean. A 250 ms PPG window sits on
    the slope of the cardiac cycle; that slope is a function of where in the
    heartbeat the chew landed, which is nuisance.

    A least-squares LINE has two parameters, and both must be removed:

        x_hat = mean(x) + beta * t,   beta = sum(x*t) / sum(t*t)

    The first version of this subtracted `beta * t` and NOT `mean(x)`, so it
    removed the slope and left the intercept standing. On an exact ramp 7..76
    that left a residual of 41.5 -- the mean -- i.e. 55% of the signal, while
    still being named `detrend` and still producing perfectly plausible output.
    It was invisible downstream because GAF, MTF and RP are all invariant to an
    additive offset, and because `diff`, `envelope` and `cwt` each demean
    internally; only `--pre-ops detrend` feeding `--front cnn` or `stft` would
    have carried the error into a model. Verified against
    `scipy.signal.detrend(type='linear')` in test_math.py section 2.
    """
    x = _last(x)
    s = x.shape[-1]
    t = np.arange(s, dtype=np.float64)
    t = t - t.mean()
    tt = float((t * t).sum())
    if tt <= 0.0:                       # a 1-sample window has no slope to fit
        return (x - x.mean(axis=-1, keepdims=True)).astype(np.float32)
    beta = (x * t).sum(axis=-1, keepdims=True) / tt
    return (x - x.mean(axis=-1, keepdims=True) - beta * t).astype(np.float32)


def op_diff(x):
    """First difference, length preserved by repeating the first value. Turns a
    level-carrying channel into a rate-carrying one -- the same relationship
    `jerk_*` has to `acc_*`, but available on any channel."""
    x = _last(x)
    d = np.diff(x, axis=-1)
    return np.concatenate([d[..., :1], d], axis=-1)


def op_diff2(x):
    return op_diff(op_diff(x))


def op_cumsum(x):
    """Integrate a demeaned window. The inverse move to `diff`: it makes a
    rate-carrying channel carry displacement."""
    x = op_demean(x)
    return np.cumsum(x, axis=-1).astype(np.float32)


def op_abs(x):
    return np.abs(_last(x))


def op_square(x):
    x = _last(x)
    return (x * x).astype(np.float32)


def op_log1p(x):
    """Signed log compression. Keeps polarity, squashes the tail that a single
    motion spike would otherwise dominate."""
    x = _last(x)
    return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)


def op_rank(x):
    """Map each window onto its own within-window quantiles, in [0, 1]. Kills
    every monotone distortion, which is the strongest normalisation available
    and also the most destructive -- it is here so "is anything left after
    removing all amplitude information" is answerable."""
    x = _last(x)
    order = np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float32)
    return order / max(1.0, x.shape[-1] - 1.0)


def _hann(n: int) -> np.ndarray:
    return np.hanning(max(3, n)).astype(np.float32)


def op_smooth(x, k: int = 3):
    """Hann-weighted moving average, edges handled by reflection so the window
    keeps its length and does not develop artificial ramps at the ends."""
    x = _last(x)
    w = _hann(k); w = w / w.sum()
    pad = len(w) // 2
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode="reflect")
    out = np.apply_along_axis(lambda v: np.convolve(v, w, mode="valid"), -1, xp)
    return out[..., :x.shape[-1]].astype(np.float32)


def op_highpass(x, k: int = 5):
    """x minus its own smoothed self. A crude but honest high-pass whose cutoff
    is set by the smoothing width, which is all a 12-sample window can support:
    a proper IIR filter needs more samples than the window has to reach its
    passband."""
    return (_last(x) - op_smooth(x, k)).astype(np.float32)


def op_envelope(x):
    """Analytic-signal magnitude via FFT. On a short window this is the
    instantaneous amplitude of whatever oscillation is present, with the
    carrier phase removed -- so two chews with the same force but different
    cardiac phase look alike."""
    x = op_demean(x)
    s = x.shape[-1]
    X = np.fft.fft(x, axis=-1)
    h = np.zeros(s, dtype=np.float32)
    if s % 2 == 0:
        h[0] = h[s // 2] = 1.0; h[1:s // 2] = 2.0
    else:
        h[0] = 1.0; h[1:(s + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(X * h, axis=-1)).astype(np.float32)


def op_reverse(x):
    """Time reversal. Not a normalisation -- a CONTROL. Every (time, time)
    representation here is symmetric under it in some way, and a run that scores
    the same reversed as forward has learned nothing directional."""
    return _last(x)[..., ::-1].copy()


OPS = {
    "identity": op_identity,
    "demean": op_demean,
    "standardize": op_standardize,
    "minmax": op_minmax,
    "detrend": op_detrend,
    "diff": op_diff,
    "diff2": op_diff2,
    "cumsum": op_cumsum,
    "abs": op_abs,
    "square": op_square,
    "log1p": op_log1p,
    "rank": op_rank,
    "smooth": op_smooth,
    "highpass": op_highpass,
    "envelope": op_envelope,
    "reverse": op_reverse,
}

#: Ops that throw away polarity. Stacking two of these is usually pointless and
#: `parse` warns rather than refuses, because "pointless" is a judgement the
#: search is allowed to test.
_LOSSY = {"abs", "square", "rank", "minmax", "envelope"}


def parse(spec: str | None) -> tuple[str, ...]:
    """`"detrend,diff"` -> `("detrend", "diff")`. `None`/`""`/`"none"` -> `()`.

    The empty tuple is the historical behaviour (windows go to the front
    untouched), so a run that names no ops is byte-identical to one from before
    this module existed.
    """
    if not spec or spec.strip().lower() in ("none", "identity", ""):
        return ()
    names = tuple(s.strip() for s in spec.replace("+", ",").split(",") if s.strip())
    bad = [n for n in names if n not in OPS]
    if bad:
        raise ValueError(f"unknown pre-op(s) {bad}; have {sorted(OPS)}")
    return names


def apply_ops(x: np.ndarray, ops) -> np.ndarray:
    """Apply `ops` left to right to the last axis of `x`.

    `x` is the (N, T, C, S) view tensor; the ops only ever touch S, so tokens,
    channels and rows stay aligned with `valid`, `dt` and the labels.
    """
    if isinstance(ops, str):
        ops = parse(ops)
    out = np.asarray(x, dtype=np.float32)
    for name in ops:
        out = np.asarray(OPS[name](out), dtype=np.float32)
    return out


def describe(ops) -> str:
    ops = parse(ops) if isinstance(ops, str) else tuple(ops)
    if not ops:
        return "raw"
    tag = " -> ".join(ops)
    if sum(o in _LOSSY for o in ops) > 1:
        tag += "  [WARNING: two amplitude-destroying ops stacked]"
    return tag

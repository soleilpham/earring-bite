"""The two earrings, read together.

THE STRUCTURE THIS EXISTS FOR. The 120 blocks are 10 participants x 6 foods x 2
earrings, and the L and R blocks of one (participant, food) are the SAME
physical meal recorded twice, ~40 ms apart. Measured across all 60 pairs, the L
and R chew arrays have identical length and differ only by a constant
per-session clock offset (5-92 ms; median offset equals max offset in every
pair, so it is a fixed shift, not independent annotation).

Everything in this package so far has treated them as two independent
recordings. That is the safe choice for LOSO -- both ears of a participant are
always on the same side of a fold -- but it throws away the one measurement a
two-earring rig can make and a one-earring rig cannot:

    a chew is a JAW movement, and a jaw movement rotates the head slightly.
    Two accelerometers on opposite sides of that rotation see a COMMON-MODE
    part (the head translating) and a DIFFERENTIAL part (the head rotating).
    Only the differential part is specific to the jaw.

For two sensors rigidly attached to one body, `a_L - a_R` is a function of the
angular acceleration and the baseline between them, with linear acceleration
cancelled; `a_L + a_R` is twice the translation with rotation cancelled. The
cross product's magnitude is nonzero exactly when the two vectors are not
parallel, i.e. exactly when the head is rotating rather than translating. Those
are the three channels a single earring cannot construct at any price.

The PPG side is different but no less specific: `ppg_L - ppg_R` is a BILATERAL
ASYMMETRY, and people chew on one side. A unilateral chew compresses the tissue
around one earring and not the other; the difference channel is a direct proxy
for chewing side and for how hard that side is working.

STREAM MODES

    single      120 recordings, one ear each                (unchanged)
    stack        60 recordings, own channels + partner's    (2x channels)
    cross        60 recordings, cross-ear channels ONLY     (the derived list)
    both         60 recordings, stack + cross

THE HONEST-n CONSEQUENCE, stated up front: pairing HALVES the number of
recordings, from 120 to 60. It does not halve the information -- the two ears
were never independent -- but any comparison between a `single` run and a
paired run compares a 120-recording score against a 60-recording one, and the
paired score's confidence interval is correspondingly wider. `search.py` keeps
stream as an axis rather than a default for that reason.
"""
from __future__ import annotations

import numpy as np

from fp import config as C
from fp import features as FEAT

PARTNER_PREFIX = "R@"          # "R@acc_x" == the partner ear's acc_x
STREAMS = ("single", "stack", "cross", "both")

#: The cross-ear channels. Names are deliberately outside `config.FEATURES` --
#: they cannot be derived from one block, so anything that indexes the global
#: feature list must NOT accept them, and `FeatureCache` raising a KeyError on
#: them is the desired behaviour.
CROSS_CHANNELS = [
    # --- 3-D rigid-body decomposition of the two accelerometers -------------
    "lr_acc_diff_mag",      # ||a_L - a_R||   differential = rotation
    "lr_acc_sum_mag",       # ||a_L + a_R||   common mode  = translation
    "lr_acc_cross_mag",     # ||a_L x a_R||   out-of-plane, zero iff parallel
    "lr_acc_cos",           # cos angle between the two vectors
    "lr_acc_ratio",         # ||diff|| / (||sum|| + eps): how rotational is it
    # --- the same decomposition on jerk (the chew IMPACT, not the pose) -----
    "lr_jerk_diff_mag",
    "lr_jerk_sum_mag",
    "lr_jerk_cross_mag",
    "lr_jerk_cos",
    # --- bilateral optical asymmetry: which side is chewing ------------------
    "lr_ppg_green_diff",
    "lr_ppg_ir_diff",
    "lr_ppg_green_absdiff",
    "lr_ppg_ir_absdiff",
    # --- do the two ears AGREE, locally --------------------------------------
    "lr_acc_corr",          # rolling Pearson r of acc_mag
    "lr_jerk_corr",
    "lr_ppg_green_corr",
    "lr_ppg_ir_corr",
    "lr_lag_ms",            # rolling best lag between the two acc_mag traces
]

#: What each cross channel needs from each ear, so the pair is derived once.
_NEEDED = ["acc_x", "acc_y", "acc_z", "acc_mag",
           "jerk_x", "jerk_y", "jerk_z", "jerk_mag",
           "ppg_green", "ppg_ir"]

_ROLL_MS = 500.0                       # rolling-statistic window
_LAG_MS = 200.0                        # +/- search range for lr_lag_ms


def is_cross(name: str) -> bool:
    return name in CROSS_CHANNELS


def is_partner(name: str) -> bool:
    return name.startswith(PARTNER_PREFIX)


def base_name(name: str) -> str:
    return name[len(PARTNER_PREFIX):] if is_partner(name) else name


# ---------------------------------------------------------------------------
# Pair discovery and alignment
# ---------------------------------------------------------------------------
def pair_map(blocks) -> dict[int, int]:
    """block index -> its partner ear's block index, for every paired block.

    A block with no partner is absent from the map; `anchor_blocks` then drops
    it rather than silently pairing it with itself.
    """
    by_key: dict[tuple[str, str], dict[str, int]] = {}
    for i in range(blocks.n):
        by_key.setdefault((str(blocks.participant[i]), str(blocks.food[i])), {})[
            str(blocks.device[i])] = i
    out: dict[int, int] = {}
    for d in by_key.values():
        if "L" in d and "R" in d:
            out[d["L"]] = d["R"]
            out[d["R"]] = d["L"]
    return out


def anchor_blocks(blocks, device: str = "L") -> np.ndarray:
    """The block ids a paired stream trains on: one per (participant, food).

    `device` picks which ear owns the row. It is NOT arbitrary -- the anchor's
    `chew_times` are the ones `block_table` cuts bursts on, and the partner is
    resampled onto the anchor's clock, so swapping it swaps which ear's chew
    annotation is ground truth. Both are available so that choice can be tested
    rather than assumed.
    """
    pm = pair_map(blocks)
    return np.array(sorted(i for i in pm if str(blocks.device[i]) == device), dtype=np.int64)


def offset_ms(blocks, a: int, b: int) -> float:
    """Clock offset of block `b` relative to block `a`, in ms, from the chew
    annotations. Positive means b's clock runs AHEAD.

    The chew arrays are the only common time reference the two blocks have, and
    they are known to differ by a constant, so the median difference is the
    whole answer. When the two arrays are not the same length (which does not
    occur in this dataset but is not enforced anywhere) the shorter one is
    compared against the first N of the longer, and the caller gets whatever
    that gives rather than an exception -- the alignment is then approximate and
    `pair_report` prints the length mismatch.
    """
    ca, cb = np.sort(blocks.chews(int(a))), np.sort(blocks.chews(int(b)))
    n = min(len(ca), len(cb))
    if n == 0:
        return 0.0
    return float(np.median(cb[:n] - ca[:n]))


def _shift_to(x: np.ndarray, shift: int, length: int) -> np.ndarray:
    """Resample `x` (C, T) onto a reference clock: take x[t + shift] for t in
    [0, length), zero outside x's own support.

    Shifting rather than interpolating because the offsets are whole
    milliseconds at 50 Hz -- a 92 ms offset is 4.6 samples, and sub-sample
    interpolation of a 50 Hz accelerometer buys nothing a half-sample of
    smoothing would not also cost.
    """
    c, t = x.shape
    out = np.zeros((c, length), dtype=np.float32)
    src_lo = max(0, shift); src_hi = min(t, shift + length)
    if src_hi > src_lo:
        dst_lo = src_lo - shift
        out[:, dst_lo:dst_lo + (src_hi - src_lo)] = x[:, src_lo:src_hi]
    return out


def _roll_mean(x: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average along the last axis, reflect-padded."""
    k = max(1, int(k) | 1)                       # force odd so it is centred
    pad = k // 2
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode="reflect")
    cs = np.cumsum(xp, axis=-1, dtype=np.float64)
    cs = np.concatenate([np.zeros(cs.shape[:-1] + (1,)), cs], axis=-1)
    return ((cs[..., k:] - cs[..., :-k]) / k).astype(np.float32)


def _roll_corr(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Rolling Pearson r over a window of `k` samples.

    Returned in [-1, 1] with 0 where either window is constant, rather than
    NaN: a NaN here would propagate through normalisation into every image the
    model sees, and a flat window genuinely carries no correlation evidence.
    """
    ma, mb = _roll_mean(a, k), _roll_mean(b, k)
    va = _roll_mean(a * a, k) - ma * ma
    vb = _roll_mean(b * b, k) - mb * mb
    cov = _roll_mean(a * b, k) - ma * mb
    den = np.sqrt(np.maximum(va, 0) * np.maximum(vb, 0))
    return np.where(den > 1e-9, cov / (den + 1e-12), 0.0).astype(np.float32)


def _roll_lag(a: np.ndarray, b: np.ndarray, k: int, max_lag: int) -> np.ndarray:
    """Best integer lag (in samples, then converted to ms by the caller) between
    two traces, evaluated on a rolling window.

    Computed as the argmax over a small lag set of the rolling correlation at
    each lag -- O(max_lag) rolling passes rather than a per-window FFT, which
    for max_lag=10 is far cheaper and gives the same answer on integer lags.
    """
    lags = np.arange(-max_lag, max_lag + 1)
    best = np.zeros_like(a); score = np.full_like(a, -2.0)
    for L in lags:
        bl = np.roll(b, L)
        if L > 0:
            bl[:L] = b[0]
        elif L < 0:
            bl[L:] = b[-1]
        r = _roll_corr(a, bl, k)
        upd = r > score
        best = np.where(upd, float(L), best); score = np.where(upd, r, score)
    return best.astype(np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=0, keepdims=True) + 1e-8)


def cross_channels(own: dict[str, np.ndarray], par: dict[str, np.ndarray],
                   names: list[str], fs: int = C.FS) -> np.ndarray:
    """(len(names), T) of cross-ear channels from two aligned ears.

    `own` and `par` are name -> (T,) arrays on the SAME clock and the SAME
    length. Everything here is a pointwise or rolling function of the pair, so
    it stays sample-aligned with the anchor's chew times and can be windowed by
    `data2._window` exactly like any other channel.
    """
    k = max(3, int(round(_ROLL_MS / 1000.0 * fs)))
    aL = np.stack([own["acc_x"], own["acc_y"], own["acc_z"]])
    aR = np.stack([par["acc_x"], par["acc_y"], par["acc_z"]])
    jL = np.stack([own["jerk_x"], own["jerk_y"], own["jerk_z"]])
    jR = np.stack([par["jerk_x"], par["jerk_y"], par["jerk_z"]])
    out = {}
    for tag, L, R in (("acc", aL, aR), ("jerk", jL, jR)):
        out[f"lr_{tag}_diff_mag"] = np.linalg.norm(L - R, axis=0)
        out[f"lr_{tag}_sum_mag"] = np.linalg.norm(L + R, axis=0)
        out[f"lr_{tag}_cross_mag"] = np.linalg.norm(np.cross(L, R, axis=0), axis=0)
        out[f"lr_{tag}_cos"] = (_unit(L) * _unit(R)).sum(axis=0)
    out["lr_acc_ratio"] = out["lr_acc_diff_mag"] / (out["lr_acc_sum_mag"] + 1e-6)
    for ch in ("ppg_green", "ppg_ir"):
        d = own[ch] - par[ch]
        out[f"lr_{ch}_diff"] = d
        out[f"lr_{ch}_absdiff"] = np.abs(d)
        out[f"lr_{ch}_corr"] = _roll_corr(own[ch], par[ch], k)
    out["lr_acc_corr"] = _roll_corr(own["acc_mag"], par["acc_mag"], k)
    out["lr_jerk_corr"] = _roll_corr(own["jerk_mag"], par["jerk_mag"], k)
    out["lr_lag_ms"] = _roll_lag(own["acc_mag"], par["acc_mag"], k,
                                 max(1, int(round(_LAG_MS / 1000.0 * fs)))) / fs * 1000.0
    missing = [n for n in names if n not in out]
    if missing:
        raise KeyError(f"cross channel(s) not produced: {missing}")
    return np.stack([out[n] for n in names]).astype(np.float32)


# ---------------------------------------------------------------------------
# The cache the training path actually calls
# ---------------------------------------------------------------------------
class PairedFeatureCache:
    """`data2.FeatureCache`'s interface, extended to partner and cross channels.

    `get(block, names)` accepts three kinds of name and returns them in the
    order asked, so it is a drop-in replacement everywhere `FeatureCache` is
    used -- `build_views`, `build_burst_signals` and the FCN path all keep
    working unchanged:

        "acc_x"      the anchor ear's own channel     (plain FeatureCache)
        "R@acc_x"    the PARTNER ear's channel, resampled onto the anchor clock
        "lr_acc_cos" a cross-ear channel derived from both

    Alignment is done ONCE per block pair and cached, because it costs a full
    30-channel derivation of the partner block.
    """

    def __init__(self, blocks, anchor_device: str = "L"):
        self.blocks = blocks
        self.anchor_device = anchor_device
        self.pairs = pair_map(blocks)
        self._own: dict[tuple[int, tuple], np.ndarray] = {}
        self._par: dict[tuple[int, tuple], np.ndarray] = {}
        self._cross: dict[tuple[int, tuple], np.ndarray] = {}

    # -- plain own-ear channels, identical semantics to FeatureCache ----------
    def _own_get(self, block: int, names: tuple) -> np.ndarray:
        k = (int(block), names)
        if k not in self._own:
            raw = self.blocks.channels(int(block))[None, :, :]
            self._own[k] = FEAT.build_subset(raw, list(names))[0]
        return self._own[k]

    def partner(self, block: int) -> int:
        p = self.pairs.get(int(block))
        if p is None:
            raise KeyError(f"block {block} ({self.blocks.participant[block]}/"
                           f"{self.blocks.food[block]}/{self.blocks.device[block]}) "
                           f"has no partner ear; a paired stream cannot use it")
        return int(p)

    def _par_get(self, block: int, names: tuple) -> np.ndarray:
        """Partner channels, shifted onto the anchor's clock and cropped to the
        anchor's length. Length matters: `data2._window` indexes by absolute
        sample, so a partner array even one sample longer would silently window
        a different part of the meal near the block's end."""
        k = (int(block), names)
        if k not in self._par:
            p = self.partner(block)
            own_len = self.blocks.channels(int(block)).shape[1]
            raw = self.blocks.channels(p)[None, :, :]
            arr = FEAT.build_subset(raw, list(names))[0]
            shift = int(round(offset_ms(self.blocks, int(block), p) / 1000.0 * C.FS))
            self._par[k] = _shift_to(arr, shift, own_len)
        return self._par[k]

    def _cross_get(self, block: int, names: tuple) -> np.ndarray:
        k = (int(block), names)
        if k not in self._cross:
            own = self._own_get(block, tuple(_NEEDED))
            par = self._par_get(block, tuple(_NEEDED))
            od = {n: own[i] for i, n in enumerate(_NEEDED)}
            pd = {n: par[i] for i, n in enumerate(_NEEDED)}
            self._cross[k] = cross_channels(od, pd, list(names))
        return self._cross[k]

    def get(self, block: int, names: list[str]) -> np.ndarray:
        names = list(names)
        own_n = tuple(n for n in names if not is_partner(n) and not is_cross(n))
        par_n = tuple(base_name(n) for n in names if is_partner(n))
        cro_n = tuple(n for n in names if is_cross(n))
        parts: dict[str, np.ndarray] = {}
        if own_n:
            a = self._own_get(block, own_n)
            parts.update({n: a[i] for i, n in enumerate(own_n)})
        if par_n:
            a = self._par_get(block, par_n)
            parts.update({PARTNER_PREFIX + n: a[i] for i, n in enumerate(par_n)})
        if cro_n:
            a = self._cross_get(block, cro_n)
            parts.update({n: a[i] for i, n in enumerate(cro_n)})
        return np.stack([parts[n] for n in names]).astype(np.float32)

    def clear(self):
        self._own.clear(); self._par.clear(); self._cross.clear()


# ---------------------------------------------------------------------------
# What the CLI resolves a --stream into
# ---------------------------------------------------------------------------
def expand(stream: str, feats: list[str], cross: list[str] | None = None) -> list[str]:
    """The channel list a stream mode implies.

    `cross=None` means every cross channel. Naming a subset is how the search
    tests, say, only the rigid-body group without the optical asymmetry group.
    """
    if stream not in STREAMS:
        raise ValueError(f"unknown stream {stream!r}; have {STREAMS}")
    cross = list(cross) if cross else list(CROSS_CHANNELS)
    bad = [c for c in cross if c not in CROSS_CHANNELS]
    if bad:
        raise ValueError(f"unknown cross channel(s) {bad}")
    if stream == "single":
        return list(feats)
    if stream == "stack":
        return list(feats) + [PARTNER_PREFIX + f for f in feats]
    if stream == "cross":
        return cross
    return list(feats) + [PARTNER_PREFIX + f for f in feats] + cross


def make_cache(blocks, stream: str, anchor_device: str = "L"):
    """The cache and the block ids a stream implies.

    -> (cache, block_ids). `single` returns a plain `data2.FeatureCache` and all
    120 blocks, so nothing about the historical path changes when the flag is
    left at its default.
    """
    import data2 as D
    if stream == "single":
        return D.FeatureCache(blocks), np.arange(blocks.n, dtype=np.int64)
    return PairedFeatureCache(blocks, anchor_device), anchor_blocks(blocks, anchor_device)


def pair_report(blocks) -> str:
    """One-shot description of the pairing, printed by a paired run so the
    halved recording count and the measured offsets are on the record."""
    pm = pair_map(blocks)
    anchors = anchor_blocks(blocks, "L")
    unpaired = [i for i in range(blocks.n) if i not in pm]
    offs, mism = [], []
    for a in anchors:
        b = pm[int(a)]
        offs.append(offset_ms(blocks, int(a), b))
        na, nb = len(blocks.chews(int(a))), len(blocks.chews(int(b)))
        if na != nb:
            mism.append((str(blocks.participant[a]), str(blocks.food[a]), na, nb))
    offs = np.array(offs)
    lines = [f"[pair] {len(anchors)} L/R pairs from {blocks.n} blocks "
             f"({len(unpaired)} unpaired: {unpaired})",
             f"[pair] R-vs-L clock offset: median {np.median(offs):+.1f} ms, "
             f"range {offs.min():+.1f}..{offs.max():+.1f} ms",
             f"[pair] *** a paired stream has {len(anchors)} recordings, not "
             f"{blocks.n} -- scores are NOT directly comparable to a --stream "
             f"single run ***"]
    if mism:
        lines.append(f"[pair] WARNING chew-count mismatch in {len(mism)} pair(s): {mism[:5]}"
                     f" -- alignment for those is approximate")
    return "\n".join(lines)

"""Rebuilt data layer, after AUDIT.md.

Shapes changed on purpose. The old layer produced `(N, C, T*seg)` -- a flat
strip that only made sense because `ChewGram` folded it back into an image and
pooled across chews. `model2.ChewSeqEncoder` wants one token per chew, so this
produces `(N, T, C, seg)` directly, plus the two things the old layer threw
away: a `valid` mask and the inter-chew intervals `dt`.

WHAT THE AUDIT CHANGED HERE

  (4) The old "multi-resolution" branches were NESTED PREFIXES -- the 12-chew
      tensor was byte-identical to the first 12 rows of the 16-chew tensor, and
      all three used the same 500ms window. Nothing differed in temporal
      RESOLUTION. `build_views` instead varies `seg_ms` per view: the SAME
      chews seen through a 250ms / 500ms / 1000ms lens. That is a real
      zoom pyramid -- a narrow view isolates the impact transient, a wide one
      captures the surrounding jaw cycle and bleeds into the neighbouring
      chews.
  (6) `valid` is now returned, so padded chews can be excluded downstream
      instead of being z-scored into a nonzero constant and convolved as
      signal.
  (8) `dt` is now returned. The old pipeline discarded the inter-chew interval
      entirely, and a 500ms window at a 768ms median gap leaves a 268ms hole
      between every pair of rows -- 35% of the recording, and the part that
      carries chewing RHYTHM.
  (11) `normalize="participant"` z-scores each channel within a participant's
      own data. Prior work in this repo (experiment/food_classification)
      measured +27% relative macro-F1 from exactly this, and showed absolute
      PPG level is person/session nuisance (skin tone, coupling, drift).
  (16) `tile_stride` allows overlapping tiles, recovering the 19.5% of chews
      the old non-overlapping tiling dropped as sub-tile remainders. Set it
      equal to `tile` for the non-overlapping behaviour.
  (17)/(21) `FeatureCache` derives a block's channels ONCE per process and
      reuses them across views, folds and units. The old code rebuilt them per
      call, which for the 240-unit staged search meant deriving the 30-channel
      tensor 240 times.
  (29) `min_chews` now defaults to something a burst can actually be.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fp import config as C
from fp import features as FEAT
from fp import session

DEFAULT_GAP_MS = 2000.0
# Three genuinely different temporal zooms around the same chew. 500ms is the
# repo-wide CHEW_SEG_MS; 250ms isolates the impact transient; 1000ms spans the
# neighbouring chews at the 768ms median gap, so it sees rhythm directly.
DEFAULT_SEG_MS = (250.0, 500.0, 1000.0)


def seg_samples(seg_ms: float) -> int:
    return max(4, int(round(seg_ms / 1000.0 * C.FS)))


class FeatureCache:
    """Per-block derived channels, computed once and kept.

    `build_subset` re-derives every requested channel from raw, and the pos_*
    channels cost a double integration. Deriving them per view / per fold /
    per feature-subset was measured as the dominant cost of a sweep.
    """

    def __init__(self, blocks: session.Blocks):
        self.blocks = blocks
        self._c: dict[tuple[int, tuple], np.ndarray] = {}

    def get(self, block: int, names: list[str]) -> np.ndarray:
        k = (int(block), tuple(names))
        if k not in self._c:
            raw = self.blocks.channels(int(block))[None, :, :]
            self._c[k] = FEAT.build_subset(raw, list(names))[0]
        return self._c[k]

    def clear(self):
        self._c.clear()


def bursts_in_block(blocks, i, gap_ms=DEFAULT_GAP_MS):
    ch = np.sort(blocks.chews(int(i)))
    if len(ch) <= 1:
        return [ch] if len(ch) else []
    brk = np.where(np.diff(ch) > gap_ms)[0]
    st = np.concatenate([[0], brk + 1]); en = np.concatenate([brk + 1, [len(ch)]])
    return [ch[a:b] for a, b in zip(st, en)]


# ---------------------------------------------------------------------------
# THE LEVEL HIERARCHY (revised 2026-08-25)
# ---------------------------------------------------------------------------
#
#   tile        ONE CHEW. The model emits a prediction for every chew.
#   block       a group of chews -- either a whole BURST, or a fixed run of
#               `--block-chews` chews. This is the unit a tile pools into.
#   recording   one session row (participant x food x ear). Blocks pool into it.
#   participant the LOSO unit; recordings pool into it.
#
# WHAT CHANGED. Previously `tile` meant a multi-chew WINDOW and `block` meant a
# RECORDING -- there was no per-chew level at all, and no burst-level score
# unless the window happened to be a burst. Everything shifted down one level.
#
# THE INDEPENDENCE WARNING THAT COMES WITH IT. `recording` is still the
# independent unit: 11.6 bursts and ~390 chews share one recording's
# participant, food, session and earring. Block-level n (1392) and tile-level n
# (46836) are NOT independent evidence, they are resolution. Any headline that
# needs an honest n must quote the RECORDING level, which is why it is still
# computed and reported rather than dropped.
BLOCK_MODES = ("burst", "chews")


def block_table(blocks, block_ids, mode: str = "burst", block_chews: int = 0,
                gap_ms: float = DEFAULT_GAP_MS, max_chews: int = 64,
                split: str = "truncate", min_tail: int = 1,
                density: float = 1.0, min_chews: int = 2) -> list[dict]:
    """One row per BLOCK. Each row carries the chews that make up that block.

    `mode="burst"`   one block per chewing burst. A burst longer than
                     `max_chews` is cut by `split_windows` exactly as before --
                     that flag now means "how to cut an over-long burst into
                     blocks", not "how to cut a burst into tiles".
    `mode="chews"`   one block per run of `block_chews` consecutive chews,
                     never crossing a burst boundary. 10 chews at
                     `--block-chews 2` gives 5 blocks, which is the definition
                     this revision exists to implement.

    Every row keeps `recording` (the session it came from) so blocks can be
    pooled up a level, and `block_id` (its own index) so tiles can be pooled
    into it. `block` is kept as a legacy alias for `recording` because
    FeatureCache, the timing control and the k-fold splitter all index the
    feature cache by it.
    """
    if mode not in BLOCK_MODES:
        raise ValueError(f"block mode must be one of {BLOCK_MODES}, got {mode!r}")
    if mode == "chews" and block_chews < 1:
        raise ValueError("--block-chews must be >= 1 when --block-mode chews")
    out: list[dict] = []
    for i in block_ids:
        i = int(i)
        for ch in bursts_in_block(blocks, i, gap_ms):
            if len(ch) < min_chews:
                continue
            if mode == "burst":
                spans = split_windows(len(ch), max_chews, split, min_tail, density)
            else:
                spans = [(s, min(s + block_chews, len(ch)))
                         for s in range(0, len(ch), block_chews)]
            for w, (a, b) in enumerate(spans):
                c = ch[a:b]
                if len(c) < min_chews:
                    continue
                out.append({"recording": i, "block": i, "block_id": len(out),
                            "participant": str(blocks.participant[i]),
                            "device": str(blocks.device[i]),
                            "food": str(blocks.food[i]),
                            "chew_times": c, "n_chews": int(len(c)),
                            "t0": float(c[0]), "burst_len": int(len(ch)), "win": w})
    return out


def tile_frame(samples: list[dict], valid) -> tuple:
    """Flatten a (N_blocks, T) valid mask into per-CHEW index arrays.

    Returns (rows, cols, block_id, recording, participant) -- one entry per real
    chew, in the order the model's (B, T, C) logits flatten to. Everything
    downstream (the per-chew loss, the tile metrics, both pooling steps) indexes
    off these, so the mapping from a logit to its block and its recording is
    defined exactly once.
    """
    import numpy as _np
    v = _np.asarray(valid, dtype=bool)
    rows, cols = _np.nonzero(v)
    bid = _np.array([samples[r]["block_id"] for r in rows], dtype=_np.int64)
    rec = _np.array([samples[r]["recording"] for r in rows], dtype=_np.int64)
    par = _np.array([samples[r]["participant"] for r in rows])
    return rows, cols, bid, rec, par


SPLIT_MODES = ("truncate", "drop_tail", "anchor_end",
               "gaps_even", "gaps_end", "overlap_even", "overlap_dense")


def split_windows(L: int, W: int, mode: str = "truncate",
                  min_tail: int = 1, density: float = 1.0) -> list[tuple[int, int]]:
    """Where to cut a burst of `L` chews into windows of at most `W`.

    -> a list of (start, stop) index pairs. `stop - start` is `W` for every
    mode except `drop_tail`, whose final window is short and gets padded
    downstream by `build_views`.

    ALL MODES ARE ONE PARAMETERISATION, not seven algorithms. Choose a window
    count `k`; the slack `k*W - L` is then either overlap (k = ceil(L/W), every
    chew is covered and some are seen twice) or dropped gaps (k = floor(L/W),
    every window is full and some chews are skipped). Place that slack either
    evenly across the junctions or all at the last one:

                       k = floor(L/W)        k = ceil(L/W)
        slack even     gaps_even             overlap_even
        slack at end   gaps_end              anchor_end
        short tail     --                    drop_tail

    `truncate` is the historical behaviour and the default: k = 1, keep the
    first W chews, discard the rest. It loses 33.7% of all chews at W=32.

    `min_tail` applies to `drop_tail` only: a remainder of at least `min_tail`
    chews becomes a padded final window, a shorter one is discarded. n=1 keeps
    every tail (the naive split); n=W discards them all, which is `gaps_*`
    without the redistribution. So it is a single knob spanning both ends.

    `density` applies to `overlap_dense` only: k = round(density * L / W), so
    d=1 reduces to `overlap_even` and d=2 doubles the windows (and the
    duplication). Rounding can collide two starts; duplicates are dropped, so
    the realised count can be below the requested k on short bursts.
    """
    if L <= W:
        return [(0, L)]
    if mode == "truncate":
        return [(0, W)]

    n_floor = L // W
    n_ceil = -(-L // W)
    rem = L - n_floor * W

    if mode == "drop_tail":
        wins = [(j * W, (j + 1) * W) for j in range(n_floor)]
        if rem >= max(1, min_tail):
            wins.append((n_floor * W, L))
        return wins

    if mode in ("gaps_even", "gaps_end"):
        k = max(1, n_floor)
    elif mode == "overlap_dense":
        # NEVER below ceil(L/W). `round(density*L/W)` drops to floor -- and at
        # L just over W, to 1 -- for densities near 1, which would silently turn
        # a full-coverage mode back into `truncate`. Measured: d=1.25 lost chew
        # 32 of every 33-chew burst.
        k = max(n_ceil, int(round(density * L / W)))
    elif mode in ("anchor_end", "overlap_even"):
        k = n_ceil
    else:
        raise ValueError(f"unknown split mode {mode!r}; expected one of {SPLIT_MODES}")

    if k == 1:
        return [(0, W)]

    if mode in ("gaps_even", "overlap_even", "overlap_dense"):
        # linspace covers both signs of the slack: the first window starts at 0
        # and the last ENDS at L, so the interior spacing absorbs the remainder
        # as either even overlap (k = ceil) or even gaps (k = floor).
        starts = np.round(np.linspace(0, L - W, k)).astype(int)
    else:
        # Pack from the front, then anchor the final window to the burst end.
        starts = np.array([j * W for j in range(k - 1)] + [L - W], dtype=int)
    starts = np.unique(starts)
    return [(int(s), int(s) + W) for s in starts]


def build_burst_signals(blocks, samples: list[dict], feature_names: list[str],
                        cache: "FeatureCache | None" = None, pad_ms: float = 250.0,
                        max_len: int | None = None):
    """-> (X, mask) for the tokenization-free FCN path.

      X    : (N, C, L) float32, each burst's CONTIGUOUS raw signal, zero-padded
      mask : (N, L) bool, True on real samples

    No chew windows and no tiling: the span from the first chew to the last
    chew of the burst (plus `pad_ms` either side) is taken as one continuous
    stretch. This is the input the FCN is for -- it never needs to know where
    an individual chew starts.
    """
    cache = cache or FeatureCache(blocks)
    spans = []
    for smp in samples:
        feats = cache.get(smp["block"], feature_names)
        ct = smp["chew_times"]
        lo = int(round((float(ct[0]) - pad_ms) / 1000.0 * C.FS))
        hi = int(round((float(ct[-1]) + pad_ms) / 1000.0 * C.FS))
        lo = max(0, min(lo, feats.shape[1] - 1))
        hi = max(lo + 1, min(hi, feats.shape[1]))
        spans.append(feats[:, lo:hi])
    L = max(s.shape[1] for s in spans)
    if max_len is not None:
        L = min(L, int(max_len))
    X = np.zeros((len(spans), len(feature_names), L), dtype=np.float32)
    mask = np.zeros((len(spans), L), dtype=bool)
    for r, s in enumerate(spans):
        n = min(s.shape[1], L)
        X[r, :, :n] = s[:, :n]
        mask[r, :n] = True
    return X, mask


def normalize_signals(Xtr, Xte, mask_tr, mask_te, mode: str = "participant",
                      part_tr=None, part_te=None):
    """Z-score the FCN's (N, C, L) tensors, counting REAL samples only.

    Padded samples are excluded from the statistics -- including them would
    drag every mean toward zero by each burst's padding fraction, which varies
    from 0 to ~90% across bursts and would encode burst length into the
    normalisation."""
    def _stats(X, m):
        w = m[:, None, :]
        n = np.maximum(w.sum(axis=(0, 2), keepdims=True), 1)
        mu = (X * w).sum(axis=(0, 2), keepdims=True) / n
        var = (((X - mu) * w) ** 2).sum(axis=(0, 2), keepdims=True) / n
        return mu, np.sqrt(var) + 1e-6

    if mode == "participant":
        a, b = Xtr.copy(), Xte.copy()
        for arr, msk, part in ((a, mask_tr, part_tr), (b, mask_te, part_te)):
            for p in np.unique(part):
                sel = part == p
                mu, sd = _stats(arr[sel], msk[sel])
                arr[sel] = (arr[sel] - mu) / sd
        out_tr, out_te = a, b
    else:
        mu, sd = _stats(Xtr, mask_tr)
        out_tr, out_te = (Xtr - mu) / sd, (Xte - mu) / sd
    # Re-zero the padding: it was shifted by the mean subtraction above, and
    # BurstFCN's masked pool assumes padded samples are exactly zero.
    return (out_tr * mask_tr[:, None, :]).astype(np.float32), \
           (out_te * mask_te[:, None, :]).astype(np.float32)


def _window(feats: np.ndarray, chew_ms: float, seg: int) -> np.ndarray:
    """One chew's micro-window, centred. Returns None-equivalent (zeros) only
    if the window cannot fit at all, which burst sampling makes impossible for
    real chews."""
    mid = int(round(chew_ms / 1000.0 * C.FS))
    half = seg // 2
    lo = max(0, min(feats.shape[1] - seg, mid - half))
    return feats[:, lo:lo + seg]


def build_views(blocks, samples: list[dict], feature_names: list[str], n_chews: int,
                seg_ms_list=DEFAULT_SEG_MS, cache: FeatureCache | None = None):
    """-> (views, valid, dt)

      views : list of (N, T, C, seg_i) float32, one per entry in seg_ms_list
      valid : (N, T) bool -- True where the chew is real
      dt    : (N, T) float32 -- ms since the previous chew (0 at the first)

    Every view covers the SAME chews; they differ only in how much time around
    each chew is shown. That is what makes them multi-resolution rather than
    the nested prefixes the audit found (finding 4).
    """
    cache = cache or FeatureCache(blocks)
    N, T = len(samples), n_chews
    segs = [seg_samples(m) for m in seg_ms_list]
    views = [np.zeros((N, T, len(feature_names), s), dtype=np.float32) for s in segs]
    valid = np.zeros((N, T), dtype=bool)
    dt = np.zeros((N, T), dtype=np.float32)
    for r, smp in enumerate(samples):
        feats = cache.get(smp["block"], feature_names)
        ct = smp["chew_times"]
        for k in range(min(T, len(ct))):
            valid[r, k] = True
            dt[r, k] = float(ct[k] - ct[k - 1]) if k > 0 else 0.0
            for vi, s in enumerate(segs):
                views[vi][r, k] = _window(feats, float(ct[k]), s)
    return views, valid, dt


def normalize_views(views_tr, views_te, mode: str = "global",
                    part_tr=None, part_te=None):
    """Z-score each view. `mode`:

      global      -- one mean/std per channel, fit on the TRAINING split only.
      participant -- each participant's own mean/std, computed from that
                     participant's own samples. This is legitimate per-user
                     calibration, not cross-participant leakage: the held-out
                     participant is normalized by ITS OWN statistics, which are
                     available at inference time for a real deployed device.
                     Prior work here measured +27% relative macro-F1 from it,
                     because absolute PPG level is dominated by skin tone,
                     earbud coupling and session drift rather than by food.
    """
    out_tr, out_te = [], []
    for a, b in zip(views_tr, views_te):
        if mode == "global":
            m = a.mean(axis=(0, 1, 3), keepdims=True)
            s = a.std(axis=(0, 1, 3), keepdims=True) + 1e-6
            out_tr.append(((a - m) / s).astype(np.float32))
            out_te.append(((b - m) / s).astype(np.float32))
        elif mode == "participant":
            ta, tb = a.copy(), b.copy()
            for arr, part in ((ta, part_tr), (tb, part_te)):
                for p in np.unique(part):
                    sel = part == p
                    m = arr[sel].mean(axis=(0, 1, 3), keepdims=True)
                    s = arr[sel].std(axis=(0, 1, 3), keepdims=True) + 1e-6
                    arr[sel] = (arr[sel] - m) / s
            out_tr.append(ta.astype(np.float32)); out_te.append(tb.astype(np.float32))
        else:
            raise ValueError(f"unknown normalize mode {mode!r}")
    return out_tr, out_te


def normalize_dt(dt_tr, dt_te):
    """dt in seconds, z-scored on train statistics. Padded slots carry 0 and
    are masked downstream, but they do enter these statistics -- there are
    almost none once tiling is on, and excluding them would complicate the
    normalization for a case that barely occurs."""
    a = dt_tr / 1000.0; b = dt_te / 1000.0
    m, s = float(a.mean()), float(a.std()) + 1e-6
    return ((a - m) / s).astype(np.float32), ((b - m) / s).astype(np.float32)


def labels_for(samples, target: str) -> np.ndarray:
    classes = C.target_classes(target)
    to_int = {c: k for k, c in enumerate(classes)}
    return np.array([to_int.get(C.map_food_to_target(s["food"], target), -1) for s in samples],
                    dtype=np.int64)


def timing_features(blocks, samples: list[dict]) -> np.ndarray:
    """(N, 2) -- THE CONFOUND CONTROL'S INPUT, with zero physiology in it.

      col 0: seconds since that participant's first block started
      col 1: this food block's ordinal position (1-6) in that participant's
             session

    Finding (1): a logistic regression on these two columns alone scores 0.3600
    LOSO macro-F1 on the burst dataset, against a 0.333 chance level and a best
    physiological result of 0.3684. Food order is NOT randomized in this study
    (broccoli is eaten first by 7 of 10 participants), so any model with access
    to session position can score without reading physiology at all. Every
    headline number from this package must be compared against this.
    """
    # Rank FOODS, not blocks. Each participant has 12 blocks (6 foods x 2
    # earrings), so ranking blocks directly produced ordinals 1-12 and leaked
    # which earring a sample came from into a control that is supposed to
    # contain only session timing. L and R of one food share an ordinal.
    ordinal, first = {}, {}
    for p in set(blocks.participant.tolist()):
        idx = [i for i in range(blocks.n) if blocks.participant[i] == p]
        food_t = {}
        for i in idx:
            f = str(blocks.food[i])
            food_t[f] = min(food_t.get(f, blocks.t_start[i]), blocks.t_start[i])
        rank_of = {f: r for r, (f, _) in
                   enumerate(sorted(food_t.items(), key=lambda kv: kv[1]), 1)}
        for i in idx:
            ordinal[i] = rank_of[str(blocks.food[i])]
        first[p] = min(blocks.t_start[i] for i in idx)
    out = np.zeros((len(samples), 2), dtype=np.float32)
    for r, s in enumerate(samples):
        i = s["block"]
        out[r, 0] = (blocks.t_start[i] - first[s["participant"]]) / 1000.0 + s["t0"] / 1000.0
        out[r, 1] = ordinal[i]
    return out


XYZ_GROUPS = [("acc_x", "acc_y", "acc_z"),
             ("pos_x", "pos_y", "pos_z"),
             ("jerk_x", "jerk_y", "jerk_z")]


def _random_rotation_matrix(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= float(np.linalg.norm(axis)) + 1e-9
    angle = np.deg2rad(rng.uniform(-max_deg, max_deg))
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R.astype(np.float32)


def _time_warp_rows(row: np.ndarray, factor: float) -> np.ndarray:
    """Stretch/compress a (T, C, seg) row along the WITHIN-CHEW sample axis.

    Simulates a participant chewing faster or slower: the same fixed-width
    micro-window then covers more or less of the jaw cycle. Source coordinates
    are scaled by `factor` and clamped, so a faster chew crops (edge-holds) and
    a slower one stretches -- there is no data outside the window to pull in.
    Vectorised over (T, C): the coordinate grid is shared across them.
    """
    seg = row.shape[-1]
    coords = np.clip(np.arange(seg, dtype=np.float32) * factor, 0, seg - 1)
    i0 = np.floor(coords).astype(np.int64)
    i1 = np.minimum(i0 + 1, seg - 1)
    fr = (coords - i0).astype(np.float32)
    return row[..., i0] * (1.0 - fr) + row[..., i1] * fr


def spec_augment_(views, valid, start: int, seed: int = 0,
                  time_frac: float = 0.2, chan_p: float = 0.2) -> None:
    """SpecAugment-style masking, applied IN PLACE to rows [start:] only.

    Must run AFTER `normalize_views`: on normalized data "zero" is the
    channel's own mean, i.e. genuinely uninformative. Masking before
    normalization would instead leave a nonzero constant after z-scoring
    (the same trap as audit finding 6) and would drag the per-participant
    mean/std that the normalizer fits, corrupting the UNaugmented rows too.

    `start` is the count of original rows, so only the augmented copies are
    masked and the real training data survives intact -- static masking of
    every row would permanently destroy information rather than regularize.

      time mask    -- one contiguous run of chew positions zeroed (the
                      SpecAugment time axis; here the axis is chew index).
      channel drop -- whole channels zeroed, so the model cannot lean
                      entirely on one high-performing channel (e.g. jerk_x).
    """
    rng = np.random.default_rng(seed)
    n_rows = views[0].shape[0]
    n_chan = views[0].shape[2]
    for j in range(start, n_rows):
        n_valid = int(valid[j].sum()) or 1
        span = int(round(time_frac * n_valid))
        span = min(span, n_valid - 1)          # always leave one chew visible
        if span >= 1:
            s0 = int(rng.integers(0, n_valid - span + 1))
            for v in views:
                v[j, s0:s0 + span] = 0.0
        if chan_p > 0 and n_chan > 1:
            drop = rng.random(n_chan) < chan_p
            if drop.all():                      # never drop every channel
                drop[rng.integers(0, n_chan)] = False
            if drop.any():
                for v in views:
                    v[j, :, drop, :] = 0.0


def _baseline_wander(rng, shape, seg: int) -> np.ndarray:
    """A slow drift across the micro-window, one random phase per (row, chan).

    Simulates the wearable settling or shifting on the skin: the optical
    coupling changes over a second or two, which shows up inside a 250-1000 ms
    window as a near-linear trend rather than as noise. Modelled as a
    half-cycle sinusoid with random phase and sign -- at seg=12 samples
    (250 ms at 50 Hz) anything faster is indistinguishable from the Gaussian
    term already applied, and anything slower is a constant the per-participant
    normalisation has already removed.
    """
    t = np.linspace(0.0, np.pi, seg, dtype=np.float32)
    phase = rng.uniform(0.0, np.pi, size=shape + (1,)).astype(np.float32)
    sign = rng.choice((-1.0, 1.0), size=shape + (1,)).astype(np.float32)
    return sign * np.sin(t[None, ...] + phase)


def augment_train(views_tr, valid_tr, dt_tr, y_tr, part_tr, feature_names,
                  frac: float = 0.5, seed: int = 0, amp_range=(0.85, 1.15),
                  noise_frac: float = 0.05, rot_deg: float = 20.0,
                  physical: bool = True, warp: float = 0.0,
                  wander_frac: float = 0.0):
    """TRAIN-SPLIT-ONLY augmentation. Appends `frac` more rows (drawn with
    replacement from the training rows already handed to this call), each one
    a perturbed copy:

      amplitude scaling -- one random gain per channel, applied uniformly
        across that channel's (chew, time) axes.
      Gaussian noise     -- N(0, (noise_frac * that row's own channel std)^2),
        zeroed on padded chews so the zero-padding convention survives.
      rotation           -- ONE shared random 3D rotation matrix per augmented
        row, applied jointly to any (x, y, z) channel triplet present in
        `feature_names` (acc/pos/jerk: rotating the physical sensor rotates
        all three consistently, since rotation commutes with differentiation).
        `*_mag` channels are norms, hence rotation-invariant by construction,
        and are correctly left untouched by only ever rotating the xyz
        triplets.
      time warp (`warp` > 0) -- the within-chew window is resampled at a rate
        drawn from [1-warp, 1+warp], simulating a faster or slower chewer.
      baseline wander (`wander_frac` > 0) -- a slow drift across the window,
        amplitude drawn from [0, wander_frac] x that row's channel std,
        simulating the wearable shifting on the skin mid-session. Distinct from
        the Gaussian term: that is white and this is the lowest frequency the
        window can carry, which is what a coupling change actually looks like.

    `physical=False` still appends the copies but leaves them UNPERTURBED --
    used when only `spec_augment_` (which must run post-normalization) is
    wanted, so the row expansion happens in exactly one place either way.

    Must be called AFTER the train/test split and BEFORE normalize_views --
    augmenting the test split (or fitting z-score stats before augmenting)
    would let near-duplicates of one underlying tile leak across the LOSO
    boundary this package's `_assert_loso` exists to guarantee.
    """
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    n_aug = int(round(n * frac))
    if n_aug <= 0:
        return views_tr, valid_tr, dt_tr, y_tr, part_tr
    idx = rng.integers(0, n, size=n_aug)

    name_to_i = {nm: i for i, nm in enumerate(feature_names)}
    groups = [[name_to_i[a], name_to_i[b], name_to_i[c]]
             for a, b, c in XYZ_GROUPS if a in name_to_i and b in name_to_i and c in name_to_i]
    n_chan = views_tr[0].shape[2]

    aug_views = [v[idx].copy() for v in views_tr]
    if physical:
        for j in range(n_aug):
            scale = rng.uniform(amp_range[0], amp_range[1], size=n_chan).astype(np.float32)
            Rs = [_random_rotation_matrix(rng, rot_deg) for _ in groups]
            factor = float(rng.uniform(1.0 - warp, 1.0 + warp)) if warp > 0 else None
            vmask = valid_tr[idx[j]].astype(np.float32)[:, None, None]   # (T, 1, 1)
            for v in aug_views:
                row = v[j]                                                # (T, C, seg)
                for gi, chans in enumerate(groups):
                    row[:, chans, :] = np.einsum("ab,tbs->tas", Rs[gi], row[:, chans, :])
                row *= scale[None, :, None]
                if factor is not None:
                    row = _time_warp_rows(row, factor)
                std = row.std(axis=(0, 2), keepdims=True) + 1e-6
                noise = rng.normal(0.0, noise_frac, size=row.shape).astype(np.float32) * std
                row = row + noise * vmask
                if wander_frac > 0:
                    # Scaled by the row's own per-channel std, like the noise
                    # term, so one setting means the same thing on a PPG channel
                    # and on an accelerometer channel.
                    amp = rng.uniform(0.0, wander_frac, size=row.shape[:2] + (1,)).astype(np.float32)
                    w = _baseline_wander(rng, row.shape[:2], row.shape[2])
                    row = row + (w * amp * std) * vmask
                v[j] = row

    out_views = [np.concatenate([v, av], axis=0) for v, av in zip(views_tr, aug_views)]
    out_valid = np.concatenate([valid_tr, valid_tr[idx]], axis=0)
    out_dt = np.concatenate([dt_tr, dt_tr[idx]], axis=0)
    out_y = np.concatenate([y_tr, y_tr[idx]], axis=0)
    out_part = np.concatenate([part_tr, part_tr[idx]], axis=0)
    return out_views, out_valid, out_dt, out_y, out_part


def kfold_block_splits(samples: list[dict], k: int, seed: int = 0) -> list[np.ndarray]:
    """Participant-STRATIFIED k-fold over BLOCKS, deliberately NOT held-out-
    participant.

    This exists to measure participant-identity leakage on THIS package's own
    architecture, not to produce a valid generalization estimate: every
    participant's blocks are spread round-robin across all k folds (mirrors
    results-shirley's own fold_audit, which found every_user_in_every_fold=
    True in the labmate protocol whose ~70% numbers turned out not to be
    comparable to a held-out-participant score). A block's tiles never split
    across folds -- that would double the leak (within-block AND
    within-participant) and this is meant to isolate the participant-identity
    effect specifically.

    Returns k boolean (len(samples),) masks, one per fold, True on that
    fold's TEST rows.
    """
    rng = np.random.default_rng(seed)
    part = np.array([s["participant"] for s in samples])
    block = np.array([s["block"] for s in samples])
    fold_of_block: dict[int, int] = {}
    for p in np.unique(part):
        blocks_p = np.unique(block[part == p])
        order = rng.permutation(len(blocks_p))
        for rank, bi in enumerate(order):
            fold_of_block[int(blocks_p[bi])] = int(rank % k)
    fold_id = np.array([fold_of_block[int(b)] for b in block])
    return [fold_id == f for f in range(k)]


VOTE_RULES = ("mean", "median", "hard", "trimmed")


def block_pool(y_true: np.ndarray, logits: np.ndarray, block_ids: np.ndarray,
               rule: str = "mean"):
    """Collapse per-tile logits into ONE prediction per block.

    Finding (9)/(28): ~20 tiles from one block share participant, food,
    session, earring and placement, so scoring them as independent samples
    overstates the evidence by roughly 20x. Pooling per block gives a metric
    whose n is the number of independent blocks.

    HOW they are pooled has never been checked, and it is an assumption with
    teeth. `mean` averages PRE-SOFTMAX logits, so one burst with an
    astronomically large logit -- a cough, a heavy swallow, the earring being
    adjusted -- can carry a block on its own, against twenty bursts that
    disagree with it. The alternatives make that impossible:

      mean     average the logits (the historical default; outlier-sensitive)
      median   per-class median logit; one outlier cannot move it
      hard     majority vote over per-tile argmaxes; the block must be won
               consistently, not loudly. Ties break toward the class with the
               higher summed logit, which is deterministic and beats argmax's
               arbitrary first-index rule.
      trimmed  mean after dropping the top and bottom 10% per class -- between
               the two, and the usual choice when you suspect outliers but do
               not want to throw away the magnitude entirely

    `mean` is the default so every existing ledger row keeps its meaning.
    """
    uniq, pooled = pool_logits(logits, block_ids, rule)
    pred = pooled.argmax(axis=1).astype(np.int64)
    true = np.array([y_true[block_ids == b][0] for b in uniq], dtype=np.int64)
    return true, pred


def pool_logits(logits: np.ndarray, gids: np.ndarray, rule: str = "mean"):
    """-> (sorted unique group ids, one pooled logit vector per group).

    THE SINGLE IMPLEMENTATION OF THE FOUR VOTE RULES. `block_pool` above takes
    its argmax, and `train2._pool_logits` is a thin alias, because this package
    pools TWICE -- chews into blocks, then blocks into recordings -- and a rule
    that behaved differently at the two stages would not be one rule.

    It was two implementations until 2026-08-26, and they disagreed: this one
    used `k = max(0, round(0.1*n))` and train2's used `k = max(1, ...)`, so on a
    group of 2-5 items `trimmed` here silently degenerated into `mean` while
    train2 trimmed one from each end. Both were plausible, neither was flagged,
    and the scoring path used one while the FCN path used the other. Verified
    against the ledger before unifying: no recorded run used `--mode fcn` with
    `--vote-rule trimmed`, so no published number changes.

    `max(1, ...)` is the surviving convention. `trimmed` exists to resist
    outliers, and a rule that does no trimming at all below n=6 does not.
    """
    if rule not in VOTE_RULES:
        raise ValueError(f"vote rule must be one of {VOTE_RULES}, got {rule!r}")
    uniq = np.unique(gids)
    out = np.zeros((len(uniq), logits.shape[1]), dtype=np.float64)
    for i, g in enumerate(uniq):
        L = logits[gids == g]
        if rule == "mean":
            out[i] = L.mean(axis=0)
        elif rule == "median":
            out[i] = np.median(L, axis=0)
        elif rule == "trimmed":
            k = max(1, int(round(0.1 * len(L))))
            Ls = np.sort(L, axis=0)
            out[i] = Ls[k:len(L) - k].mean(axis=0) if len(L) > 2 * k else L.mean(axis=0)
        else:                                            # hard
            votes = np.bincount(L.argmax(axis=1), minlength=L.shape[1])
            top = np.flatnonzero(votes == votes.max())
            if len(top) > 1:
                # Deterministic tie-break: among the tied classes, the one with
                # the larger summed logit. np.argmax alone would silently prefer
                # the lowest class index, which on a 6-way tie is a bias toward
                # beef.
                #
                # RANK THE TIED CLASSES DIRECTLY -- do NOT add a large offset to
                # lift them above the untied ones. The first version of this
                # unification used `sums - sums.min() + 1e9`, which is correct in
                # exact arithmetic and WRONG in float32: the ulp of 1e9 is 64, so
                # summed logits of 6 and 18 both round to exactly 1e9 and the tie
                # silently fell back to the lowest index -- the very bias the
                # tie-break exists to remove. Logits arrive as float32 from the
                # model, so that is the operating regime, not an edge case.
                sums = L.sum(axis=0)
                winner = int(top[int(np.argmax(sums[top]))])
            else:
                winner = int(top[0])
            # `hard` has no meaningful mean logit, so it emits a one-hot of the
            # majority vote; that keeps a SECOND pooling stage well defined and
            # makes a hard-voted recording a vote over hard-voted blocks, which
            # is what the name implies.
            out[i] = np.eye(logits.shape[1])[winner]
    return uniq, out

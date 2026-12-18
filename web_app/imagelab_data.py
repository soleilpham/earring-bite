"""Chew spectrograms as images, for the /image-lab tool.

The page asks a simple question -- "show me the first N chews of P2's beef on
the left earring, as pictures" -- and then lets every computer-vision operation
in the book be applied to those pictures. This module does only the first half:
turn a (participant, ear, food, feature, chew index) selection into a stack of
fixed-size 2-D arrays. Every manipulation (filtering, morphology, warps,
multi-image math) happens client-side in static/imagelab.js, because the whole
point is to fiddle with parameters and see the result immediately -- a server
round trip per slider drag would make the tool useless.

Source is ml_data/imagelab/blocks.npz (vendored from chewgram_2dcnn/cache/): one row per (participant, earring,
food) BLOCK with all 9 raw channels and chew times relative to the block start.
That is the right granularity here -- "the first 10 chews of this bite-block"
is a statement about a block, and the window-level datasets have already
chopped the block into overlapping 8s slices where chew #1 appears in eight
different rows.

The 34 feature channels are derived with imagelab_fp/features.py (vendored) rather
than reimplemented, so a spectrogram on this page is a spectrogram of exactly
the signal the models are trained on. Crucially the derivation runs PER CLIP,
not per session: pos_* detrending and the residual channels' mean removal are
defined per window, and running them over a 7-minute block instead would give
a different (and drift-dominated) signal to the one the models see.

Wire format: each frame is a fixed HxW grid of uint16, base64'd, plus the dB
range it was quantised against. 16 bits is 4 decimal places of headroom on a
60 dB span -- far past anything visible -- and it keeps a 60-frame response
around 700 KB instead of the ~2 MB the same numbers cost as JSON text.
"""
from __future__ import annotations

import base64
import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# chewgram_2dcnn/ was retired in the 2026-09-22 clean-up. The two modules this
# page needs are vendored (trimmed to what it uses) as web_app/imagelab_fp/, and the block cache as
# web_app/ml_data/imagelab/blocks.npz, so the image lab reads nothing outside web_app/.
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from imagelab_fp import config as C  # noqa: E402
from imagelab_fp import features as FEAT  # noqa: E402

FS = C.FS
FOODS = list(C.FOODS)
FEATURES = list(C.FEATURES)
CACHE_NPZ = os.path.join(_THIS_DIR, "ml_data", "imagelab", "blocks.npz")

# The block cache stores the ear side only ("L"/"R"); which earring HARDWARE a
# participant wore is a property of the participant and lives in the filenames
# of the window dataset. P4 and P7 were recorded on the first earring, everyone
# else on Earring2 -- worth surfacing, since a hardware difference is exactly
# the kind of thing that can masquerade as a food signature.
#: The COMPLETE mapping, written down rather than scanned: the window dataset
#: whose filenames it used to be read from is no longer in the tree.
_EARRING_FALLBACK = {"P4": "Earring", "P7": "Earring",
                     **{p: "Earring2" for p in
                        ("P2", "P3", "P5", "P8", "P9", "P10", "P11", "P12")}}

# The 34 channels, grouped for the picker. Every name here must appear in
# config.FEATURES; _check_feature_groups() below asserts the two agree so a
# channel appended upstream cannot silently vanish from the UI. That assertion
# runs at IMPORT time and takes the whole Flask app down when it fires -- which
# is the intended behaviour (a silently-missing channel would be worse), and is
# exactly what happened when the delay-coordinate channels were appended
# upstream on 2026-08-14.
FEATURE_GROUPS = [
    ("Accelerometer", ["acc_x", "acc_y", "acc_z", "acc_mag"]),
    ("Jerk", ["jerk_x", "jerk_y", "jerk_z", "jerk_mag"]),
    ("Position (drift-prone)", ["pos_x", "pos_y", "pos_z", "pos_mag"]),
    ("PPG raw", ["ppg_ir", "ppg_green"]),
    ("PPG wander removed", ["ppg_ir_no_wander", "ppg_green_no_wander",
                            "ppg_mag_no_wander"]),
    ("PPG wander + heartbeat removed",
     ["ppg_ir_no_heartbeat_and_wander", "ppg_green_no_heartbeat_and_wander",
      "ppg_mag_no_heartbeat_and_wander"]),
    ("Removed components (wander / heartbeat)",
     ["ppg_ir_wander", "ppg_green_wander", "ppg_ir_heartbeat", "ppg_green_heartbeat"]),
    ("Residual — jaw-force proxy",
     ["ppg_ir_residual", "ppg_green_residual", "ppg_residual_mag"]),
    ("IR vs green distance",
     ["ppg_irgreen_dist_nhw", "ppg_irgreen_dist_hb", "ppg_irgreen_dist_env"]),
    # Takens delay embedding of jerk_mag / pos_mag: the local shape of the
    # trajectory in phase space rather than its amplitude. `_vol` is the
    # attractor volume, `_spread` its radius.
    ("Phase-space geometry",
     ["jerk_delay_vol", "jerk_delay_spread", "pos_delay_vol", "pos_delay_spread"]),
]

# Channels whose importance should be read with suspicion, mirrored from
# config.py's note: pos_* are a double integral of noisy 50 Hz acceleration,
# and ppg_*_wander IS slow drift by definition, so both can encode "how far
# into the session is this" rather than anything about the food.
DRIFT_SUSPECT = {"pos_x", "pos_y", "pos_z", "pos_mag",
                 "ppg_ir_wander", "ppg_green_wander"}

# Defaults chosen so a chew clip actually yields a picture. A chew micro-window
# is CHEW_SEG_MS = 500 ms in the model, which at 50 Hz is 25 samples -- too few
# for an STFT with any frequency resolution. 1200 ms gives 60 samples, which at
# nperseg 24 / hop 2 is 19 frames, and zero-padding the FFT to 128 bins buys a
# smooth frequency axis out of a 24-sample window. Everything is then resampled
# onto a fixed grid so any two frames can be stacked, subtracted or blended.
DEFAULTS = {
    "n_chews": 10, "skip_chews": 0, "clip_ms": 1200,
    "nperseg": 24, "overlap": 0.9, "nfft": 128, "fmax": 15.0,
    "height": 64, "width": 64, "scale": "db",
    # Chewing is a 1-3 Hz rhythm, so that is the default band when the bandpass
    # is switched on; it is off by default because the unfiltered signal is what
    # the models actually see.
    "bandpass": False, "bp_lo": 1.0, "bp_hi": 3.0, "bp_order": 4,
    "bp_channels": "acc", "subject_norm": "none",
}
MAX_FRAMES = 900          # a 900-frame response is ~10 MB of uint16; past that
                          # the browser is the bottleneck, not the server
MAX_GRID = 160
SCALES = ["db", "linear", "power"]


def _check_feature_groups() -> None:
    grouped = [c for _, cs in FEATURE_GROUPS for c in cs]
    unknown = [c for c in grouped if c not in FEATURES]
    missing = [c for c in FEATURES if c not in grouped]
    if unknown or missing:
        raise AssertionError(
            f"FEATURE_GROUPS out of sync with config.FEATURES: "
            f"unknown={unknown} ungrouped={missing}")


_check_feature_groups()


# ---------------------------------------------------------------------------
# Block cache
# ---------------------------------------------------------------------------

class _Blocks:
    """The 120 (participant, ear, food) blocks, loaded once per process.

    Deliberately a lazy singleton rather than a module-level load: the .npz is
    76 MB and a Flask app that also serves a dozen static reports should not
    pay for it unless someone opens this page.
    """

    def __init__(self, path: str = CACHE_NPZ):
        with np.load(path, allow_pickle=True) as z:
            self._samples = z["samples"]
            self._ptr = z["ptr"]
            self._chews = z["chew_offsets_ms"]
            self._chew_ptr = z["chew_ptr"]
            self.participant = z["participant"].astype(str)
            self.device = z["device"].astype(str)
            self.food = z["food"].astype(str)
            self.t_start = z["t_start"]
        self.n = len(self._ptr) - 1
        self._index = {(p, d, f): i for i, (p, d, f)
                       in enumerate(zip(self.participant, self.device, self.food))}

    def channels(self, i: int) -> np.ndarray:
        """(9, T) raw channels for block i, in config.RAW_CHANNELS order."""
        return self._samples[self._ptr[i]:self._ptr[i + 1]].T

    def chews(self, i: int) -> np.ndarray:
        """Chew times in ms from the start of the block."""
        return self._chews[self._chew_ptr[i]:self._chew_ptr[i + 1]]

    def find(self, participant: str, side: str, food: str) -> int | None:
        return self._index.get((participant, side, food))


_BLOCKS: _Blocks | None = None


def blocks() -> _Blocks:
    global _BLOCKS
    if _BLOCKS is None:
        if not os.path.isfile(CACHE_NPZ):
            raise FileNotFoundError(
                f"no block cache at {CACHE_NPZ} -- build it with "
                "`python3 -m chewgram_2dcnn.fp.session --build`")
        _BLOCKS = _Blocks()
    return _BLOCKS


def _earrings() -> dict[str, str]:
    """participant -> earring hardware."""
    return dict(_EARRING_FALLBACK)


def catalog() -> dict:
    """Everything the picker needs: who, which ear, which food, which channel."""
    b = blocks()
    ear = _earrings()
    by_participant: dict[str, dict] = {}
    for i in range(b.n):
        p = b.participant[i]
        rec = by_participant.setdefault(p, {
            # "" not "?": the picker renders this verbatim next to the id, and
            # a question mark reads as an error rather than as missing metadata.
            "id": p, "earring": ear.get(p, ""), "sides": set(),
            "foods": set(), "chews": {},
        })
        rec["sides"].add(b.device[i])
        rec["foods"].add(b.food[i])
        rec["chews"][f"{b.device[i]}|{b.food[i]}"] = int(b.chews(i).size)

    parts = []
    for p in sorted(by_participant, key=lambda x: int(x[1:])):
        rec = by_participant[p]
        parts.append({
            "id": p, "earring": rec["earring"],
            "sides": sorted(rec["sides"]),
            "foods": [f for f in FOODS if f in rec["foods"]],
            "chews": rec["chews"],
        })
    return {
        "participants": parts,
        "sides": ["L", "R"],
        "foods": FOODS,
        "feature_groups": [{"group": g, "features": cs} for g, cs in FEATURE_GROUPS],
        "features": FEATURES,
        "drift_suspect": sorted(DRIFT_SUSPECT),
        "fs": FS,
        "defaults": DEFAULTS,
        "max_frames": MAX_FRAMES,
        "max_grid": MAX_GRID,
        "scales": SCALES,
        "n_blocks": b.n,
    }


# ---------------------------------------------------------------------------
# Clips -> spectrograms
# ---------------------------------------------------------------------------

# Raw column indices, for the channel groups the pre-STFT stages can target.
_RAW = list(C.RAW_CHANNELS)
BP_GROUPS = {
    "acc": [i for i, n in enumerate(_RAW) if n.startswith("acc_")],
    "ppg": [i for i, n in enumerate(_RAW) if n.startswith("ppg_")],
    "all": list(range(len(_RAW))),
}
# Per-participant statistics are computed over every block that participant has,
# so they are cached: the roster view asks for all ten participants at once and
# would otherwise re-walk 12 blocks per participant per request.
_PSTATS: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}


def bandpass_block(sig: np.ndarray, lo: float, hi: float, order: int,
                   cols: list[int]) -> np.ndarray:
    """Zero-phase Butterworth bandpass on selected RAW columns of a whole block.

    WHY THE WHOLE BLOCK AND NOT THE CLIP. Chewing sits near 1-3 Hz, and a 1.2 s
    clip is 60 samples at 50 Hz -- barely one period of a 1 Hz component. A
    filter applied to the clip cannot resolve the band it is asked to isolate; it
    would return edge transients. So the filter runs on the block's full
    7-minute signal and the clips are cut AFTERWARDS, which is also why this
    lives here rather than in the per-clip feature derivation.

    Zero-phase (sosfiltfilt) because a spectrogram of a phase-shifted signal puts
    the chew somewhere it did not happen; the filter must not move events in time.
    """
    from scipy.signal import butter, sosfiltfilt
    nyq = FS / 2.0
    lo = max(0.05, min(lo, nyq - 0.05))
    hi = max(lo + 0.05, min(hi, nyq - 0.01))
    out = sig.astype(np.float64, copy=True)
    sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    n = out.shape[1]
    # sosfiltfilt needs more samples than its padding length; a short block is
    # returned unfiltered with a warning rather than raising.
    if n <= 3 * (2 * order + 1):
        return sig.astype(np.float32)
    for c in cols:
        out[c] = sosfiltfilt(sos, out[c])
    return out.astype(np.float32)


def participant_stats(p: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(mean, std) per RAW channel for a participant, over all of their blocks."""
    key = (str(p), mode)
    if key in _PSTATS:
        return _PSTATS[key]
    b = blocks()
    idx = [i for i in range(b.n) if str(b.participant[i]) == str(p)]
    if not idx:
        z = np.zeros(len(_RAW), dtype=np.float64)
        return z, np.ones(len(_RAW), dtype=np.float64)
    # Pooled over the participant's blocks: concatenating is exact, whereas
    # averaging per-block means and stds is not (blocks differ in length 10k-33k).
    cat = np.concatenate([b.channels(i) for i in idx], axis=1)
    mu, sd = cat.mean(axis=1), cat.std(axis=1)
    out = (mu, np.where(sd > 1e-12, sd, 1.0))
    _PSTATS[key] = out
    return out


def normalise_block(sig: np.ndarray, p: str, mode: str) -> np.ndarray:
    """Z-score a block's RAW channels, per participant or per block.

    The nuisance this removes is real and measured: absolute PPG and
    accelerometer level is dominated by skin tone, earring fit and coupling, and
    those sat at the top of every feature-importance list in the prior audits.
    Two scopes, because they answer different questions:

      participant  one mean/std per channel per PERSON, pooled over all their
                   blocks. Cross-participant energy scales match, while any
                   difference BETWEEN that person's foods survives -- this is the
                   scope that makes the roster grid's shared display scale mean
                   something.
      block        one mean/std per channel per RECORDING. Also removes
                   between-food level differences within a person, so it is the
                   stricter control: whatever still separates foods after this is
                   shape, not amplitude.
    """
    if mode == "none":
        return sig
    if mode == "block":
        mu = sig.mean(axis=1)
        sd = sig.std(axis=1)
        sd = np.where(sd > 1e-12, sd, 1.0)
    else:
        mu, sd = participant_stats(p, mode)
    return ((sig - mu[:, None]) / sd[:, None]).astype(np.float32)


def chew_clips(block_idx: int, n_chews: int, skip: int, clip_ms: int,
               pre: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(k, 9, L) raw clips centred on the first `n_chews` chews, and their times.

    Chews are taken EARLIEST FIRST, which is the ordering the whole
    fading-chew question depends on: the first chews of a bite carry the crunch
    and the last ones carry mush, so "chew #1" must mean the same thing in
    every frame the page stacks.

    `pre` is the block's channels after the pre-STFT stages (bandpass, subject
    normalisation) have been applied to the WHOLE block. Clips must be cut from
    that, not filtered after cutting -- see bandpass_block for why.
    """
    b = blocks()
    raw = b.channels(block_idx) if pre is None else pre
    chews = np.sort(b.chews(block_idx))[skip:skip + n_chews]
    L = max(8, int(round(clip_ms / 1000.0 * FS)))
    total = raw.shape[1]
    if total < L or chews.size == 0:
        return np.empty((0, raw.shape[0], L), dtype=np.float32), np.empty(0)

    half = L // 2
    out = np.empty((chews.size, raw.shape[0], L), dtype=np.float32)
    for k, ms in enumerate(chews):
        mid = int(round(ms / 1000.0 * FS))
        lo = max(0, min(total - L, mid - half))
        out[k] = raw[:, lo:lo + L]
    return out, chews


def stft(y: np.ndarray, nperseg: int, hop: int, nfft: int,
         fmax: float, scale: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Magnitude STFT of one clip. Returns (z, freqs, frame_centres_ms).

    numpy-only (no scipy anywhere in this repo), Hann-windowed, zero-padded to
    `nfft` so a short window still gets a smooth frequency axis. The mean is
    removed first: raw PPG sits on a ~2e5 DC pedestal that is the LED operating
    point for that person on that day, and leaving it in would make bin 0 the
    only thing visible in every image.
    """
    y = np.asarray(y, dtype=np.float64)
    y = y - y.mean()
    if y.size < nperseg:
        return np.zeros((1, 1)), np.zeros(1), np.zeros(1)
    starts = np.arange(0, y.size - nperseg + 1, hop)
    win = np.hanning(nperseg)
    frames = np.stack([y[s:s + nperseg] * win for s in starts])
    mag = np.abs(np.fft.rfft(frames, n=nfft, axis=1))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / FS)
    keep = freqs <= fmax
    mag, freqs = mag[:, keep], freqs[keep]
    if scale == "linear":
        z = mag
    elif scale == "power":
        z = mag ** 2
    else:
        z = 20.0 * np.log10(mag + 1e-9)
    centres = (starts + nperseg / 2.0) / FS * 1000.0
    return z, freqs, centres


def _resize(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear resample of a 2-D array onto an (h, w) grid.

    A fixed grid is what makes every downstream operation possible: two chews
    of different people produce STFTs of the same shape only by luck, and
    stacking, subtracting or blending them requires identical dimensions.

    Orientation is (row=frequency, col=time) with row 0 the LOWEST frequency.
    imagelab_ops.render() flips vertically on the way to the canvas, which puts
    row 0 at the bottom -- i.e. low frequency at the bottom, the way a
    spectrogram is read. stft() returns the transpose of this, so callers must
    transpose before resizing; getting that backwards silently swaps the two
    axes against their own labels.
    """
    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 2 or a.size == 0:
        return np.zeros((h, w), dtype=np.float32)
    if a.shape == (h, w):
        return a
    src_r, src_c = a.shape
    ri = np.linspace(0, src_r - 1, h) if src_r > 1 else np.zeros(h)
    ci = np.linspace(0, src_c - 1, w) if src_c > 1 else np.zeros(w)
    r0 = np.floor(ri).astype(int); r1 = np.minimum(r0 + 1, src_r - 1); fr = (ri - r0)[:, None]
    c0 = np.floor(ci).astype(int); c1 = np.minimum(c0 + 1, src_c - 1); fc = (ci - c0)[None, :]
    top = a[r0][:, c0] * (1 - fc) + a[r0][:, c1] * fc
    bot = a[r1][:, c0] * (1 - fc) + a[r1][:, c1] * fc
    return (top * (1 - fr) + bot * fr).astype(np.float32)


def _pack(z: np.ndarray) -> tuple[str, float, float]:
    """Quantise one frame to base64 uint16, returning its own value range."""
    lo = float(np.nanmin(z)) if np.isfinite(z).any() else 0.0
    hi = float(np.nanmax(z)) if np.isfinite(z).any() else 1.0
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        span = 1.0
    u = np.clip((np.nan_to_num(z, nan=lo) - lo) / span, 0.0, 1.0)
    u16 = np.rint(u * 65535.0).astype("<u2")
    return base64.b64encode(u16.tobytes()).decode("ascii"), lo, hi


def _clean_selection(req: dict) -> dict:
    """Clamp every user-supplied number into a range that cannot break numpy."""
    d = dict(DEFAULTS)
    g = lambda k, cast, lo, hi: max(lo, min(hi, cast(req.get(k, d[k]))))  # noqa: E731
    out = {
        "n_chews": g("n_chews", int, 1, 60),
        "skip_chews": g("skip_chews", int, 0, 400),
        "clip_ms": g("clip_ms", int, 200, 8000),
        "nperseg": g("nperseg", int, 8, 256),
        "overlap": g("overlap", float, 0.0, 0.95),
        "nfft": g("nfft", int, 16, 1024),
        "fmax": g("fmax", float, 1.0, FS / 2.0),
        "height": g("height", int, 8, MAX_GRID),
        "width": g("width", int, 8, MAX_GRID),
        "scale": req.get("scale") if req.get("scale") in SCALES else d["scale"],
        # Pre-STFT stages. These change the SIGNAL, not the picture, so they are
        # part of the settings echoed back and part of what makes two frames
        # comparable.
        "bandpass": bool(req.get("bandpass")),
        "bp_lo": g("bp_lo", float, 0.05, FS / 2.0 - 0.1),
        "bp_hi": g("bp_hi", float, 0.1, FS / 2.0 - 0.01),
        "bp_order": g("bp_order", int, 1, 8),
        "bp_channels": (req.get("bp_channels")
                        if req.get("bp_channels") in BP_GROUPS else d["bp_channels"]),
        "subject_norm": (req.get("subject_norm")
                         if req.get("subject_norm") in ("none", "participant", "block")
                         else d["subject_norm"]),
    }
    if out["bp_hi"] <= out["bp_lo"]:
        out["bp_hi"] = min(FS / 2.0 - 0.01, out["bp_lo"] + 0.5)
    clip_samples = int(round(out["clip_ms"] / 1000.0 * FS))
    out["nperseg"] = min(out["nperseg"], max(8, clip_samples))
    out["nfft"] = max(out["nfft"], out["nperseg"])
    out["hop"] = max(1, int(round(out["nperseg"] * (1.0 - out["overlap"]))))
    return out


def frames(req: dict) -> dict:
    """Build every requested (participant, ear, food, feature, chew) frame.

    The selection is a full cross product on purpose -- "P2 and P5, both ears,
    all six foods, acc_z" is one request -- because the comparisons this page
    exists for (this food against that food, this ear against that ear) are
    only meaningful when every image in the comparison came from identical STFT
    settings.
    """
    b = blocks()
    ear = _earrings()
    opt = _clean_selection(req)

    participants = [p for p in (req.get("participants") or [])
                    if p in set(b.participant.tolist())]
    sides = [s for s in (req.get("sides") or []) if s in ("L", "R")]
    foods = [f for f in (req.get("foods") or []) if f in FOODS]
    feats = [f for f in (req.get("features") or []) if f in FEATURES]
    if not (participants and sides and foods and feats):
        return {"error": "select at least one participant, ear, food and feature"}

    n_cells = len(participants) * len(sides) * len(foods)
    total = n_cells * len(feats) * opt["n_chews"]
    if total > MAX_FRAMES:
        return {"error": f"{total} frames requested, limit is {MAX_FRAMES}. "
                         f"Narrow the selection or lower 'chews'."}

    feat_idx = FEAT.feature_indices(feats)
    out_frames, warnings = [], []
    freqs_out: list[float] = []
    times_out: list[float] = []
    gmin, gmax = float("inf"), float("-inf")

    for p in participants:
        for side in sides:
            for food in foods:
                bi = b.find(p, side, food)
                if bi is None:
                    warnings.append(f"no block for {p} {side} {food}")
                    continue
                # PRE-STFT STAGES, on the whole block, in this order: bandpass
                # first (it needs the raw units and the full duration), then the
                # z-score (which would otherwise be undone by the filter removing
                # the mean it was computed against).
                pre = None
                if opt["bandpass"] or opt["subject_norm"] != "none":
                    pre = b.channels(bi)
                    if opt["bandpass"]:
                        pre = bandpass_block(pre, opt["bp_lo"], opt["bp_hi"],
                                             opt["bp_order"], BP_GROUPS[opt["bp_channels"]])
                    if opt["subject_norm"] != "none":
                        pre = normalise_block(pre, p, opt["subject_norm"])
                raw, chew_ms = chew_clips(bi, opt["n_chews"], opt["skip_chews"],
                                          opt["clip_ms"], pre=pre)
                if raw.shape[0] == 0:
                    warnings.append(f"{p} {side} {food}: no chews in range")
                    continue
                # All 34 channels for all clips in one vectorised pass, then
                # sliced -- deriving them per feature would repeat the double
                # integration once per requested channel.
                full = FEAT.build_features(raw, FS)[:, feat_idx]
                for ci in range(full.shape[0]):
                    for fi, fname in enumerate(feats):
                        z, fr, tc = stft(full[ci, fi], opt["nperseg"], opt["hop"],
                                         opt["nfft"], opt["fmax"], opt["scale"])
                        if not freqs_out:
                            freqs_out = [round(float(v), 3) for v in fr]
                            times_out = [round(float(v), 1) for v in tc]
                        # stft() is (time, freq); the image grid is (freq, time).
                        grid = _resize(z.T, opt["height"], opt["width"])
                        data, lo, hi = _pack(grid)
                        gmin, gmax = min(gmin, lo), max(gmax, hi)
                        out_frames.append({
                            "key": f"{p}|{side}|{food}|{fname}|{ci}",
                            "participant": p, "side": side, "earring": ear.get(p, "?"),
                            "food": food, "feature": fname, "chew": ci,
                            "chew_index": int(opt["skip_chews"] + ci),
                            "chew_ms": round(float(chew_ms[ci]), 1),
                            "vmin": round(lo, 4), "vmax": round(hi, 4),
                            "drift_suspect": fname in DRIFT_SUSPECT,
                            "data": data,
                        })

    if not out_frames:
        return {"error": "nothing matched that selection", "warnings": warnings}
    if not np.isfinite(gmin):
        gmin, gmax = 0.0, 1.0

    return {
        "grid": {"h": opt["height"], "w": opt["width"]},
        "settings": {k: v for k, v in opt.items()},
        "unit": {"db": "dB", "linear": "|X|", "power": "|X|²"}[opt["scale"]],
        "freqs": freqs_out, "times_ms": times_out,
        "f_lo": freqs_out[0] if freqs_out else 0.0,
        "f_hi": freqs_out[-1] if freqs_out else 0.0,
        "t_lo": times_out[0] if times_out else 0.0,
        "t_hi": times_out[-1] if times_out else 0.0,
        "global_min": round(float(gmin), 4), "global_max": round(float(gmax), 4),
        "count": len(out_frames),
        "warnings": warnings,
        "frames": out_frames,
    }


if __name__ == "__main__":
    cat = catalog()
    print(f"{cat['n_blocks']} blocks, {len(cat['participants'])} participants, "
          f"{len(cat['features'])} features")
    r = frames({"participants": ["P2"], "sides": ["L"], "foods": ["beef"],
                "features": ["acc_z", "ppg_ir_residual"], "n_chews": 10})
    print(f"{r['count']} frames, grid {r['grid']}, "
          f"{r['f_lo']}-{r['f_hi']} Hz, range {r['global_min']}..{r['global_max']} {r['unit']}")

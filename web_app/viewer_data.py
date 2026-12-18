"""Data layer for /signal-viewer — the participant x device signal viewer.

Reads pipeline stage 1 (`data/processed_data/Study_data_P#/stage_1/
<session>_resampled_with_filter.txt`): one row per 50 Hz sample, with the raw
PPG/ACC columns, the filtered PPG columns added by pipeline/add_filter.py, and
the food label. Chew ticks come from the upstream tick files through
analysis_data, so this module never re-implements the tap alignment.

Three things drive the shape of everything below.

GAPS ARE REAL AND MUST NOT BE BRIDGED. Stage 1 deliberately leaves BLE dropouts
and device reboots as holes in `unix_ms` rather than interpolating over them
(P2_Earring2_L, for instance, has one 16.5 s hole in an otherwise perfect 20 ms
grid). Every slice returned here is therefore split into CONTIGUOUS SEGMENTS at
the same 200 ms threshold the pipeline uses (create_session_data.MAX_GAP_MS),
and each segment is windowed, transformed and drawn on its own. An STFT run
across a hole would put a broadband smear in the picture at a time when the
device was not recording, and it would be indistinguishable from a real event.

THE SPECTROGRAM IS RESAMPLED ONTO THE DISPLAY AXIS HERE, NOT IN THE BROWSER.
The frequency axis can be linear, log, mel, Bark or ERB, and every one of those
compresses the top of the band. Picking the nearest FFT bin per display row --
what a naive warp does -- drops whole bins wherever the display is coarser than
the transform, so a narrow peak flickers in and out as the view is panned.
`_warp_bands` integrates the power spectrum across each display band's true
frequency interval instead, which is exact in both directions: it averages when
the band is wider than a bin and interpolates when it is narrower.

LEVELS ARE SENT AS dB, NOT AS COLOURS. The client owns gain, dynamic range,
gamma and colour map, so those four controls redraw from data already in the
browser with no round trip. dB is quantised to uint16 over the panel's own
range (~0.002 dB per step, i.e. lossless for display) and base64'd, because the
JSON encoding of the same matrix is ~4x the bytes and the page redraws on every
pan.
"""
from __future__ import annotations

import base64
import csv
import glob
import hashlib
import os
import re
from collections import OrderedDict

import numpy as np

import analysis_data

FS = 50                     # Hz — stage 1 is resampled onto a fixed 20 ms grid
NYQUIST = FS / 2.0

# Same threshold pipeline/02_label_projection/create_session_data uses to refuse
# to interpolate. Two samples further apart than this are not neighbours.
MAX_GAP_MS = 200.0

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "ml_data", "viewer_cache")

# Chew ticks come from the stage-2 per-food records, which carry `chew_times_ms`
# already in absolute unix ms -- the pipeline's own tap alignment, written to
# disk. This used to re-derive them by importing
# `pipeline.02_label_projection.add_chew_count.*` and calling it live. That
# module path no longer exists (stage 2 was reorganised into
# stage0_clean/stage1_resample/stage2_dataset), the import raised, the helper
# swallowed the exception, and every panel silently drew an empty chew rail.
# Reading the product instead of re-running the producer cannot break that way,
# and when it does find nothing it says so -- see `chew_source` below.
SESSION_DS = os.path.join(analysis_data.STAGE1_ROOT, "session_dataset_v2")

# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------
# `col` is the stage-1 column; a channel with col=None is derived in `derive`.
CHANNELS = OrderedDict([
    ("ppg_ir",    {"label": "PPG IR",    "unit": "counts", "group": "PPG",
                   "col": "ppg_ir"}),
    ("ppg_green", {"label": "PPG green", "unit": "counts", "group": "PPG",
                   "col": "ppg_green"}),
    ("acc_x",     {"label": "ACC X",     "unit": "m/s²",   "group": "Accelerometer",
                   "col": "acc_x"}),
    ("acc_y",     {"label": "ACC Y",     "unit": "m/s²",   "group": "Accelerometer",
                   "col": "acc_y"}),
    ("acc_z",     {"label": "ACC Z",     "unit": "m/s²",   "group": "Accelerometer",
                   "col": "acc_z"}),
    ("acc_mag",   {"label": "ACC magnitude", "unit": "m/s²", "group": "Accelerometer",
                   "col": None}),
    ("ppg_ir_no_wander", {"label": "PPG IR · wander removed", "unit": "counts",
                          "group": "PPG (filtered)", "col": "ppg_ir_no_wander"}),
    ("ppg_green_no_wander", {"label": "PPG green · wander removed", "unit": "counts",
                             "group": "PPG (filtered)", "col": "ppg_green_no_wander"}),
    ("ppg_ir_no_heartbeat_and_wander",
     {"label": "PPG IR · wander + heartbeat removed", "unit": "counts",
      "group": "PPG (filtered)", "col": "ppg_ir_no_heartbeat_and_wander"}),
    ("ppg_green_no_heartbeat_and_wander",
     {"label": "PPG green · wander + heartbeat removed", "unit": "counts",
      "group": "PPG (filtered)", "col": "ppg_green_no_heartbeat_and_wander"}),
    ("temperature", {"label": "Temperature", "unit": "°C", "group": "Other",
                     "col": "temperature"}),
])

# The five the page opens on, in the order they stack.
DEFAULT_CHANNELS = ["ppg_ir", "ppg_green", "acc_x", "acc_y", "acc_z"]

_FILE_COLS = [c["col"] for c in CHANNELS.values() if c["col"]]


def channel_groups() -> list[dict]:
    """CHANNELS folded into the picker's groups, order preserved."""
    out: "OrderedDict[str, list]" = OrderedDict()
    for key, meta in CHANNELS.items():
        out.setdefault(meta["group"], []).append(
            {"key": key, "label": meta["label"], "unit": meta["unit"]})
    return [{"group": g, "channels": cs} for g, cs in out.items()]


# ---------------------------------------------------------------------------
# Session discovery and loading
# ---------------------------------------------------------------------------

def sessions() -> list[dict]:
    """Every stage-1 session, as participant x device rows.

    Filename-only: this is called on every page load and must not touch 36
    150k-row files to answer it.
    """
    out = []
    for s in analysis_data.stage1_sessions():
        out.append({"id": s["id"], "participant": s["participant"],
                    "device": s["device"], "side": s["side"]})
    return out


def _chew_events(session_id: str) -> tuple[np.ndarray, str]:
    """(absolute chew times, provenance). The provenance string is not decoration:
    an empty rail and a broken rail look identical on screen, so the reason
    travels with the data and the page prints it."""
    pid = session_id.split("_")[0]
    pat = os.path.join(SESSION_DS, f"Study_data_{pid}__*.npz")
    files = sorted(glob.glob(pat))
    if not files:
        return (np.zeros(0, np.int64),
                f"no stage-2 records matched session_dataset_v2/Study_data_{pid}__*.npz "
                f"— run stage 2 for this participant")
    got, missing = [], []
    for f in files:
        try:
            with np.load(f, allow_pickle=True) as z:
                if "chew_times_ms" in z.files:
                    got.append(np.asarray(z["chew_times_ms"], dtype=np.float64))
                else:
                    missing.append(os.path.basename(f))
        except (OSError, ValueError) as e:
            missing.append(f"{os.path.basename(f)} ({e.__class__.__name__})")
    if not got:
        return (np.zeros(0, np.int64),
                f"{len(files)} stage-2 record(s) for {pid} carry no chew_times_ms")
    ev = np.sort(np.concatenate(got)).astype(np.int64)
    src = f"{len(got)} stage-2 food record(s) in session_dataset_v2"
    if missing:
        src += f"; {len(missing)} without chew_times_ms ({', '.join(missing[:3])})"
    return ev, src


def _cache_path(path: str, session_id: str) -> str:
    # mtime in the key: re-running the pipeline over a session invalidates the
    # cache instead of silently serving the previous run's samples.
    st = os.stat(path)
    key = hashlib.sha1(
        f"{session_id}|{st.st_mtime_ns}|{st.st_size}|v2".encode()).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{session_id}_{key}.npz")


_MEM: "OrderedDict[str, dict]" = OrderedDict()
# Two, not more: the largest session on disk is 355 MB of CSV and ~150 MB once
# parsed, and two is what the common comparison needs -- the left and right
# earring of the same participant.
_MEM_MAX = 2


def load(session_id: str) -> dict:
    """One session as continuous arrays. Memory-cached, then .npz-cached."""
    if session_id in _MEM:
        _MEM.move_to_end(session_id)
        return _MEM[session_id]

    if not re.fullmatch(r"P\d+_Earring2?_[LR]", session_id or ""):
        raise KeyError(f"bad session id {session_id!r}")
    path = analysis_data.stage1_path(session_id)
    if not os.path.isfile(path):
        raise KeyError(f"no stage-1 file for {session_id!r}")

    cache = _cache_path(path, session_id)
    if os.path.exists(cache):
        with np.load(cache, allow_pickle=True) as z:
            sess = {k: z[k] for k in z.files}
        sess["label_names"] = [str(x) for x in sess["label_names"]]
        sess["chew_source"] = str(sess["chew_source"])
    else:
        sess = _read_stage1(path)
        sess["chew_ms"], sess["chew_source"] = _chew_events(session_id)
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez_compressed(cache, **{**sess,
                                      "label_names": np.array(sess["label_names"],
                                                              dtype=object),
                                      "chew_source": np.array(sess["chew_source"])})

    sess["id"] = session_id
    _MEM[session_id] = sess
    while len(_MEM) > _MEM_MAX:
        _MEM.popitem(last=False)
    return sess


def _read_stage1(path: str) -> dict:
    """Stage-1 CSV -> arrays. pandas when it is installed, csv when it is not.

    Both paths produce the same dict; the difference is only how long the one
    cold read takes. It matters more than it looks: the largest session on disk
    is 355 MB / 1.7 M rows, and the pure-Python reader spends most of that time
    holding ~24 M small strings in memory at once -- 4.5 minutes on this
    machine, largely paging. pandas' C parser does it in seconds and never
    materialises the rows. The fallback is kept because pandas is not a hard
    dependency of this page and a small session parses fine either way.
    """
    try:
        import pandas as pd
    except ImportError:
        return _read_stage1_csv(path)

    use = ["unix_ms", "label"] + _FILE_COLS
    df = pd.read_csv(path, usecols=lambda c: c in use)
    if "unix_ms" not in df.columns:
        raise ValueError(f"{os.path.basename(path)} has no unix_ms column")
    df = df.sort_values("unix_ms", kind="stable").drop_duplicates("unix_ms")

    out: dict = {"t_ms": df["unix_ms"].to_numpy(np.int64)}
    n = len(df)
    for col in _FILE_COLS:
        out[col] = (pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
                    if col in df.columns else np.full(n, np.nan, np.float32))
    if "label" in df.columns:
        labs = (df["label"].fillna(analysis_data.IDLE).astype(str).str.strip()
                .replace("", analysis_data.IDLE).tolist())
    else:
        labs = [analysis_data.IDLE] * n
    return _finish_labels(out, labs)


def _read_stage1_csv(path: str) -> dict:
    """The pandas-free path. Correct, and fine for anything but the giants."""
    with open(path, newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        rows = list(rd)
    idx = {name: i for i, name in enumerate(hdr)}
    if "unix_ms" not in idx:
        raise ValueError(f"{os.path.basename(path)} has no unix_ms column")

    t = _col(rows, idx["unix_ms"], np.int64)
    order = np.argsort(t, kind="stable")
    t = t[order]
    keep = np.concatenate(([True], np.diff(t) > 0))     # drop duplicate stamps

    out: dict = {"t_ms": t[keep]}
    for col in _FILE_COLS:
        if col in idx:
            v = _col(rows, idx[col], np.float64)
            out[col] = v[order][keep].astype(np.float32)
        else:
            out[col] = np.full(int(keep.sum()), np.nan, dtype=np.float32)

    if "label" in idx:
        li = idx["label"]
        labs = [(rows[i][li] or "").strip() or analysis_data.IDLE for i in order]
        labs = [l for l, k in zip(labs, keep) if k]
    else:
        labs = [analysis_data.IDLE] * int(keep.sum())
    return _finish_labels(out, labs)


def _finish_labels(out: dict, labs: list) -> dict:
    """Food labels as an index + a name table, so the .npz stays numeric."""
    names = list(dict.fromkeys(labs))
    lut = {nm: i for i, nm in enumerate(names)}
    out["label_idx"] = np.fromiter((lut[l] for l in labs), dtype=np.int16,
                                   count=len(labs))
    out["label_names"] = names
    return out


def _col(rows: list, i: int, dtype) -> np.ndarray:
    """One CSV column as `dtype`, converted in bulk.

    numpy parses a list of strings in C; the fallback exists only for a column
    with a blank or an unparseable field in it, which numpy refuses wholesale.
    """
    vals = [r[i] for r in rows]
    try:
        return np.array(vals, dtype=dtype)
    except ValueError:
        if np.issubdtype(dtype, np.integer):
            return np.fromiter((_i(v) for v in vals), dtype=dtype, count=len(vals))
        return np.fromiter((_f(v) for v in vals), dtype=dtype, count=len(vals))


def _f(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def _i(s: str) -> int:
    try:
        return int(s)
    except (TypeError, ValueError):
        return 0


def derive(sess: dict, channel: str) -> np.ndarray:
    """One channel as float64, computing the derived ones."""
    meta = CHANNELS.get(channel)
    if meta is None:
        raise KeyError(f"unknown channel {channel!r}")
    if meta["col"]:
        return sess[meta["col"]].astype(np.float64)
    if channel == "acc_mag":
        return np.sqrt(sess["acc_x"].astype(np.float64) ** 2
                       + sess["acc_y"].astype(np.float64) ** 2
                       + sess["acc_z"].astype(np.float64) ** 2)
    raise KeyError(f"no rule to derive {channel!r}")


# ---------------------------------------------------------------------------
# Gaps and segments
# ---------------------------------------------------------------------------

def segment_bounds(t: np.ndarray, max_gap_ms: float = MAX_GAP_MS) -> np.ndarray:
    """[[lo, hi), ...] index pairs of the contiguous runs in `t`."""
    if t.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    brk = np.flatnonzero(np.diff(t) > max_gap_ms) + 1
    lo = np.concatenate(([0], brk))
    hi = np.concatenate((brk, [t.size]))
    return np.stack([lo, hi], axis=1)


def gaps(sess: dict, t0: int | None = None, t1: int | None = None) -> list[dict]:
    """The holes themselves, as {t0, t1, ms} — drawn as no-data bands."""
    t = sess["t_ms"]
    d = np.diff(t)
    out = []
    for i in np.flatnonzero(d > MAX_GAP_MS):
        a, b = int(t[i]), int(t[i + 1])
        if t0 is not None and b < t0:
            continue
        if t1 is not None and a > t1:
            continue
        out.append({"t0": a, "t1": b, "ms": b - a})
    return out


def label_spans(sess: dict) -> list[dict]:
    """Contiguous food runs. Split at gaps too, so a band never spans a hole."""
    idx, t = sess["label_idx"], sess["t_ms"]
    names = sess["label_names"]
    out = []
    for lo, hi in segment_bounds(t):
        seg = idx[lo:hi]
        if seg.size == 0:
            continue
        edges = np.flatnonzero(np.diff(seg)) + 1
        starts = np.concatenate(([0], edges))
        ends = np.concatenate((edges, [seg.size]))
        for s, e in zip(starts, ends):
            out.append({"food": str(names[seg[s]]),
                        "t0": int(t[lo + s]), "t1": int(t[lo + e - 1])})
    return out


def _slice(sess: dict, t0: int, t1: int) -> tuple[int, int]:
    t = sess["t_ms"]
    lo = int(np.searchsorted(t, t0, side="left"))
    hi = int(np.searchsorted(t, t1, side="right"))
    return lo, hi


# ---------------------------------------------------------------------------
# Session summary (the header, the minimap, the food ribbon, the chew rail)
# ---------------------------------------------------------------------------

def summary(session_id: str, overview_points: int = 1400,
            overview_channel: str = "acc_mag") -> dict:
    sess = load(session_id)
    t = sess["t_ms"]
    if t.size == 0:
        raise ValueError(f"{session_id} has no samples")
    y = derive(sess, overview_channel)
    segs = []
    for lo, hi in segment_bounds(t):
        share = max(8, int(overview_points * (hi - lo) / t.size))
        segs.append(_minmax(t[lo:hi], y[lo:hi], share))
    chew = sess["chew_ms"]
    return {
        "id": session_id,
        "fs": FS,
        "nyquist": NYQUIST,
        "t_start": int(t[0]),
        "t_end": int(t[-1]),
        "n_samples": int(t.size),
        "duration_ms": int(t[-1] - t[0]),
        "n_chews": int(chew.size),
        "chews": chew.tolist(),
        "chew_source": str(sess.get("chew_source", "")),
        "spans": label_spans(sess),
        "gaps": gaps(sess),
        "overview": {"channel": overview_channel, "segments": segs},
        "max_gap_ms": MAX_GAP_MS,
    }


def _minmax(t: np.ndarray, y: np.ndarray, max_points: int) -> dict:
    """Min/max decimation of one contiguous run.

    A chew is a 2-3 sample spike. Plain striding drops it at any zoomed-out
    scale, which is exactly the scale at which someone is looking for it, so
    each output bucket contributes its extremes in the order they occurred.
    Below the budget the real samples are returned untouched.
    """
    n = t.size
    if n == 0:
        return {"t0": 0, "t1": 0, "n": 0, "t": [], "y": [], "decimated": False}
    if n <= max_points:
        return {"t0": int(t[0]), "t1": int(t[-1]), "n": n,
                "t": t.tolist(),
                "y": [None if not np.isfinite(v) else round(float(v), 5) for v in y],
                "decimated": False}
    buckets = max(1, max_points // 2)
    edges = np.linspace(0, n, buckets + 1).astype(np.int64)
    ts: list[int] = []
    ys: list = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = y[a:b]
        finite = np.isfinite(seg)
        if not finite.any():
            ts.append(int(t[a])); ys.append(None)
            continue
        masked = np.where(finite, seg, np.nan)
        lo = int(np.nanargmin(masked))
        hi = int(np.nanargmax(masked))
        for k in sorted({lo, hi}):
            ts.append(int(t[a + k]))
            ys.append(round(float(seg[k]), 5))
    return {"t0": int(t[0]), "t1": int(t[-1]), "n": n,
            "t": ts, "y": ys, "decimated": True}


# ---------------------------------------------------------------------------
# 1-D traces
# ---------------------------------------------------------------------------

def series(session_id: str, channels: list[str], t0: int, t1: int,
           max_points: int = 3000) -> dict:
    sess = load(session_id)
    t = sess["t_ms"]
    lo, hi = _slice(sess, t0, t1)
    tt = t[lo:hi]
    bounds = segment_bounds(tt)

    out = []
    for ch in channels:
        y = derive(sess, ch)[lo:hi]
        segs = []
        for a, b in bounds:
            share = max(16, int(max_points * (b - a) / max(1, tt.size)))
            segs.append(_minmax(tt[a:b], y[a:b], share))
        fin = y[np.isfinite(y)]
        stats = ({"min": float(fin.min()), "max": float(fin.max()),
                  "mean": float(fin.mean()), "rms": float(np.sqrt((fin ** 2).mean())),
                  "std": float(fin.std()), "n": int(fin.size)}
                 if fin.size else None)
        meta = CHANNELS[ch]
        out.append({"channel": ch, "label": meta["label"], "unit": meta["unit"],
                    "segments": segs, "stats": stats,
                    "n_samples": int(y.size)})
    return {"session": session_id, "fs": FS,
            "t0": int(tt[0]) if tt.size else t0,
            "t1": int(tt[-1]) if tt.size else t1,
            "n_samples": int(tt.size), "series": out}


# ---------------------------------------------------------------------------
# Frequency scales
# ---------------------------------------------------------------------------
# Every scale is a monotone warp of Hz. The display's rows are equally spaced in
# WARPED units, so the band edges are computed there and inverted back to Hz.
#
# A caveat the page states out loud: these signals are sampled at 50 Hz, so the
# whole axis is 0-25 Hz. Mel, Bark and ERB are near-linear that low -- they were
# designed to compress kilohertz -- and over 0-25 Hz they deviate from a linear
# axis by ~1%. `scale_report` measures that deviation and returns it, rather
# than letting the page imply a difference that is not there. `log` is the scale
# that actually expands the chew band.

SCALES = ["linear", "log", "mel", "bark", "erb"]

# log10(0) is -inf, so the log axis needs a floor. 0.02 Hz is one 50 s period --
# below anything a 50 Hz recording of a meal can resolve.
LOG_FLOOR_HZ = 0.02


def _scale_fwd(scale: str, f):
    f = np.asarray(f, dtype=np.float64)
    if scale == "log":
        return np.log10(np.maximum(f, LOG_FLOOR_HZ))
    if scale == "mel":                          # O'Shaughnessy
        return 2595.0 * np.log10(1.0 + f / 700.0)
    if scale == "bark":                         # Traunmüller (1990)
        return 26.81 * f / (1960.0 + f) - 0.53
    if scale == "erb":                          # Glasberg & Moore (1990)
        return 21.4 * np.log10(1.0 + 0.00437 * f)
    return f


def _scale_inv(scale: str, s):
    s = np.asarray(s, dtype=np.float64)
    if scale == "log":
        return np.power(10.0, s)
    if scale == "mel":
        return 700.0 * (np.power(10.0, s / 2595.0) - 1.0)
    if scale == "bark":
        a = s + 0.53
        return 1960.0 * a / np.maximum(26.81 - a, 1e-9)
    if scale == "erb":
        return (np.power(10.0, s / 21.4) - 1.0) / 0.00437
    return s


def _band_edges(scale: str, fmin: float, fmax: float, bands: int) -> np.ndarray:
    lo = max(fmin, LOG_FLOOR_HZ) if scale == "log" else fmin
    s = np.linspace(_scale_fwd(scale, lo), _scale_fwd(scale, fmax), bands + 1)
    e = _scale_inv(scale, s)
    e[0], e[-1] = lo, fmax                      # exact ends, no float drift
    return np.maximum.accumulate(e)             # monotone even at float limits


def scale_report(scale: str, fmin: float, fmax: float) -> dict:
    """How far this scale actually bends the axis over [fmin, fmax].

    Returned so the page can say "mel is 0.6% from linear here" instead of
    offering five scales that look identical and explaining none of them.
    """
    f = np.linspace(max(fmin, LOG_FLOOR_HZ), fmax, 512)
    s = _scale_fwd(scale, f)
    if s[-1] == s[0]:
        return {"scale": scale, "max_dev_pct": 0.0, "linear_like": True}
    norm = (s - s[0]) / (s[-1] - s[0])
    lin = (f - f[0]) / (f[-1] - f[0])
    dev = float(np.max(np.abs(norm - lin)) * 100.0)
    return {"scale": scale, "max_dev_pct": round(dev, 2), "linear_like": dev < 3.0}


# ---------------------------------------------------------------------------
# STFT
# ---------------------------------------------------------------------------

WINDOWS = ["hann", "hamming", "blackman", "blackmanharris", "rect"]
DETRENDS = ["none", "mean", "linear"]

NPERSEG_CHOICES = [16, 32, 64, 128, 256, 512, 1024, 2048]
QUANT_SPAN_DB = 160.0       # dB kept below the panel peak before quantising

# Resolution ceilings. The page asks for one cell per DEVICE pixel of the panel
# it is about to draw into -- anything less is upscaled by the browser and reads
# as a soft picture, which on a spectrogram is indistinguishable from a genuinely
# smeared transform. These are the limits on that request.
#
# CELL_BUDGET is the joint one, and it binds before either of the others: a
# 3,000-column panel at 2,048 bands is 6.1 M cells, 12 MB on the wire before
# base64. Past the budget BANDS is trimmed rather than columns, because a band
# finer than the transform's own resolution was interpolation anyway (see the
# note this emits) while a dropped column is time that is simply not drawn.
MAX_BANDS = 2048
MAX_COLS = 8000
CELL_BUDGET = 9_000_000
COL_OVERSHOOT = 1.4


def _window_vec(kind: str, n: int) -> np.ndarray:
    if kind == "rect":
        return np.ones(n)
    if kind == "hamming":
        return np.hamming(n)
    if kind == "blackman":
        return np.blackman(n)
    if kind == "blackmanharris":
        k = np.arange(n) * (2.0 * np.pi / max(1, n - 1))
        return (0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k)
                - 0.01168 * np.cos(3 * k))
    return np.hanning(n)


def _auto_nperseg(n: int) -> int:
    """Default window for a view of `n` samples.

    A sixteenth of the view, rounded to a power of two and capped at 512. The
    cap is the chew band talking: 512 at 50 Hz is 0.098 Hz resolution, which
    separates a 1.2 Hz chew rhythm from its 2.4 Hz harmonic, and going wider
    buys resolution nobody is reading while smearing 10 s of time into one
    column.
    """
    if n < 32:
        return 16
    target = min(512.0, n / 16.0)
    p = int(round(np.log2(max(2.0, target))))
    return int(min(512, max(16, 2 ** p)))


def _detrend_frames(frames: np.ndarray, mode: str) -> np.ndarray:
    """Per-frame detrend, matching scipy.signal.spectrogram's convention.

    Default is 'mean' because PPG IR sits on a ~2e5 count DC offset while the
    chew signal is ~1e2: left in, the DC bin is 60 dB above everything and its
    window leakage buries the band the panel exists to show.
    """
    if mode == "none":
        return frames
    if mode == "linear":
        n = frames.shape[1]
        x = np.arange(n, dtype=np.float64)
        x = x - x.mean()
        denom = float((x * x).sum()) or 1.0
        slope = (frames * x).sum(axis=1, keepdims=True) / denom
        return frames - frames.mean(axis=1, keepdims=True) - slope * x
    return frames - frames.mean(axis=1, keepdims=True)


def _psd_chunk(y: np.ndarray, starts: np.ndarray, nperseg: int, nfft: int,
               win: np.ndarray, detrend: str, fs: float) -> np.ndarray:
    """One-sided PSD (units²/Hz) for these frames, Welch's density scaling.

    Density, not the raw magnitude the older pages used: |X|² alone scales with
    the window length, so changing the window length would move every colour on
    the panel even though the signal had not changed. Dividing by fs·Σw² takes
    that out, and the dB axis then means the same thing at every setting.
    """
    scale = 1.0 / (fs * float((win * win).sum()))
    frames = y[starts[:, None] + np.arange(nperseg)[None, :]]
    frames = _detrend_frames(frames, detrend) * win
    spec = np.abs(np.fft.rfft(frames, n=nfft, axis=1)) ** 2 * scale
    # one-sided: everything but DC and (for even nfft) Nyquist doubles
    spec[:, 1:-1 if nfft % 2 == 0 else None] *= 2.0
    return spec


def _analyse(y: np.ndarray, starts: np.ndarray, nperseg: int, nfft: int,
             win: np.ndarray, detrend: str, df: float, edges: np.ndarray,
             freqs: np.ndarray, band: np.ndarray, overlays: bool,
             fs: float = FS):
    """dB on the display bands, plus the two overlay tracks, frame by frame.

    Chunked over frames because the intermediate is the wide one: a 4096-sample
    window zero-padded x8 has 16k bins, and materialising 1,800 frames of that
    at once is a quarter of a gigabyte for a matrix that is about to be reduced
    to 256 rows.
    """
    nb = starts.size
    db = np.empty((nb, edges.size - 1), dtype=np.float64)
    cen = np.full(nb, np.nan) if overlays else None
    pk = np.zeros(nb) if overlays else None
    step = max(1, int(4_000_000 // max(1, nfft // 2 + 1)))
    for a in range(0, nb, step):
        s = starts[a:a + step]
        P = _psd_chunk(y, s, nperseg, nfft, win, detrend, fs)
        db[a:a + s.size] = 10.0 * np.log10(np.maximum(_warp_bands(P, df, edges), 1e-30))
        if overlays:
            Pk, fk = P[:, band], freqs[band]
            tot = Pk.sum(axis=1)
            cen[a:a + s.size] = np.where(
                tot > 0, (Pk * fk).sum(axis=1) / np.maximum(tot, 1e-30), np.nan)
            pk[a:a + s.size] = _peak_track(Pk, fk)
    return db, cen, pk


def _warp_bands(P: np.ndarray, df: float, edges: np.ndarray) -> np.ndarray:
    """Resample the linear-bin PSD onto display bands by exact area.

    The PSD is piecewise constant over each bin's [f-df/2, f+df/2], so its
    integral is a straight line inside every bin: interpolating the cumulative
    integral at the two band edges and dividing by the band's width is exact,
    and it behaves correctly in BOTH directions -- averaging when a display band
    spans several bins (no bin is skipped, so a narrow peak cannot flicker as
    the view pans) and interpolating when the band is narrower than a bin.
    """
    nb = P.shape[1]
    C = np.zeros((P.shape[0], nb + 1), dtype=np.float64)
    np.cumsum(P * df, axis=1, out=C[:, 1:])
    lin0 = -0.5 * df                                     # left edge of bin 0
    x = np.clip(edges, lin0, lin0 + nb * df)
    pos = (x - lin0) / df
    i = np.clip(np.floor(pos).astype(np.int64), 0, nb - 1)
    frac = pos - i
    Cx = C[:, i] * (1.0 - frac) + C[:, i + 1] * frac
    width = np.maximum(np.diff(x), 1e-12)
    return np.diff(Cx, axis=1) / width


def spectrogram(session_id: str, channel: str, t0: int, t1: int, *,
                nperseg: int | None = None, overlap: float | None = None,
                hop: int | None = None, nfft_mult: int = 1,
                window: str = "hann", detrend: str = "mean",
                scale: str = "linear", fmin: float = 0.0,
                fmax: float = NYQUIST, bands: int = 256,
                max_cols: int = 1800, overlays: bool = True) -> dict:
    """Gap-segmented STFT of one channel, resampled onto the display axis.

    Returns dB, quantised to uint16 and base64'd, plus everything the page needs
    to state what it is showing: the effective window, the resolution it buys,
    and which parts of the picture are interpolation rather than measurement.
    """
    if channel not in CHANNELS:
        raise KeyError(f"unknown channel {channel!r}")
    if scale not in SCALES:
        raise ValueError(f"unknown frequency scale {scale!r}")
    if window not in WINDOWS:
        window = "hann"
    if detrend not in DETRENDS:
        detrend = "mean"

    sess = load(session_id)
    t = sess["t_ms"]
    lo, hi = _slice(sess, t0, t1)
    n_view = int(hi - lo)
    notes: list[str] = []

    fmax = float(min(max(fmax, 0.01), NYQUIST))
    fmin = float(min(max(fmin, 0.0), fmax - 0.01))
    bands = int(min(MAX_BANDS, max(32, bands)))
    max_cols = int(min(MAX_COLS, max(120, max_cols)))
    nfft_mult = int(min(8, max(1, nfft_mult)))

    requested = nperseg
    if not nperseg:
        nperseg = _auto_nperseg(n_view)
    nperseg = int(min(4096, max(8, nperseg)))

    # Take half a window of MARGIN either side of the view before transforming.
    # A column is centred on its window, so a slice cut exactly at the view's
    # edges can place no column in its own first or last nperseg/2 samples, and
    # the panel comes back with a blank strip down each side that reads as
    # missing data when it is really just a sample nobody asked for. The samples
    # exist -- ask for them. At the very start and end of a recording, and on
    # either side of a real dropout, they genuinely do not, and the strip stays.
    # Widening across a gap is harmless: segment_bounds still cuts there.
    margin = nperseg // 2 + 1
    lo, hi = max(0, lo - margin), min(t.size, hi + margin)
    tt = t[lo:hi]
    y_all = derive(sess, channel)[lo:hi]

    bounds = segment_bounds(tt)
    longest = int(max((b - a for a, b in bounds), default=0))
    if longest == 0:
        return _empty_spec(session_id, channel, t0, t1, scale, fmin, fmax, bands,
                           ["no samples in this range"])
    if nperseg > longest:
        # Never render blank because the window does not fit -- shrink it to the
        # largest power of two that does, and say so.
        fitted = int(2 ** int(np.floor(np.log2(longest))))
        notes.append(
            f"window {nperseg} samples ({nperseg / FS:.2f} s) is longer than the "
            f"{longest / FS:.2f} s of continuous data in view — reduced to {fitted}")
        nperseg = max(8, fitted)
    if requested and requested != nperseg and not notes:
        notes.append(f"window clamped to {nperseg} samples")

    if hop:
        hop_v = int(min(nperseg, max(1, hop)))
    elif overlap is not None:
        hop_v = int(min(nperseg, max(1, round(nperseg * (1.0 - overlap)))))
    else:
        # Auto: one column per ~1 px of the panel, so the picture is as detailed
        # as the screen it lands on and no more.
        hop_v = max(1, int(round(n_view / max_cols)))

    def n_cols(h: int) -> int:
        return int(sum(max(0, (b - a - nperseg) // h + 1) for a, b in bounds))

    total = n_cols(hop_v)
    # Widen only past a TOLERANCE, not at the first pixel over. The hop is an
    # integer, so the next step roughly halves the column count: at a 3,000-sample
    # view and a 2,872-column budget, hop 1 gives 3,003 columns (4.5% over) and
    # hop 2 gives 1,502 (48% under). Refusing the 4.5% overshoot costs half the
    # horizontal resolution and is why the panel came back soft.
    if total > int(max_cols * COL_OVERSHOOT):   # widen the hop until it fits
        for _ in range(8):
            hop_v = max(hop_v + 1, int(np.ceil(hop_v * total / max_cols)))
            total = n_cols(hop_v)
            if total <= max_cols:
                break
    if hop_v > nperseg:
        # The hop is allowed past the window length rather than blowing the
        # column budget on a whole session: at that point consecutive windows no
        # longer touch and part of the range is simply not in the picture. That
        # is a legitimate overview, but it is not the same thing as a
        # spectrogram of everything, so it is said out loud.
        notes.append(
            f"time is subsampled at this span: the {nperseg / FS:.2f} s windows "
            f"step {hop_v / FS:.2f} s, so "
            f"{100 * (1 - nperseg / hop_v):.0f}% of the range falls between them "
            f"— zoom in, or shorten the window, for continuous coverage")
    if total == 0:
        return _empty_spec(session_id, channel, t0, t1, scale, fmin, fmax, bands,
                           notes + ["no window fits inside a continuous run here"])

    if total * bands > CELL_BUDGET:
        cut = max(64, int(CELL_BUDGET // max(1, total)))
        notes.append(
            f"{total:,} columns x {bands} bands exceeds the {CELL_BUDGET:,}-cell "
            f"payload budget — bands reduced to {cut}; narrow the frequency range "
            f"or shorten the view to get them back")
        bands = cut

    nfft = int(nperseg * nfft_mult)
    win = _window_vec(window, nperseg)
    df = FS / nfft
    freqs = np.fft.rfftfreq(nfft, d=1.0 / FS)
    edges = _band_edges(scale, fmin, fmax, bands)
    centers = np.sqrt(edges[:-1] * edges[1:]) if scale == "log" \
        else 0.5 * (edges[:-1] + edges[1:])

    band = (freqs >= fmin) & (freqs <= fmax)

    segs_out = []
    all_db: list[np.ndarray] = []
    skipped = 0
    for a, b in bounds:
        if b - a < nperseg:
            # A run shorter than one window cannot be transformed at all. It is
            # counted rather than dropped in silence: the panel is grey there,
            # and grey has to mean something the page can name.
            skipped += 1
            continue
        y = y_all[a:b]
        if not np.isfinite(y).all():
            # A NaN anywhere in a frame makes the whole frame NaN. Filling with
            # the segment mean keeps one bad sample from erasing a 10 s column.
            finite = np.isfinite(y)
            if not finite.any():
                continue
            y = np.where(finite, y, float(np.mean(y[finite])))
        starts = np.arange(0, y.size - nperseg + 1, hop_v)
        db, cen, pk = _analyse(y, starts, nperseg, nfft, win, detrend, df, edges,
                               freqs, band, overlays)
        all_db.append(db)

        ctimes = tt[a + starts + nperseg // 2].astype(np.int64)
        seg = {"t": ctimes.tolist(),
               "t0": int(tt[a]), "t1": int(tt[b - 1]),
               "cols": int(starts.size), "_db": db}
        if overlays:
            seg["centroid"] = [None if not np.isfinite(v) else round(float(v), 4)
                               for v in cen]
            seg["peak"] = [round(float(v), 4) for v in pk]
        segs_out.append(seg)

    if not segs_out:
        return _empty_spec(session_id, channel, t0, t1, scale, fmin, fmax, bands,
                           notes + ["no window fits inside a continuous run here"])

    zmax = float(max(float(d.max()) for d in all_db))
    zmin = float(min(float(d.min()) for d in all_db))
    zmin = max(zmin, zmax - QUANT_SPAN_DB)
    if zmax - zmin < 1e-6:
        zmax, zmin = zmin + 1.0, zmin
    q = 65535.0 / (zmax - zmin)
    for seg in segs_out:
        db = seg.pop("_db")
        u16 = np.round((np.clip(db, zmin, zmax) - zmin) * q).astype("<u2")
        seg["z"] = base64.b64encode(u16.tobytes()).decode("ascii")

    # The same statement for the TIME axis. A short view has fewer samples than
    # the panel has pixels -- 10 s at 50 Hz is 500, against ~2,900 device pixels --
    # and no setting can conjure more, since the hop floor is one sample. The
    # picture is then a legitimate interpolation, and saying so is the difference
    # between a soft panel and a panel that looks like a smeared transform.
    if total * 1.25 < max_cols:
        notes.append(
            f"{total:,} columns stretched across a {max_cols:,}-pixel panel — the "
            f"time axis is interpolated {max_cols / max(1, total):.1f}x; a "
            f"{n_view / FS:.1f} s view holds only {n_view:,} samples, so this is the "
            f"limit, not a setting")

    # Say plainly which vertical detail is measured and which is drawn. A
    # display band finer than the transform's own resolution is interpolation;
    # it is legitimate (it is how a log axis is drawn at all) but it must not be
    # mistaken for resolving power the window does not have.
    widths = np.diff(edges)
    if float(widths.max()) * 4.0 < df:
        notes.append(
            f"every display band ({widths.min():.3f}–{widths.max():.3f} Hz) is "
            f"finer than the {df:.3f} Hz transform resolution — the vertical "
            f"detail is interpolation; widen the window to resolve more")
    elif float(widths.min()) * 4.0 < df:
        cross = int(np.searchsorted(widths, df))
        notes.append(
            f"below ~{edges[min(cross, bands)]:.2f} Hz the display bands are "
            f"finer than the {df:.3f} Hz transform resolution — that part of "
            f"the axis is interpolated, not resolved")
    if skipped:
        notes.append(
            f"{skipped} run{'s' if skipped > 1 else ''} of data in view "
            f"{'are' if skipped > 1 else 'is'} shorter than one "
            f"{nperseg / FS:.2f} s window and could not be transformed — those "
            f"stretches are blank, not silent")
    rep = scale_report(scale, fmin, fmax)
    if rep["linear_like"] and scale != "linear":
        notes.append(
            f"{scale} departs from a linear axis by at most {rep['max_dev_pct']}% "
            f"over {fmin:g}–{fmax:g} Hz — the psychoacoustic scales were built "
            f"for kilohertz and are near-linear at 50 Hz sampling; use log to "
            f"expand the chew band")

    return {
        "session": session_id, "channel": channel,
        "label": CHANNELS[channel]["label"], "unit": CHANNELS[channel]["unit"],
        "fs": FS, "t0": int(t0), "t1": int(t1),
        "scale": scale, "fmin": fmin, "fmax": fmax, "bands": bands,
        "fmin_eff": round(float(edges[0]), 6),
        "edges": [round(float(v), 5) for v in edges],
        "centers": [round(float(v), 5) for v in centers],
        "nperseg": nperseg, "hop": hop_v, "nfft": nfft, "window": window,
        "detrend": detrend, "cols": int(total),
        "df_hz": round(df, 5), "res_hz": round(FS / nperseg, 5),
        "win_s": round(nperseg / FS, 4), "hop_s": round(hop_v / FS, 4),
        "overlap": round(1.0 - hop_v / nperseg, 4),
        "zmin": round(zmin, 4), "zmax": round(zmax, 4),
        "quant": 65535, "scale_report": rep,
        "segments": segs_out, "notes": notes,
    }


def _peak_track(P: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Dominant frequency per frame, refined below the bin grid.

    A parabola through the peak bin and its two neighbours in log power; without
    it the ridge is quantised to df and reads as a staircase rather than a
    track.
    """
    if f.size == 0:
        return np.zeros(P.shape[0])
    k = np.argmax(P, axis=1)
    out = f[k].astype(np.float64)
    interior = (k > 0) & (k < f.size - 1)
    if interior.any():
        r = np.flatnonzero(interior)
        lg = np.log10(np.maximum(P[r], 1e-30))
        kk = k[r]
        a = lg[np.arange(r.size), kk - 1]
        b = lg[np.arange(r.size), kk]
        c = lg[np.arange(r.size), kk + 1]
        den = a - 2 * b + c
        d = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / np.where(den == 0, 1, den), 0.0)
        d = np.clip(d, -0.5, 0.5)
        out[r] = f[kk] + d * (f[1] - f[0])
    return out


def _empty_spec(session_id, channel, t0, t1, scale, fmin, fmax, bands, notes):
    return {"session": session_id, "channel": channel,
            "label": CHANNELS[channel]["label"], "unit": CHANNELS[channel]["unit"],
            "fs": FS, "t0": int(t0), "t1": int(t1), "scale": scale,
            "fmin": fmin, "fmax": fmax, "bands": bands,
            "fmin_eff": max(fmin, LOG_FLOOR_HZ) if scale == "log" else fmin,
            "edges": [], "centers": [], "segments": [], "cols": 0,
            "nperseg": 0, "hop": 0, "nfft": 0, "window": "", "detrend": "",
            "df_hz": 0, "res_hz": 0, "win_s": 0, "hop_s": 0, "overlap": 0,
            "zmin": 0, "zmax": 1, "quant": 65535,
            "scale_report": scale_report(scale, fmin, fmax), "notes": notes}


# ---------------------------------------------------------------------------
# Raw export
# ---------------------------------------------------------------------------

def export_rows(session_id: str, channels: list[str], t0: int, t1: int):
    """Undecimated samples for the visible range, as CSV rows.

    Deliberately not built from the decimated trace the page is drawing: that
    would hand out min/max extremes as if they were a uniform series.
    """
    sess = load(session_id)
    lo, hi = _slice(sess, t0, t1)
    t = sess["t_ms"][lo:hi]
    cols = [derive(sess, c)[lo:hi] for c in channels]
    names = sess["label_names"]
    labs = sess["label_idx"][lo:hi]
    yield ["unix_ms", "seconds_from_view_start", "label"] + list(channels)
    t_ref = int(t[0]) if t.size else 0
    for i in range(t.size):
        yield ([int(t[i]), round((int(t[i]) - t_ref) / 1000.0, 3),
                str(names[labs[i]])]
               + [("" if not np.isfinite(c[i]) else round(float(c[i]), 6))
                  for c in cols])

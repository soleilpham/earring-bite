"""Data layer for the interactive chewing-analysis tools.

Reads machine_learning_/data/<w>_sec_with_filtered_ppg/*.txt -- the only files
that carry the four filtered-PPG columns -- and turns the overlapping sliding
windows back into one continuous per-session timeline.

Two things about that format drive most of the code here:

  * Each row is one WINDOW, not one sample. Every signal column holds
    `data_count` space-separated values (400 for an 8 s window at 50 Hz), and
    windows slide by 1 s, so consecutive rows share ~7 s of identical samples.
    Reconstructing a continuous series therefore means de-duplicating by
    `unix_ms`, not concatenating.

  * `chew_times_ms` is measured in milliseconds FROM THE START OF ITS WINDOW,
    not as an absolute clock. The same chew consequently appears in up to eight
    different rows under eight different offsets. Chews are converted to
    absolute time and de-duplicated with a tolerance, or every downstream rate
    and interval statistic would be inflated ~8x.

Sessions are parsed once and cached to .npz, because a 50-minute session is
~3,000 rows x 400 samples x 11 channels and re-parsing it per request would
make the pages unusable.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import os
import re
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# Same roots as web/core.py: REPO_ROOT is <repo> (data/, processed_outputs/,
# pipeline/). STAGE1_ROOT must resolve to <repo>/processed_outputs or every
# stage-1 lookup below silently finds nothing.
REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
CODE_ROOT = REPO_ROOT
# machine_learning_/ was removed from this repo; DATA_ROOT is kept only so the
# window-file readers below fail with a clear missing-path rather than a
# NameError. Nothing served by the app reads it any more.
DATA_ROOT = os.path.join(CODE_ROOT, "machine_learning_", "data")
CACHE_DIR = os.path.join(_THIS_DIR, "ml_data", "analysis_cache")

FS = 50                      # Hz, every window file was built at this rate
DEFAULT_WINDOW = 8
IDLE = "idle"
FOODS = ["beef", "broccoli", "cabbage", "chicken", "noodle", "rice"]

# Chews closer together than this after conversion to absolute time are the same
# chew seen through two overlapping windows. Real inter-chew intervals are
# ~0.7-1.0 s, so 120 ms is comfortably below the signal and above jitter.
CHEW_DEDUP_MS = 120

# Raw columns present in the file, in the order they are parsed.
RAW_CHANNELS = [
    "ppg_green", "ppg_ir", "acc_x", "acc_y", "acc_z", "temperature",
    "ppg_ir_no_wander", "ppg_green_no_wander",
    "ppg_ir_no_heartbeat_and_wander", "ppg_green_no_heartbeat_and_wander",
]

# Everything offered to the UI, grouped for the channel picker. Derived channels
# are computed in derive() below.
CHANNEL_GROUPS = [
    ("PPG raw", ["ppg_ir", "ppg_green"]),
    ("PPG wander removed", ["ppg_ir_no_wander", "ppg_green_no_wander"]),
    ("PPG wander + heartbeat removed",
     ["ppg_ir_no_heartbeat_and_wander", "ppg_green_no_heartbeat_and_wander"]),
    ("PPG magnitude", ["ppg_mag", "ppg_mag_no_wander", "ppg_mag_no_heartbeat_and_wander"]),
    ("Accelerometer", ["acc_x", "acc_y", "acc_z", "acc_mag"]),
    ("Jerk", ["jerk_x", "jerk_y", "jerk_z", "jerk_mag"]),
    ("Position (drift-prone)", ["pos_x", "pos_y", "pos_z", "pos_mag"]),
]
ALL_CHANNELS = [c for _, cs in CHANNEL_GROUPS for c in cs]

# 2-D spectrogram views, offered on /signals beside the line traces. These are
# deliberately NOT in CHANNEL_GROUPS/ALL_CHANNELS: `derive()` returns a 1-D
# series per sample and every other page assumes that, so a pseudo-channel that
# resolves to a frequency-by-time matrix has to travel its own path. The value
# is the line channel the STFT is computed from.
SPEC_CHANNELS = {
    "ppg_ir_spec": "ppg_ir",
    "ppg_green_spec": "ppg_green",
    "ppg_ir_no_wander_spec": "ppg_ir_no_wander",
    "ppg_green_no_wander_spec": "ppg_green_no_wander",
    "acc_mag_spec": "acc_mag",
}
SPEC_GROUPS = [
    ("PPG spectrogram (frequency \u00d7 time)", ["ppg_ir_spec", "ppg_green_spec"]),
    ("PPG spectrogram, wander removed",
     ["ppg_ir_no_wander_spec", "ppg_green_no_wander_spec"]),
    ("Motion spectrogram", ["acc_mag_spec"]),
]


def spectrogram_series(y, fs=FS, nperseg=128, fmax=10.0, max_frames=1400,
                       hop=None, freq_zoom=1):
    """STFT of one slice at a requested level of detail, capped by column budget.

    Three knobs, because "pixelated" has three separate causes:

    * `hop` -- samples advanced per column. At the old fixed 75% overlap a 128
      window steps 32 samples = 0.64 s, so a 60 s view had ~90 columns. hop=4
      gives ~740 over the same span. This is the one that actually adds time
      detail rather than interpolating it.
    * `freq_zoom` -- zero-pad factor for the FFT. Interpolates the frequency
      axis (26 bins to 10 Hz becomes 104 at x4). It does not sharpen a peak,
      it stops the axis being quantised into visible bands.
    * `max_frames` -- the payload ceiling. Detail is only honoured while it
      fits; past that the hop is widened, so asking for a whole session at
      hop=1 degrades gracefully instead of sending 150k columns.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.size < nperseg:
        return {"t": [], "f": [], "z": []}
    step = int(hop) if hop else max(1, nperseg // 4)
    need = (y.size - nperseg) // max(1, step) + 1
    if need > max_frames:
        step = max(1, int(np.ceil((y.size - nperseg) / max(1, max_frames - 1))))
    return spectrogram(y, fs=fs, nperseg=nperseg, overlap=1.0 - step / nperseg,
                       fmax=fmax, nfft=int(nperseg * max(1, int(freq_zoom))))


# pos_* are a double integral of noisy 50 Hz acceleration. Gravity is removed as
# the segment mean and both integrations are detrended, but over minutes this is
# still substantially drift rather than displacement -- flagged in the UI.
DRIFT_SUSPECT = {"pos_x", "pos_y", "pos_z", "pos_mag"}


# ---------------------------------------------------------------------------
# Session discovery
# ---------------------------------------------------------------------------

_FNAME_RE = re.compile(r"^(P\d+)_(Earring2?)_([LR])_data_with_chew_v2\.txt$")


def window_dir(window_sec: int = DEFAULT_WINDOW) -> str:
    return os.path.join(DATA_ROOT, f"{window_sec}_sec_with_filtered_ppg")


def available_windows() -> list[int]:
    out = []
    for d in glob.glob(os.path.join(DATA_ROOT, "*_sec_with_filtered_ppg")):
        m = re.match(r"^(\d+)_sec_with_filtered_ppg$", os.path.basename(d))
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def sessions(window_sec: int = DEFAULT_WINDOW) -> list[dict]:
    """Every (participant, device) file available at this window size."""
    out = []
    for path in sorted(glob.glob(os.path.join(window_dir(window_sec), "*.txt"))):
        m = _FNAME_RE.match(os.path.basename(path))
        if not m:
            continue
        pid, dev, side = m.groups()
        out.append({
            "id": f"{pid}_{dev}_{side}",
            "participant": pid,
            "device": f"{dev}_{side}",
            "side": side,
            "path": path,
        })
    out.sort(key=lambda s: (int(s["participant"][1:]), s["side"]))
    return out


def _session_path(session_id: str, window_sec: int) -> str:
    for s in sessions(window_sec):
        if s["id"] == session_id:
            return s["path"]
    raise KeyError(f"unknown session {session_id!r} at {window_sec}s")


# ---------------------------------------------------------------------------
# Parsing + cache
# ---------------------------------------------------------------------------

def _cache_path(session_id: str, window_sec: int) -> str:
    key = hashlib.sha1(f"{session_id}|{window_sec}|v2".encode()).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{session_id}_{window_sec}s_{key}.npz")


def parse_session(session_id: str, window_sec: int = DEFAULT_WINDOW,
                  force: bool = False) -> dict:
    """Continuous timeline for one session, cached to .npz.

    Returns dict with `t_ms` (int64, ascending, de-duplicated), one float32
    array per raw channel, `chew_ms` (absolute, de-duplicated), and `label_idx`
    /`label_names` giving the food at each sample.
    """
    cache = _cache_path(session_id, window_sec)
    if os.path.exists(cache) and not force:
        with np.load(cache, allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        d["label_names"] = list(d["label_names"])
        return d

    path = _session_path(session_id, window_sec)
    ts_all: list[np.ndarray] = []
    chan_all: dict[str, list[np.ndarray]] = {c: [] for c in RAW_CHANNELS}
    lab_all: list[np.ndarray] = []
    chew_abs: list[float] = []
    labels: list[str] = []

    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ts = np.fromstring(row["unix_ms"], sep=" ", dtype=np.float64)
            if ts.size == 0:
                continue
            n = ts.size
            ok = True
            cols = {}
            for c in RAW_CHANNELS:
                v = np.fromstring(row.get(c, "") or "", sep=" ", dtype=np.float32)
                if v.size != n:
                    # Ragged row: pad or trim rather than drop the window, since
                    # a single short channel would otherwise lose 8 s of signal.
                    v = np.resize(v, n) if v.size else np.zeros(n, np.float32)
                cols[c] = v
            if not ok:
                continue
            ts_all.append(ts)
            for c in RAW_CHANNELS:
                chan_all[c].append(cols[c])

            lab = (row.get("label") or IDLE).strip() or IDLE
            if lab not in labels:
                labels.append(lab)
            lab_all.append(np.full(n, labels.index(lab), dtype=np.int8))

            # offsets -> absolute clock (see module docstring)
            raw = (row.get("chew_times_ms") or "").strip()
            if raw:
                offs = np.fromstring(raw, sep=" ", dtype=np.float64)
                chew_abs.extend((ts[0] + offs).tolist())

    if not ts_all:
        raise ValueError(f"no parseable rows in {path}")

    t = np.concatenate(ts_all)
    order = np.argsort(t, kind="mergesort")
    t = t[order]
    uniq, first = np.unique(t, return_index=True)
    out: dict = {"t_ms": uniq.astype(np.int64)}
    for c in RAW_CHANNELS:
        v = np.concatenate(chan_all[c])[order][first]
        out[c] = v.astype(np.float32)
    out["label_idx"] = np.concatenate(lab_all)[order][first].astype(np.int8)
    out["label_names"] = np.array(labels, dtype=object)

    # de-duplicate chews across the ~8x window overlap
    if chew_abs:
        ch = np.sort(np.asarray(chew_abs, dtype=np.float64))
        keep = np.concatenate(([True], np.diff(ch) > CHEW_DEDUP_MS))
        out["chew_ms"] = ch[keep].astype(np.int64)
    else:
        out["chew_ms"] = np.zeros(0, dtype=np.int64)

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache, **out)
    out["label_names"] = list(labels)
    return out


# ---------------------------------------------------------------------------
# Derived channels
# ---------------------------------------------------------------------------

def _detrend(x: np.ndarray) -> np.ndarray:
    if x.size < 2:
        return x
    i = np.arange(x.size, dtype=np.float64)
    a, b = np.polyfit(i, x.astype(np.float64), 1)
    return (x - (a * i + b)).astype(np.float32)


def derive(sess: dict, name: str) -> np.ndarray:
    """One display channel by name, computed on demand from the raw arrays."""
    if name in sess and name in RAW_CHANNELS:
        return sess[name]

    dt = 1.0 / FS
    if name.startswith("jerk_"):
        ax = name.split("_")[1]
        if ax == "mag":
            j = np.stack([np.gradient(sess[f"acc_{a}"].astype(np.float64), dt)
                          for a in "xyz"])
            return np.sqrt((j ** 2).sum(axis=0)).astype(np.float32)
        return np.gradient(sess[f"acc_{ax}"].astype(np.float64), dt).astype(np.float32)

    if name == "acc_mag":
        return np.sqrt(sum(sess[f"acc_{a}"].astype(np.float64) ** 2
                           for a in "xyz")).astype(np.float32)

    if name.startswith("pos_"):
        ax = name.split("_")[1]
        def _pos(a: str) -> np.ndarray:
            v = sess[f"acc_{a}"].astype(np.float64)
            v = v - v.mean()                       # gravity / bias
            vel = _detrend(np.cumsum(v) * dt)      # detrend each integration --
            return _detrend(np.cumsum(vel) * dt)   # otherwise drift dominates
        if ax == "mag":
            return np.sqrt(sum(_pos(a).astype(np.float64) ** 2
                               for a in "xyz")).astype(np.float32)
        return _pos(ax)

    if name == "ppg_mag":
        return np.sqrt(sess["ppg_ir"].astype(np.float64) ** 2
                       + sess["ppg_green"].astype(np.float64) ** 2).astype(np.float32)
    if name == "ppg_mag_no_wander":
        return np.sqrt(sess["ppg_ir_no_wander"].astype(np.float64) ** 2
                       + sess["ppg_green_no_wander"].astype(np.float64) ** 2).astype(np.float32)
    if name == "ppg_mag_no_heartbeat_and_wander":
        return np.sqrt(sess["ppg_ir_no_heartbeat_and_wander"].astype(np.float64) ** 2
                       + sess["ppg_green_no_heartbeat_and_wander"].astype(np.float64) ** 2
                       ).astype(np.float32)

    if name in sess:
        return sess[name]
    raise KeyError(f"unknown channel {name!r}")


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def decimate(t: np.ndarray, y: np.ndarray, max_points: int = 2000) -> tuple[list, list]:
    """Min/max decimation: keeps visual extremes a plain stride would drop.

    A chew is a short spike; naive subsampling makes them disappear at zoomed-out
    scales and the whole point of these pages is to see them.
    """
    n = t.size
    if n <= max_points:
        return t.tolist(), [None if not np.isfinite(v) else round(float(v), 4) for v in y]
    buckets = max_points // 2
    idx = np.array_split(np.arange(n), buckets)
    ts, ys = [], []
    for chunk in idx:
        if chunk.size == 0:
            continue
        seg = y[chunk]
        lo, hi = int(np.argmin(seg)), int(np.argmax(seg))
        for k in sorted((lo, hi)):
            ts.append(int(t[chunk[k]]))
            v = float(seg[k])
            ys.append(round(v, 4) if np.isfinite(v) else None)
    return ts, ys


def label_spans(sess: dict) -> list[dict]:
    """Contiguous (food, t_start, t_end) runs -- drawn as background bands."""
    names = sess["label_names"]
    idx = sess["label_idx"]
    t = sess["t_ms"]
    if idx.size == 0:
        return []
    edges = np.flatnonzero(np.diff(idx)) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [idx.size]))
    out = []
    for s, e in zip(starts, ends):
        out.append({"food": str(names[idx[s]]),
                    "t0": int(t[s]), "t1": int(t[e - 1])})
    return out


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WINDOW
    ss = sessions(w)
    print(f"{len(ss)} sessions at {w}s")
    if ss:
        s = parse_session(ss[0]["id"], w)
        mins = (s["t_ms"][-1] - s["t_ms"][0]) / 60000
        print(f"{ss[0]['id']}: {s['t_ms'].size} samples, {mins:.1f} min, "
              f"{s['chew_ms'].size} chews, foods={s['label_names']}")


# ---------------------------------------------------------------------------
# Chewing behaviour
# ---------------------------------------------------------------------------

# A gap longer than this ends a chewing burst. Real inter-chew intervals here
# are ~0.6-0.95 s (median 0.77), so 2.0 s is well clear of normal rhythm while
# still catching a swallow or a pause to load the next bite.
BURST_GAP_S = 2.0


def food_at(sess: dict, t_ms: np.ndarray) -> np.ndarray:
    """Food label index for each timestamp, by nearest preceding sample."""
    idx = np.searchsorted(sess["t_ms"], t_ms, side="right") - 1
    idx = np.clip(idx, 0, sess["t_ms"].size - 1)
    return sess["label_idx"][idx]


def chew_bursts(sess: dict, gap_s: float = BURST_GAP_S) -> list[dict]:
    """Split the chew train into bursts separated by pauses.

    One burst ~ one bite: chews continue at a steady rhythm, then stop while the
    person swallows or loads the next forkful.
    """
    ch = sess["chew_ms"]
    if ch.size == 0:
        return []
    names = sess["label_names"]
    fidx = food_at(sess, ch)
    splits = np.flatnonzero(np.diff(ch) > gap_s * 1000.0) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [ch.size]))

    out = []
    for s, e in zip(starts, ends):
        n = int(e - s)
        t0, t1 = int(ch[s]), int(ch[e - 1])
        dur = (t1 - t0) / 1000.0
        # rate needs >=2 chews to mean anything; a single-chew burst has no
        # measurable rhythm and is reported with rate None rather than 0 or inf.
        rate = ((n - 1) / dur) if (n > 1 and dur > 0) else None
        food = str(names[fidx[s]])
        out.append({
            "t0": t0, "t1": t1, "food": food, "n_chews": n,
            "duration_s": round(dur, 3),
            "rate_hz": round(rate, 4) if rate else None,
            "is_idle": food == IDLE,
        })
    return out


def _stats(v: list[float]) -> dict:
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=float)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            "median": round(float(np.median(a)), 3),
            "sd": round(float(a.std(ddof=1)) if a.size > 1 else 0.0, 3),
            "p10": round(float(np.percentile(a, 10)), 3),
            "p90": round(float(np.percentile(a, 90)), 3)}


def behaviour(session_ids: list[str], window_sec: int = DEFAULT_WINDOW,
              gap_s: float = BURST_GAP_S, source: str = "stage1") -> dict:
    """Per participant x food chewing statistics, aggregated over sessions.

    Idle bursts are excluded: chews detected outside an eating block are either
    label noise or non-eating jaw movement, and including them would bias every
    per-food number toward whatever the detector fires on at rest.
    """
    per_pf: dict[tuple, dict] = {}
    per_food: dict[str, dict] = {}
    per_p: dict[str, dict] = {}
    # Chews are counted per participant, not per session file: the left and right
    # earrings record the SAME chews, so summing both devices would double every
    # total. Each (participant, food) is therefore taken from one device only.
    seen_device: dict[str, str] = {}
    for sid in session_ids:
        pid = sid.split("_")[0]
        seen_device.setdefault(pid, sid)
        if seen_device[pid] != sid:
            continue
        sess = load(sid, window_sec, source)
        for b in chew_bursts(sess, gap_s):
            if b["is_idle"]:
                continue
            d = per_p.setdefault(pid, {"chews": [], "dur": [], "rate": [], "n_bursts": 0})
            d["n_bursts"] += 1
            d["chews"].append(b["n_chews"])
            d["dur"].append(b["duration_s"])
            if b["rate_hz"]:
                d["rate"].append(b["rate_hz"])
            for key, store in (((pid, b["food"]), per_pf), (b["food"], per_food)):
                d = store.setdefault(key, {"chews": [], "dur": [], "rate": [], "n_bursts": 0})
                d["n_bursts"] += 1
                d["chews"].append(b["n_chews"])
                d["dur"].append(b["duration_s"])
                if b["rate_hz"]:
                    d["rate"].append(b["rate_hz"])

    def pack(d):
        return {"n_bursts": d["n_bursts"], "total_chews": int(sum(d["chews"])),
                "chews_per_burst": _stats(d["chews"]),
                "burst_duration_s": _stats(d["dur"]),
                "chew_rate_hz": _stats(d["rate"])}

    totals = {p: int(sum(d["chews"])) for p, d in per_p.items()}
    tv = list(totals.values())
    summary = {
        "total_chews": int(sum(tv)),
        "n_participants": len(tv),
        "mean_per_participant": round(float(np.mean(tv)), 1) if tv else 0,
        "median_per_participant": round(float(np.median(tv)), 1) if tv else 0,
        "max_participant": max(totals, key=totals.get) if totals else None,
        "max_chews": max(tv) if tv else 0,
        "min_participant": min(totals, key=totals.get) if totals else None,
        "min_chews": min(tv) if tv else 0,
    }
    return {
        "summary": summary,
        "by_participant": [
            {"participant": p, "total_chews": totals[p], **pack(d)}
            for p, d in sorted(per_p.items(), key=lambda kv: int(kv[0][1:]))
        ],
        "by_participant_food": [
            {"participant": p, "food": f, **pack(d)} for (p, f), d in sorted(per_pf.items())
        ],
        "by_food": [{"food": f, **pack(d)} for f, d in sorted(per_food.items())],
        "gap_s": gap_s,
        "source": source,
    }


def evolution(session_ids: list[str], window_sec: int = DEFAULT_WINDOW,
              bins: int = 10, gap_s: float = BURST_GAP_S,
              source: str = "stage1") -> dict:
    """How chewing changes across one food block, normalised 0-1.

    Motivation: the first chews of an un-bitten piece meet a different material
    than the last ones -- structure breaks down, moisture mixes in -- so a food's
    signature may not be stationary. Each contiguous food block is mapped onto
    0..1 and its bursts binned, so blocks of different lengths and participants
    can be averaged together.
    """
    acc: dict[str, list[list[dict]]] = {}
    for sid in session_ids:
        sess = load(sid, window_sec, source)
        bursts = [b for b in chew_bursts(sess, gap_s) if not b["is_idle"]]
        for span in label_spans(sess):
            food = span["food"]
            if food == IDLE:
                continue
            dur = span["t1"] - span["t0"]
            if dur <= 0:
                continue
            slots = acc.setdefault(food, [[] for _ in range(bins)])
            for b in bursts:
                if not (span["t0"] <= b["t0"] <= span["t1"]):
                    continue
                pos = min(bins - 1, int(bins * (b["t0"] - span["t0"]) / dur))
                slots[pos].append(b)

    out = {}
    for food, slots in sorted(acc.items()):
        series = []
        for i, bs in enumerate(slots):
            rates = [b["rate_hz"] for b in bs if b["rate_hz"]]
            series.append({
                "bin": i,
                "frac": round((i + 0.5) / bins, 3),
                "n_bursts": len(bs),
                "chews_per_burst": round(float(np.mean([b["n_chews"] for b in bs])), 3) if bs else None,
                "burst_duration_s": round(float(np.mean([b["duration_s"] for b in bs])), 3) if bs else None,
                "chew_rate_hz": round(float(np.mean(rates)), 4) if rates else None,
            })
        out[food] = series
    return {"bins": bins, "source": source, "by_food": out}


# ---------------------------------------------------------------------------
# Alternative representations
# ---------------------------------------------------------------------------

def spectrogram(y: np.ndarray, fs: int = FS, nperseg: int = 128,
                overlap: float = 0.75, fmax: float | None = None,
                nfft: int | None = None) -> dict:
    """Magnitude STFT via numpy only (no scipy dependency).

    Hann-windowed, log-magnitude, returned as a 2-D list the page renders as a
    heatmap. Chewing sits around 1-2 Hz, so fmax defaults to 10 Hz -- above that
    is heartbeat and noise that squashes the band of interest.
    """
    y = np.asarray(y, dtype=np.float64)
    y = y - y.mean()
    step = max(1, int(nperseg * (1 - overlap)))
    if y.size < nperseg:
        return {"t": [], "f": [], "z": []}
    starts = np.arange(0, y.size - nperseg + 1, step)
    win = np.hanning(nperseg)
    frames = np.stack([y[s:s + nperseg] * win for s in starts])
    # Zero-padding does not add information -- the window still sets the true
    # resolution -- but it interpolates the frequency axis onto a finer grid,
    # which is the difference between a 26-row block mosaic and a readable
    # image. It is off by default so existing callers are unchanged.
    n = int(nfft or nperseg)
    mag = np.abs(np.fft.rfft(frames, n=n, axis=1))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    if fmax is None:
        fmax = 10.0
    keep = freqs <= fmax
    mag = mag[:, keep]
    freqs = freqs[keep]
    z = 20 * np.log10(mag + 1e-9)
    return {
        "t": (starts / fs + nperseg / (2 * fs)).round(3).tolist(),
        "f": freqs.round(3).tolist(),
        "z": np.round(z, 2).tolist(),
    }


def chew_triggered_average(sess: dict, channel: str, pre_s: float = 0.4,
                           post_s: float = 0.6, food: str | None = None) -> dict:
    """Median channel shape around a chew, per food.

    The single most direct way to see whether a channel carries chew structure
    at all: if it does, the average over hundreds of chews has shape; if not, it
    averages to noise.
    """
    y = derive(sess, channel).astype(np.float64)
    t = sess["t_ms"]
    ch = sess["chew_ms"]
    if ch.size == 0:
        return {"t": [], "median": [], "n": 0}
    names = list(sess["label_names"])
    if food:
        fidx = food_at(sess, ch)
        want = names.index(food) if food in names else -1
        ch = ch[fidx == want]
    if ch.size == 0:
        return {"t": [], "median": [], "n": 0}

    pre, post = int(pre_s * FS), int(post_s * FS)
    idx = np.searchsorted(t, ch)
    idx = idx[(idx > pre) & (idx < t.size - post)]
    if idx.size == 0:
        return {"t": [], "median": [], "n": 0}
    seg = np.stack([y[i - pre:i + post] for i in idx])
    seg = seg - seg.mean(axis=1, keepdims=True)     # per-chew baseline removal
    return {
        "t": (np.arange(-pre, post) / FS).round(3).tolist(),
        "median": np.round(np.median(seg, axis=0), 5).tolist(),
        "sd": np.round(seg.std(axis=0), 5).tolist(),
        "n": int(idx.size),
    }


# ---------------------------------------------------------------------------
# Stage-1 source (preferred): genuinely continuous, one row per sample
# ---------------------------------------------------------------------------
#
# The windowed *_sec_with_filtered_ppg files above are a reconstruction: they
# store 8 s windows sliding by 1 s, so a continuous series has to be recovered
# by de-duplicating timestamps and chews have to be de-duplicated across the
# ~8x overlap. pipeline stage 1 already holds exactly what those were built
# from -- one row per 50 Hz sample, with the same channels and the food label --
# and the chew ticks exist upstream of any windowing in data/Study_data_P#/.
#
# Verified equivalent before switching: for P2_Earring2_L the stage-1 chew train
# and the window-derived one agree on all 2,121 events, exactly, with zero
# timestamp drift. Stage 1 is preferred because it needs no reconstruction and
# is independent of window size, not because the old numbers were wrong.

STAGE1_ROOT = os.path.join(REPO_ROOT, "processed_outputs")


def stage1_path(session_id: str) -> str:
    pid = session_id.split("_")[0]
    return os.path.join(STAGE1_ROOT, f"Study_data_{pid}", "stage_1",
                        f"{session_id}_resampled_with_filter.txt")


def stage1_sessions() -> list[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(
            STAGE1_ROOT, "Study_data_P*", "stage_1", "*_resampled_with_filter.txt"))):
        base = os.path.basename(path)[: -len("_resampled_with_filter.txt")]
        m = re.match(r"^(P\d+)_(Earring2?)_([LR])$", base)
        if not m:
            continue
        pid, dev, side = m.groups()
        out.append({"id": base, "participant": pid,
                    "device": f"{dev}_{side}", "side": side, "path": path})
    out.sort(key=lambda s: (int(s["participant"][1:]), s["side"]))
    return out


def _resolve_activity_log(pid: str) -> str | None:
    """Path of the activity log for `pid` (e.g. "P3"), or None.

    Mirrors pipeline/02_label_projection/config.resolve_activity_log: the
    hand-edited copy wins over the generated one, and stage_0 over stage_1.
    This used to hard-code stage_1/P#_clean_activity_log.txt, which stage 0 has
    not written since it took ownership of the log -- so every session
    processed after that returned zero chews here.
    """
    session = os.path.join(STAGE1_ROOT, f"Study_data_{pid}")
    for suffix in ("_clean_activity_log_edit.txt", "_clean_activity_log.txt"):
        for stage in ("stage_0", "stage_1"):
            path = os.path.join(session, stage, f"{pid}{suffix}")
            if os.path.isfile(path):
                return path
    return None


def _source_chews(session_id: str) -> np.ndarray:
    """Absolute chew times straight from the upstream tick files.

    Reuses the pipeline's own alignment (clean activity log intervals + the
    tap-annotation audio offset) rather than reimplementing it, so these are the
    same events the windowed files were built from.
    """
    import importlib
    import sys
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)   # `pipeline` is a REPO_ROOT package
    try:
        al = importlib.import_module("pipeline.02_label_projection.add_chew_count.activity_log")
        ta = importlib.import_module("pipeline.02_label_projection.add_chew_count.tap_alignment")
    except Exception:
        return np.zeros(0, dtype=np.int64)

    pid = session_id.split("_")[0]
    log = _resolve_activity_log(pid)
    if log is None:
        return np.zeros(0, dtype=np.int64)
    try:
        intervals = al.parse_clean_log_intervals(log)
        ann = ta.load_tap_annotations()
        return ta.session_chew_events_ms(int(pid[1:]), intervals, ann)
    except Exception:
        return np.zeros(0, dtype=np.int64)


def _stage1_cache(session_id: str) -> str:
    key = hashlib.sha1(f"{session_id}|stage1|v1".encode()).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{session_id}_stage1_{key}.npz")


def parse_stage1(session_id: str, force: bool = False) -> dict:
    """Continuous session from pipeline stage 1. Same dict shape as parse_session."""
    cache = _stage1_cache(session_id)
    if os.path.exists(cache) and not force:
        with np.load(cache, allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        d["label_names"] = list(d["label_names"])
        return d

    path = stage1_path(session_id)
    if not os.path.isfile(path):
        raise KeyError(f"no stage-1 file for {session_id!r}")

    import pandas as pd
    use = ["unix_ms", "label"] + [c for c in RAW_CHANNELS]
    df = pd.read_csv(path, usecols=lambda c: c in use)
    df = df.sort_values("unix_ms").drop_duplicates("unix_ms")

    out: dict = {"t_ms": df["unix_ms"].to_numpy(np.int64)}
    for c in RAW_CHANNELS:
        out[c] = (df[c].to_numpy(np.float32) if c in df.columns
                  else np.zeros(len(df), np.float32))
    labs = df["label"].fillna(IDLE).astype(str).str.strip().replace("", IDLE)
    names = list(dict.fromkeys(labs.tolist()))
    idx = {n: i for i, n in enumerate(names)}
    out["label_idx"] = labs.map(idx).to_numpy(np.int8)
    out["label_names"] = np.array(names, dtype=object)
    out["chew_ms"] = _source_chews(session_id).astype(np.int64)

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache, **out)
    out["label_names"] = names
    return out


def load(session_id: str, window_sec: int = DEFAULT_WINDOW,
         source: str = "stage1") -> dict:
    """Session loader used by the pages. `source` is 'stage1' or 'window'."""
    if source == "stage1":
        try:
            return parse_stage1(session_id)
        except (KeyError, OSError, ValueError):
            pass    # fall back rather than 500 if stage 1 is absent
    return parse_session(session_id, window_sec)


def spectrogram_grid(session_id: str, channel: str, window_sec: int = DEFAULT_WINDOW,
                     seconds: int = 120, nperseg: int = 128, fmax: float = 10.0,
                     source: str = "stage1") -> dict:
    """One spectrogram per food, on a shared time length and shared dB scale.

    Comparing foods side by side only means something if the axes match, so each
    food contributes the same number of seconds from the start of its block, and
    a single colour scale spanning all foods is returned with them -- otherwise
    each panel auto-scales to itself and every food looks identical.
    """
    sess = load(session_id, window_sec, source)
    t = sess["t_ms"]
    y = derive(sess, channel)
    out, lo, hi = {}, float("inf"), float("-inf")

    for span in label_spans(sess):
        food = span["food"]
        if food == IDLE or food in out:
            continue
        i0 = int(np.searchsorted(t, span["t0"]))
        i1 = int(min(np.searchsorted(t, span["t1"]), i0 + seconds * FS))
        if i1 - i0 < nperseg * 2:
            continue
        spec = spectrogram(y[i0:i1], FS, nperseg, fmax=fmax)
        if spec["z"]:
            z = np.asarray(spec["z"])
            lo = min(lo, float(z.min()))
            hi = max(hi, float(z.max()))
        out[food] = spec

    if not np.isfinite(lo):
        lo, hi = 0.0, 1.0
    # clamp the floor so near-silence does not flatten the useful range
    lo = max(lo, hi - 60)
    return {"channel": channel, "session": session_id, "seconds": seconds,
            "zmin": round(lo, 2), "zmax": round(hi, 2),
            "foods": [f for f in FOODS if f in out],
            "by_food": out}


# ---------------------------------------------------------------------------
# Participant x food x ear-side spectrogram matrix, and stacked composites
# ---------------------------------------------------------------------------

def _resample_spec(z: list[list[float]], frames: int) -> list[list[float]]:
    """Resample an STFT along time to a fixed number of frames.

    Food blocks differ in length between participants, so their spectrograms
    have different frame counts. Stacking requires identical shapes, and a grid
    is easier to read when every cell is the same width -- so time is binned to
    a common count by averaging.
    """
    a = np.asarray(z, dtype=np.float32)
    if a.size == 0:
        return []
    if a.shape[0] == frames:
        return a.tolist()
    idx = np.array_split(np.arange(a.shape[0]), frames)
    return np.stack([a[i].mean(axis=0) if i.size else a[0] for i in idx]).tolist()


def _cell_spec(sess: dict, channel: str, food: str, seconds: int,
               nperseg: int, fmax: float, frames: int):
    """Spectrogram for one food block of one session, on a fixed frame grid."""
    t = sess["t_ms"]
    y = derive(sess, channel)
    for span in label_spans(sess):
        if span["food"] != food:
            continue
        i0 = int(np.searchsorted(t, span["t0"]))
        i1 = int(min(np.searchsorted(t, span["t1"]), i0 + seconds * FS))
        if i1 - i0 < nperseg * 2:
            return None
        spec = spectrogram(y[i0:i1], FS, nperseg, fmax=fmax)
        if not spec["z"]:
            return None
        return {"f": spec["f"], "z": _resample_spec(spec["z"], frames)}
    return None


def spectrogram_matrix(channel: str = "acc_mag", seconds: int = 60,
                       nperseg: int = 128, fmax: float = 10.0,
                       frames: int = 40) -> dict:
    """Every (ear side, participant, food) spectrogram on one shared scale.

    Laid out so the same food can be read down a column across ten people and
    across both ears -- if a food has a signature that generalises, it should be
    visible as a column that looks consistent. Amplitude is left un-normalised
    here on purpose; the stacked view below offers the normalised variant.
    """
    cells: dict[str, dict] = {}
    parts, freqs = set(), None
    lo, hi = float("inf"), float("-inf")

    for s in stage1_sessions():
        pid, side = s["participant"], s["side"]
        parts.add(pid)
        sess = load(s["id"])
        for food in FOODS:
            c = _cell_spec(sess, channel, food, seconds, nperseg, fmax, frames)
            if not c:
                continue
            freqs = c["f"]
            z = np.asarray(c["z"])
            lo = min(lo, float(z.min())); hi = max(hi, float(z.max()))
            cells[f"{side}|{pid}|{food}"] = c["z"]

    if not np.isfinite(lo):
        lo, hi = 0.0, 1.0
    lo = max(lo, hi - 60)   # clamp the floor; near-silence would flatten the range
    return {
        "channel": channel, "seconds": seconds, "frames": frames,
        "f": freqs or [], "zmin": round(lo, 2), "zmax": round(hi, 2),
        "sides": ["L", "R"],
        "participants": sorted(parts, key=lambda p: int(p[1:])),
        "foods": [f for f in FOODS],
        "cells": {k: np.round(np.asarray(v), 2).tolist() for k, v in cells.items()},
    }


STACK_METHODS = ["mean", "median", "max", "normalised_mean"]


def spectrogram_stack(channel: str = "acc_mag", method: str = "median",
                      seconds: int = 60, nperseg: int = 128, fmax: float = 10.0,
                      frames: int = 40, side: str = "both") -> dict:
    """Composite every participant's spectrogram for a food into one image.

    Borrowed straight from image stacking: many noisy exposures of the same
    subject average into one clean one, because the signal is common and the
    noise is not. Here each participant is an "exposure" of the same food.

      mean             - classic stacking; noise falls ~sqrt(N)
      median           - robust; one bad session cannot drag the result
      max              - brightest-pixel; shows what ANY participant produced
      normalised_mean  - each participant scaled to its own 0-1 range BEFORE
                         averaging. This is the important one here: absolute PPG
                         and accelerometer level is dominated by skin tone,
                         earbud coupling and fit, which the prior report found
                         were the top "features". Normalising first throws that
                         nuisance away and keeps only relative structure, so a
                         food signature that survives is far more credible.
    """
    if method not in STACK_METHODS:
        method = "median"
    per_food: dict[str, list[np.ndarray]] = {f: [] for f in FOODS}
    freqs = None

    for s in stage1_sessions():
        if side in ("L", "R") and s["side"] != side:
            continue
        sess = load(s["id"])
        for food in FOODS:
            c = _cell_spec(sess, channel, food, seconds, nperseg, fmax, frames)
            if not c:
                continue
            freqs = c["f"]
            per_food[food].append(np.asarray(c["z"], dtype=np.float32))

    out, lo, hi = {}, float("inf"), float("-inf")
    for food, stack in per_food.items():
        if not stack:
            continue
        arr = np.stack(stack)                      # (n_participants, frames, freqs)
        if method == "normalised_mean":
            mn = arr.min(axis=(1, 2), keepdims=True)
            mx = arr.max(axis=(1, 2), keepdims=True)
            arr = (arr - mn) / np.maximum(mx - mn, 1e-9)
            z = arr.mean(axis=0)
        elif method == "mean":
            z = arr.mean(axis=0)
        elif method == "max":
            z = arr.max(axis=0)
        else:
            z = np.median(arr, axis=0)
        lo = min(lo, float(z.min())); hi = max(hi, float(z.max()))
        out[food] = {"z": np.round(z, 3).tolist(), "n": int(arr.shape[0])}

    if not np.isfinite(lo):
        lo, hi = 0.0, 1.0
    return {
        "channel": channel, "method": method, "side": side, "seconds": seconds,
        "f": freqs or [], "zmin": round(lo, 3), "zmax": round(hi, 3),
        "foods": [f for f in FOODS if f in out], "by_food": out,
    }

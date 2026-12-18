"""Audio layer for /signal-viewer — the contact microphone, on the sensor clock.

The contact-mic recordings are the third modality of the controlled sessions
(`data/raw_data/Study_data_P#/P#_<food>.wav`, mono 16-bit 48 kHz). They are what the chew
annotations were made on, so being able to look at them BESIDE the earring
channels — same time axis, same cursor, same chew rail — is the difference
between "there is a transient here" and "that transient is the chew".

Four things drive the shape of this module.

IT IS A SEPARATE MODULE BECAUSE 48 kHz IS NOT 50 Hz. `viewer_data` is written
around a single global `FS = 50`: its auto window length, its Nyquist, its
column budget, its `derive()` all assume the stage-1 grid. Folding a 960x faster
stream into that would mean threading an `fs` through every one of them and
would leave the sensor path one careless edit away from a wrong axis. Instead
this module owns the audio and BORROWS the DSP that is genuinely shared — the
window vectors, the per-frame detrend, the area-weighted band warp, the peak
tracker — so the two paths cannot drift apart on what a spectrogram means.

THE AUDIO CLOCK IS DERIVED, NOT RECORDED. A wav has no wall-clock stamp; it is
placed on the session timeline by the tap alignment, exactly as stage 2 places
the chews:

    unix_ms = start_ms + (audio_seconds + audio_offset_s) * 1000

`start_ms` and `audio_offset_s` are READ BACK from the stage-2 record for that
food (`session_dataset_v2/Study_data_P#__<food>.npz`, meta), never recomputed
here. Re-deriving the offset would mean this page could disagree with the
dataset every model is trained on; reading the product means the audio you see
is the audio the pipeline used, and `audio_offset_source` travels with it so the
page can say whether the offset was tap-derived or eyeballed.

That also fixes the extent: the audio runs only where a food block was aligned.
Between the blocks — and for any food without a stage-2 record — there is no
audio at all, and those stretches are returned as gaps and hatched, not drawn as
silence. Silence is a measurement; no recording is not.

NOTHING READS A WHOLE WAV TO DRAW A PANEL. 250 s of 48 kHz is 12 M samples, and
a session is six of those. Two paths instead: a per-file min/max/mean/mean-square
ENVELOPE at a 512-sample hop (10.7 ms, ~370 kB per food) cached beside the
session caches, which serves any view wide enough that a pixel spans more than
one hop; and direct random access into the wav (`wave.setpos`) for the zoomed-in
views where real samples are what is being asked for. The STFT never reads
between its frames either — past a hop of one window it seeks per chunk of
frames, so a whole-session spectrogram costs the frames it draws, not the file.
"""
from __future__ import annotations

import base64
import glob
import hashlib
import io
import json
import os
import wave
from collections import OrderedDict

import numpy as np

import analysis_data
import viewer_data as V

AUDIO_ROOT = os.path.join(analysis_data.REPO_ROOT, "data", "raw_data")

# One channel, but the same shape as viewer_data.CHANNELS so the picker, the URL
# state and the panel list treat it like any other row.
CHANNELS = OrderedDict([
    ("audio", {"label": "Contact microphone", "unit": "full scale",
               "group": "Audio (contact mic)", "col": None}),
])

# Envelope resolution. 512 samples is 10.7 ms at 48 kHz -- finer than one pixel
# at any span wider than ~10 s on a 1,000 px panel, which is exactly the range
# the envelope is for. Below that the reader goes to the file.
ENV_HOP = 512

# Real samples are read up to this many per clip per request. 600 k is ~12 s of
# 48 kHz and about 1.2 MB of int16 -- above it the envelope is not just cheaper,
# it is also all a panel of a few thousand pixels can show.
NATIVE_MAX = 600_000

# Playback download cap. 60 s of 48 kHz mono 16-bit is 5.8 MB.
MAX_CLIP_S = 60.0

# Audio STFT windows, in samples. 1024 at 48 kHz is 21 ms / 47 Hz -- a chew
# crunch is a few ms of broadband noise, so the useful range sits well below
# what the 50 Hz channels use.
NPERSEG_CHOICES = [256, 512, 1024, 2048, 4096, 8192]

_CLIPS: dict[str, list[dict]] = {}


def channel_groups() -> list[dict]:
    """CHANNELS folded into the picker's groups — same shape as viewer_data's."""
    out: "OrderedDict[str, list]" = OrderedDict()
    for key, meta in CHANNELS.items():
        out.setdefault(meta["group"], []).append(
            {"key": key, "label": meta["label"], "unit": meta["unit"]})
    return [{"group": g, "channels": cs} for g, cs in out.items()]


# ---------------------------------------------------------------------------
# Wav access
# ---------------------------------------------------------------------------

class _Wav:
    """A wav opened once, read from many times, normalised to [-1, 1].

    Kept as an object rather than a read-one-range function because the STFT
    seeks dozens of times per clip and reopening the file for each would be the
    dominant cost of a wide view.
    """

    def __init__(self, path: str):
        self.path = path
        self.wf = wave.open(path, "rb")
        self.fs = self.wf.getframerate()
        self.n = self.wf.getnframes()
        self.ch = self.wf.getnchannels()
        self.width = self.wf.getsampwidth()
        if self.width not in (1, 2, 4):
            self.wf.close()
            raise ValueError(f"{os.path.basename(path)}: "
                             f"{self.width * 8}-bit PCM is not supported")

    def close(self):
        try:
            self.wf.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def read(self, start: int, count: int) -> np.ndarray:
        """`count` frames from `start`, float32 in [-1, 1], zero-padded at the ends.

        Padding rather than a short array: every caller is filling a slot on a
        time axis, and a short read would silently shift the samples that follow
        it earlier in time.
        """
        out = np.zeros(max(0, count), dtype=np.float32)
        if count <= 0:
            return out
        a = max(0, start)
        b = min(self.n, start + count)
        if b <= a:
            return out
        self.wf.setpos(a)
        raw = self.wf.readframes(b - a)
        y = self._decode(raw)
        out[a - start:a - start + y.size] = y
        return out

    def _decode(self, raw: bytes) -> np.ndarray:
        if self.width == 1:                       # 8-bit PCM is unsigned
            y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif self.width == 2:
            y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        else:
            y = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        if self.ch > 1:                           # downmix; the mic is mono anyway
            y = y[:y.size - (y.size % self.ch)].reshape(-1, self.ch).mean(axis=1)
        return y


# ---------------------------------------------------------------------------
# Clips: which wav covers which stretch of the session timeline
# ---------------------------------------------------------------------------

def _clip_list(session_id: str) -> list[dict]:
    """Every aligned food of this participant, as a placed audio clip.

    Cached per session id in memory: it is six .npz meta reads and six wav
    headers, and it is wanted on every series, spectrogram and playback call.
    """
    if session_id in _CLIPS:
        return _CLIPS[session_id]

    pid = session_id.split("_")[0]
    out: list[dict] = []
    pat = os.path.join(V.SESSION_DS, f"Study_data_{pid}__*.npz")
    for f in sorted(glob.glob(pat)):
        try:
            with np.load(f, allow_pickle=True) as z:
                if "meta" not in z.files:
                    continue
                meta = json.loads(str(z["meta"]))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
        food = meta.get("food") or os.path.basename(f).split("__")[-1][:-4]
        wav = os.path.join(AUDIO_ROOT, f"Study_data_{pid}", f"{pid}_{food}.wav")
        rec = {
            "food": food,
            "path": wav,
            "start_ms": int(meta.get("start_ms", 0)),
            "end_ms": int(meta.get("end_ms", 0)),
            "offset_s": float(meta.get("audio_offset_s", 0.0)),
            "offset_source": str(meta.get("audio_offset_source", "unknown")),
            "tap_residual_ms": meta.get("tap_residual_ms"),
            "needs_review": bool(meta.get("needs_review", False)),
            "lr_lag_ms": meta.get("lr_lag_applied_ms"),
            "missing": None,
        }
        if not os.path.isfile(wav):
            rec["missing"] = f"no {os.path.basename(wav)} under data/raw_data/Study_data_{pid}"
            out.append(rec)
            continue
        try:
            with _Wav(wav) as w:
                rec["fs"] = w.fs
                rec["n_frames"] = w.n
        except (wave.Error, OSError, ValueError) as e:
            rec["missing"] = f"{os.path.basename(wav)}: {e}"
            out.append(rec)
            continue
        # The one place audio time becomes session time. Same expression stage 2
        # uses to place a chew: unix = start_ms + (audio_s + offset_s) * 1000.
        rec["t0"] = rec["start_ms"] + rec["offset_s"] * 1000.0
        rec["t1"] = rec["t0"] + rec["n_frames"] * 1000.0 / rec["fs"]
        rec["duration_s"] = round(rec["n_frames"] / rec["fs"], 3)
        out.append(rec)

    out.sort(key=lambda r: r.get("t0", r["start_ms"]))
    _CLIPS[session_id] = out
    return out


def _playable(session_id: str) -> list[dict]:
    return [c for c in _clip_list(session_id) if not c["missing"]]


def clips(session_id: str) -> dict:
    """What audio exists for this session, and how it was placed.

    Fetched once per session by the page: the clip table is what tells a reader
    that the stretch they are looking at has no microphone rather than a silent
    one, and `offset_source` is what tells them how much to trust the placement.
    """
    V.load(session_id)                      # validates the id the same way
    recs = _clip_list(session_id)
    ok = [c for c in recs if not c["missing"]]
    side = session_id.rsplit("_", 1)[-1]
    notes: list[str] = []
    bad = [c for c in recs if c["missing"]]
    if bad:
        notes.append(f"{len(bad)} food block(s) without usable audio: "
                     + "; ".join(f"{c['food']} — {c['missing']}" for c in bad[:3]))
    if not ok:
        notes.append(
            f"no contact-microphone audio for {session_id.split('_')[0]} — the wavs "
            f"live in data/raw_data/Study_data_P#/ and are placed by the stage-2 record, so "
            f"a participant with no stage-2 output has no audio here either")
    eyeballed = [c["food"] for c in ok if not c["offset_source"].startswith("tap")]
    if eyeballed:
        notes.append(
            f"offset set by eye, not from the calibration taps, on: "
            f"{', '.join(eyeballed)} — expect up to ~150 ms of placement error "
            f"there (pipeline/stage2_dataset/align/tap_refine.py)")
    if side == "L" and ok:
        lags = [c["lr_lag_ms"] for c in ok if c["lr_lag_ms"] is not None]
        if lags:
            notes.append(
                f"the audio was aligned to the RIGHT earring. This is the left one, "
                f"whose stage-1 samples are on their own clock — about "
                f"{float(np.median(lags)):+.0f} ms from the right's. The chew rail "
                f"carries the same offset, so audio and ticks agree with each other "
                f"but sit that far from the left-earring trace.")
    return {
        "session": session_id,
        "fs": ok[0]["fs"] if ok else None,
        "channels": channel_groups(),
        "npersegs": NPERSEG_CHOICES,
        "max_clip_s": MAX_CLIP_S,
        "clips": [{k: c[k] for k in
                   ("food", "t0", "t1", "duration_s", "offset_s", "offset_source",
                    "tap_residual_ms", "needs_review", "fs")} for c in ok],
        "unusable": [{"food": c["food"], "why": c["missing"]} for c in bad],
        "coverage_ms": int(sum(c["t1"] - c["t0"] for c in ok)),
        "notes": notes,
    }


def gaps(session_id: str, t0: float, t1: float) -> list[dict]:
    """The stretches of [t0, t1] no clip covers, as viewer_data.gaps shapes them.

    Drawn hatched, like a sensor dropout, because it is the same statement: not
    "the microphone recorded nothing", but "there is no recording here".
    """
    recs = _playable(session_id)
    out: list[dict] = []
    cur = float(t0)
    for c in sorted(recs, key=lambda r: r["t0"]):
        if c["t1"] <= t0 or c["t0"] >= t1:
            continue
        if c["t0"] > cur:
            out.append({"t0": int(cur), "t1": int(min(c["t0"], t1)),
                        "ms": int(min(c["t0"], t1) - cur)})
        cur = max(cur, c["t1"])
        if cur >= t1:
            break
    if cur < t1:
        out.append({"t0": int(cur), "t1": int(t1), "ms": int(t1 - cur)})
    return [g for g in out if g["ms"] > 0]


# ---------------------------------------------------------------------------
# Envelope cache
# ---------------------------------------------------------------------------

def _env_path(path: str) -> str:
    st = os.stat(path)
    key = f"{os.path.basename(path)}|{st.st_mtime_ns}|{st.st_size}|{ENV_HOP}|v1"
    return os.path.join(V.CACHE_DIR,
                        f"audioenv_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz")


def _envelope(path: str) -> dict:
    """Per-hop min, max, mean and mean-square for one wav.

    Mean and mean-square are carried alongside the extremes so the panel header
    can print an EXACT mean and rms for the visible range without reading the
    file: the mean of the per-hop means is the mean, and the root of the mean of
    the per-hop mean-squares is the rms. Deriving them from min/max instead
    would put a number in the header that is not the number.
    """
    cache = _env_path(path)
    if os.path.exists(cache):
        try:
            with np.load(cache) as z:
                return {k: z[k] for k in z.files}
        except (OSError, ValueError):
            pass                                # rebuild rather than fail

    with _Wav(path) as w:
        nh = w.n // ENV_HOP
        mn = np.zeros(nh, np.float32); mx = np.zeros(nh, np.float32)
        mu = np.zeros(nh, np.float32); ms = np.zeros(nh, np.float32)
        step = 4096                             # hops per read: ~2 M samples
        for a in range(0, nh, step):
            k = min(step, nh - a)
            y = w.read(a * ENV_HOP, k * ENV_HOP).reshape(k, ENV_HOP)
            mn[a:a + k] = y.min(axis=1)
            mx[a:a + k] = y.max(axis=1)
            mu[a:a + k] = y.mean(axis=1)
            ms[a:a + k] = (y.astype(np.float64) ** 2).mean(axis=1)
        fs = w.fs
    env = {"mn": mn, "mx": mx, "mu": mu, "ms": ms,
           "hop": np.int64(ENV_HOP), "fs": np.int64(fs)}
    try:
        os.makedirs(V.CACHE_DIR, exist_ok=True)
        np.savez_compressed(cache, **env)
    except OSError:
        pass                                    # a read-only cache dir is not fatal
    return env


# ---------------------------------------------------------------------------
# 1-D waveform
# ---------------------------------------------------------------------------

def _minmax_pairs(t: np.ndarray, y: np.ndarray, max_points: int) -> dict:
    """Min/max decimation, like viewer_data._minmax but on a FLOAT ms axis.

    The float axis is the whole difference. At 48 kHz consecutive samples are
    0.021 ms apart, so rounding times to whole milliseconds — which is all the
    50 Hz path ever needs — would stack up to 48 samples on one x position and
    draw a 200 ms view as a staircase of 200 steps.
    """
    n = int(t.size)
    if n == 0:
        return {"t0": 0, "t1": 0, "n": 0, "t": [], "y": [], "decimated": False}
    r = lambda v: round(float(v), 3)                                    # noqa: E731
    if n <= max_points:
        return {"t0": r(t[0]), "t1": r(t[-1]), "n": n,
                "t": [r(v) for v in t], "y": [round(float(v), 6) for v in y],
                "decimated": False}
    buckets = max(1, max_points // 2)
    edges = np.linspace(0, n, buckets + 1).astype(np.int64)
    ts: list[float] = []
    ys: list[float] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = y[a:b]
        lo = int(np.argmin(seg)); hi = int(np.argmax(seg))
        for k in sorted({lo, hi}):
            ts.append(r(t[a + k])); ys.append(round(float(seg[k]), 6))
    return {"t0": r(t[0]), "t1": r(t[-1]), "n": n, "t": ts, "y": ys,
            "decimated": True}


def _clip_segment(clip: dict, t0: float, t1: float, max_points: int
                  ) -> tuple[dict | None, dict]:
    """One clip's contribution to the visible trace, plus its exact statistics."""
    fs = clip["fs"]
    a_ms = max(float(t0), clip["t0"])
    b_ms = min(float(t1), clip["t1"])
    if b_ms <= a_ms:
        return None, {}
    i0 = max(0, int(np.floor((a_ms - clip["t0"]) * fs / 1000.0)))
    i1 = min(clip["n_frames"], int(np.ceil((b_ms - clip["t0"]) * fs / 1000.0)))
    if i1 <= i0:
        return None, {}
    n = i1 - i0

    if n <= NATIVE_MAX:
        with _Wav(clip["path"]) as w:
            y = w.read(i0, n).astype(np.float64)
        t = clip["t0"] + (np.arange(i0, i1, dtype=np.float64) * 1000.0 / fs)
        seg = _minmax_pairs(t, y, max_points)
        st = {"min": float(y.min()), "max": float(y.max()),
              "sum": float(y.sum()), "sumsq": float((y ** 2).sum()), "n": n}
    else:
        env = _envelope(clip["path"])
        hop = int(env["hop"])
        h0 = max(0, i0 // hop)
        h1 = min(int(env["mn"].size), i1 // hop + 1)
        if h1 <= h0:
            return None, {}
        mn, mx = env["mn"][h0:h1], env["mx"][h0:h1]
        mu, ms = env["mu"][h0:h1], env["ms"][h0:h1]
        # Each hop contributes its own min and max, in time order, so a single
        # loud transient survives every level of zoom-out.
        nh = h1 - h0
        keep = max(2, min(nh, max(1, max_points // 2)))
        edges = np.linspace(0, nh, keep + 1).astype(np.int64)
        ts: list[float] = []
        ys: list[float] = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            lo = float(mn[a:b].min()); hi = float(mx[a:b].max())
            tc = clip["t0"] + ((h0 + (a + b) / 2.0) * hop) * 1000.0 / fs
            ts.append(round(tc, 3)); ys.append(round(lo, 6))
            ts.append(round(tc, 3)); ys.append(round(hi, 6))
        seg = {"t0": round(clip["t0"] + h0 * hop * 1000.0 / fs, 3),
               "t1": round(clip["t0"] + h1 * hop * 1000.0 / fs, 3),
               "n": n, "t": ts, "y": ys, "decimated": True}
        st = {"min": float(mn.min()), "max": float(mx.max()),
              "sum": float(mu.sum()) * hop, "sumsq": float(ms.sum()) * hop,
              "n": int(nh * hop)}
    seg["food"] = clip["food"]
    return seg, st


def waveform(session_id: str, t0: float, t1: float, max_points: int = 3000) -> dict:
    """The visible audio as one entry of a /api/viewer/series response."""
    recs = [c for c in _playable(session_id) if c["t1"] > t0 and c["t0"] < t1]
    span = max(1.0, float(t1) - float(t0))
    segs: list[dict] = []
    acc = {"min": np.inf, "max": -np.inf, "sum": 0.0, "sumsq": 0.0, "n": 0}
    for c in recs:
        share = max(64, int(max_points * min(1.0, (min(t1, c["t1"]) - max(t0, c["t0"]))
                                             / span)))
        seg, st = _clip_segment(c, t0, t1, share)
        if seg is None:
            continue
        segs.append(seg)
        acc["min"] = min(acc["min"], st["min"]); acc["max"] = max(acc["max"], st["max"])
        acc["sum"] += st["sum"]; acc["sumsq"] += st["sumsq"]; acc["n"] += st["n"]

    stats = None
    if acc["n"]:
        mean = acc["sum"] / acc["n"]
        stats = {"min": acc["min"], "max": acc["max"], "mean": mean,
                 "rms": float(np.sqrt(acc["sumsq"] / acc["n"])),
                 "std": float(np.sqrt(max(0.0, acc["sumsq"] / acc["n"] - mean ** 2))),
                 "n": acc["n"]}
    meta = CHANNELS["audio"]
    fs = recs[0]["fs"] if recs else None
    return {"channel": "audio", "label": meta["label"], "unit": meta["unit"],
            "segments": segs, "stats": stats, "n_samples": acc["n"],
            "fs": fs, "gaps": gaps(session_id, t0, t1),
            "clips": [c["food"] for c in recs]}


# ---------------------------------------------------------------------------
# 2-D spectrogram
# ---------------------------------------------------------------------------

def _auto_nperseg(n_view: int) -> int:
    """Window for a view of `n_view` audio samples: a power of two in [256, 8192].

    Tied to the view rather than fixed so a whole-session panel is not 21 ms
    windows stepping 6 s apart. It still cannot make a wide view continuous —
    when the hop outruns the window the shared code says so in a note.
    """
    if n_view <= 0:
        return 1024
    target = min(8192.0, max(512.0, n_view / 512.0))
    p = int(round(np.log2(target)))
    return int(min(8192, max(512, 2 ** p)))


def spectrogram(session_id: str, t0: float, t1: float, *,
                nperseg: int | None = None, overlap: float | None = None,
                hop: int | None = None, nfft_mult: int = 1,
                window: str = "hann", detrend: str = "mean",
                scale: str = "linear", fmin: float = 0.0,
                fmax: float | None = None, bands: int = 256,
                max_cols: int = 1800, overlays: bool = True) -> dict:
    """STFT of the contact mic over [t0, t1], one segment per audio clip.

    Same payload as viewer_data.spectrogram — dB quantised to uint16 and base64'd
    over the panel's own range — so the browser draws both with one code path and
    the colour, gain and gamma controls mean the same thing on either.
    """
    if scale not in V.SCALES:
        raise ValueError(f"unknown frequency scale {scale!r}")
    if window not in V.WINDOWS:
        window = "hann"
    if detrend not in V.DETRENDS:
        detrend = "mean"

    recs = [c for c in _playable(session_id) if c["t1"] > t0 and c["t0"] < t1]
    fs = recs[0]["fs"] if recs else 48000
    nyq = fs / 2.0
    notes: list[str] = []

    fmax = nyq if fmax is None else float(min(max(fmax, 1.0), nyq))
    fmin = float(min(max(fmin, 0.0), fmax - 1.0))
    bands = int(min(V.MAX_BANDS, max(32, bands)))
    max_cols = int(min(V.MAX_COLS, max(120, max_cols)))
    nfft_mult = int(min(8, max(1, nfft_mult)))

    if not recs:
        return _empty(session_id, t0, t1, fs, scale, fmin, fmax, bands,
                      ["no contact-microphone audio in this range"])

    n_view = int(round((min(t1, max(c["t1"] for c in recs))
                        - max(t0, min(c["t0"] for c in recs))) * fs / 1000.0))
    requested = nperseg
    nperseg = int(min(16384, max(64, nperseg or _auto_nperseg(n_view))))

    # Half a window of margin, as on the sensor path: a column is centred on its
    # window, so without it every clip comes back with a blank strip down each
    # edge that reads as missing data.
    margin = nperseg // 2 + 1

    ranges = []
    longest = 0
    for c in recs:
        i0 = max(0, int(np.floor((max(t0, c["t0"]) - c["t0"]) * fs / 1000.0)) - margin)
        i1 = min(c["n_frames"],
                 int(np.ceil((min(t1, c["t1"]) - c["t0"]) * fs / 1000.0)) + margin)
        if i1 - i0 > 0:
            ranges.append((c, i0, i1))
            longest = max(longest, i1 - i0)
    if not ranges:
        return _empty(session_id, t0, t1, fs, scale, fmin, fmax, bands,
                      ["no contact-microphone audio in this range"])
    if nperseg > longest:
        fitted = int(2 ** int(np.floor(np.log2(longest))))
        notes.append(
            f"window {nperseg} samples ({nperseg / fs * 1000:.1f} ms) is longer than "
            f"the {longest / fs:.2f} s of audio in view — reduced to {fitted}")
        nperseg = max(64, fitted)
        margin = nperseg // 2 + 1
    elif requested and requested != nperseg:
        notes.append(f"window clamped to {nperseg} samples")

    if hop:
        hop_v = int(min(nperseg, max(1, hop)))
    elif overlap is not None:
        hop_v = int(min(nperseg, max(1, round(nperseg * (1.0 - overlap)))))
    else:
        hop_v = max(1, int(round(max(1, n_view) / max_cols)))

    def n_cols(h: int) -> int:
        return int(sum(max(0, (b - a - nperseg) // h + 1) for _, a, b in ranges))

    total = n_cols(hop_v)
    if total > int(max_cols * V.COL_OVERSHOOT):
        for _ in range(8):
            hop_v = max(hop_v + 1, int(np.ceil(hop_v * total / max_cols)))
            total = n_cols(hop_v)
            if total <= max_cols:
                break
    if hop_v > nperseg:
        notes.append(
            f"time is subsampled at this span: the {nperseg / fs * 1000:.0f} ms "
            f"windows step {hop_v / fs * 1000:.0f} ms, so "
            f"{100 * (1 - nperseg / hop_v):.0f}% of the range falls between them — "
            f"zoom in, or lengthen the window, for continuous coverage")
    if total == 0:
        return _empty(session_id, t0, t1, fs, scale, fmin, fmax, bands,
                      notes + ["no window fits inside a clip here"])
    if total * bands > V.CELL_BUDGET:
        cut = max(64, int(V.CELL_BUDGET // max(1, total)))
        notes.append(
            f"{total:,} columns x {bands} bands exceeds the {V.CELL_BUDGET:,}-cell "
            f"payload budget — bands reduced to {cut}")
        bands = cut

    nfft = int(nperseg * nfft_mult)
    win = V._window_vec(window, nperseg)
    df = fs / nfft
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    edges = V._band_edges(scale, fmin, fmax, bands)
    centers = (np.sqrt(edges[:-1] * edges[1:]) if scale == "log"
               else 0.5 * (edges[:-1] + edges[1:]))
    band = (freqs >= fmin) & (freqs <= fmax)

    segs_out: list[dict] = []
    all_db: list[np.ndarray] = []
    for c, i0, i1 in ranges:
        starts = np.arange(0, (i1 - i0) - nperseg + 1, hop_v)
        if starts.size == 0:
            continue
        db, cen, pk = _clip_stft(c, i0, starts, nperseg, nfft, win, detrend, df,
                                 edges, freqs, band, overlays, fs)
        all_db.append(db)
        tc = c["t0"] + ((i0 + starts + nperseg // 2) * 1000.0 / fs)
        seg = {"t": [round(float(v), 3) for v in tc],
               "t0": round(c["t0"] + i0 * 1000.0 / fs, 3),
               "t1": round(c["t0"] + i1 * 1000.0 / fs, 3),
               "cols": int(starts.size), "food": c["food"], "_db": db}
        if overlays:
            seg["centroid"] = [None if not np.isfinite(v) else round(float(v), 3)
                               for v in cen]
            seg["peak"] = [round(float(v), 3) for v in pk]
        segs_out.append(seg)

    if not segs_out:
        return _empty(session_id, t0, t1, fs, scale, fmin, fmax, bands,
                      notes + ["no window fits inside a clip here"])

    zmax = float(max(float(d.max()) for d in all_db))
    zmin = float(min(float(d.min()) for d in all_db))
    zmin = max(zmin, zmax - V.QUANT_SPAN_DB)
    if zmax - zmin < 1e-6:
        zmax, zmin = zmin + 1.0, zmin
    q = 65535.0 / (zmax - zmin)
    for seg in segs_out:
        db = seg.pop("_db")
        u16 = np.round((np.clip(db, zmin, zmax) - zmin) * q).astype("<u2")
        seg["z"] = base64.b64encode(u16.tobytes()).decode("ascii")

    widths = np.diff(edges)
    if float(widths.max()) * 4.0 < df:
        notes.append(
            f"every display band ({widths.min():.1f}–{widths.max():.1f} Hz) is finer "
            f"than the {df:.1f} Hz transform resolution — the vertical detail is "
            f"interpolation; lengthen the window to resolve more")
    elif float(widths.min()) * 4.0 < df:
        cross = int(np.searchsorted(widths, df))
        notes.append(
            f"below ~{edges[min(cross, bands)]:.0f} Hz the display bands are finer "
            f"than the {df:.1f} Hz transform resolution — that part of the axis is "
            f"interpolated, not resolved")
    if len(segs_out) < len(recs):
        notes.append(f"{len(recs) - len(segs_out)} clip(s) in view are shorter than "
                     f"one window and could not be transformed")

    return {
        "session": session_id, "channel": "audio",
        "label": CHANNELS["audio"]["label"], "unit": CHANNELS["audio"]["unit"],
        "fs": fs, "nyquist": nyq, "t0": float(t0), "t1": float(t1),
        "scale": scale, "fmin": fmin, "fmax": fmax, "bands": bands,
        "fmin_eff": round(float(edges[0]), 6),
        "edges": [round(float(v), 4) for v in edges],
        "centers": [round(float(v), 4) for v in centers],
        "nperseg": nperseg, "hop": hop_v, "nfft": nfft, "window": window,
        "detrend": detrend, "cols": int(total),
        "df_hz": round(df, 4), "res_hz": round(fs / nperseg, 4),
        "win_s": round(nperseg / fs, 5), "hop_s": round(hop_v / fs, 5),
        "overlap": round(1.0 - hop_v / nperseg, 4),
        "zmin": round(zmin, 4), "zmax": round(zmax, 4),
        "quant": 65535, "scale_report": V.scale_report(scale, fmin, fmax),
        "gaps": gaps(session_id, t0, t1),
        "segments": segs_out, "notes": notes,
    }


def _clip_stft(clip: dict, i0: int, starts: np.ndarray, nperseg: int, nfft: int,
               win: np.ndarray, detrend: str, df: float, edges: np.ndarray,
               freqs: np.ndarray, band: np.ndarray, overlays: bool, fs: int):
    """`starts` frames of one clip, read in blocks rather than whole.

    The block is the span the chunk's own frames touch, so a hop wider than the
    window reads only around each frame instead of the file between them: a
    whole-session panel costs ~2 M samples, not 70 M.
    """
    nb = int(starts.size)
    db = np.empty((nb, edges.size - 1), dtype=np.float64)
    cen = np.full(nb, np.nan) if overlays else None
    pk = np.zeros(nb) if overlays else None
    hop = int(starts[1] - starts[0]) if nb > 1 else nperseg
    # ~8 M samples of int16 per read, and never fewer than one frame.
    chunk = max(1, int(8_000_000 // max(1, hop)))
    with _Wav(clip["path"]) as w:
        for a in range(0, nb, chunk):
            s = starts[a:a + chunk]
            lo = int(i0 + s[0])
            n = int(s[-1] - s[0]) + nperseg
            y = w.read(lo, n).astype(np.float64)
            local = (s - s[0]).astype(np.int64)
            d, c, p = V._analyse(y, local, nperseg, nfft, win, detrend, df, edges,
                                 freqs, band, overlays, fs=fs)
            db[a:a + s.size] = d
            if overlays:
                cen[a:a + s.size] = c
                pk[a:a + s.size] = p
    return db, cen, pk


def _empty(session_id, t0, t1, fs, scale, fmin, fmax, bands, notes):
    return {"session": session_id, "channel": "audio",
            "label": CHANNELS["audio"]["label"], "unit": CHANNELS["audio"]["unit"],
            "fs": fs, "nyquist": fs / 2.0, "t0": float(t0), "t1": float(t1),
            "scale": scale, "fmin": fmin, "fmax": fmax, "bands": bands,
            "fmin_eff": max(fmin, V.LOG_FLOOR_HZ) if scale == "log" else fmin,
            "edges": [], "centers": [], "segments": [], "cols": 0,
            "nperseg": 0, "hop": 0, "nfft": 0, "window": "", "detrend": "",
            "df_hz": 0, "res_hz": 0, "win_s": 0, "hop_s": 0, "overlap": 0,
            "zmin": 0, "zmax": 1, "quant": 65535,
            "scale_report": V.scale_report(scale, fmin, fmax),
            "gaps": gaps(session_id, t0, t1), "notes": notes}


# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------

def clip_wav(session_id: str, t0: float, t1: float) -> tuple[bytes, dict]:
    """[t0, t1] of the session timeline as one wav, for the page to play.

    Built on the TIMELINE, not by concatenating clips: the buffer is the full
    span, silence where no clip covers it, so the playhead the page draws stays
    registered to the traces above it for the whole clip. A concatenation would
    run ahead of the cursor by however much no-audio it skipped.
    """
    recs = _playable(session_id)
    if not recs:
        raise ValueError("no contact-microphone audio for this session")
    fs = recs[0]["fs"]
    span_s = (float(t1) - float(t0)) / 1000.0
    if span_s <= 0:
        raise ValueError("empty range")
    truncated = False
    if span_s > MAX_CLIP_S:
        t1 = float(t0) + MAX_CLIP_S * 1000.0
        span_s = MAX_CLIP_S
        truncated = True

    n = int(round(span_s * fs))
    buf = np.zeros(n, dtype=np.float32)
    covered = 0
    for c in recs:
        if c["t1"] <= t0 or c["t0"] >= t1:
            continue
        a_ms = max(float(t0), c["t0"])
        b_ms = min(float(t1), c["t1"])
        dst = int(round((a_ms - t0) * fs / 1000.0))
        src = int(round((a_ms - c["t0"]) * fs / 1000.0))
        cnt = min(int(round((b_ms - a_ms) * fs / 1000.0)), n - dst)
        if cnt <= 0:
            continue
        with _Wav(c["path"]) as w:
            buf[dst:dst + cnt] = w.read(src, cnt)
        covered += cnt

    pcm = np.clip(buf, -1.0, 1.0)
    pcm = np.round(pcm * 32767.0).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(pcm.tobytes())
    return out.getvalue(), {"fs": fs, "t0": float(t0), "t1": float(t1),
                            "n": n, "covered": covered, "truncated": truncated}

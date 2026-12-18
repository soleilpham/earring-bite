"""Chew review web app: video + contact-mic audio in sync, every chew track on one
timeline, and an editable 'review' track that a reviewer corrects and saves.

Read-only inputs (never modified):
  (paths relative to the repo root, two levels up)
  data/raw_data/Study_data_P#/P#_<food>{_video}.mov   video (+ its own audio)
  data/raw_data/Study_data_P#/P#_<food>.wav / .txt   contact-mic audio + annotated key presses
  chew_detection/video/outputs/<sid>/          video chews, bites, bouts, jaw signal,
                                               annotated mp4, audio_offset.json
  chew_detection/audio/outputs/                audio-model predictions + per-frame scores
  chew_detection/audio/features/<sid>_mel64.npy   log-mel for the spectrogram lane
  ./vendor/label_explain/                      label-analysis exports + rule detector (vendored copy)

Written:  ./reviews/<sid>.json (+ ./reviews/history/ snapshots, ./reviews/log/<sid>__<reviewer>.jsonl change log)

Time base: everything sent to the browser is VIDEO time.
  video_time = wav_time + offset_s     (offset_s from chew_detection/video/outputs/<sid>/audio_offset.json)

Run (from annotation_app/v1):  ../../.venv/bin/python server.py  [--port N]   ->  http://127.0.0.1:N
      port: --port, else $REVIEW_PORT, else 8765
"""
import argparse, csv, glob, io, json, os, re, shutil, threading, time, uuid
from functools import lru_cache

import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # repo root (annotation_app/v1 -> ..)
DATA = os.path.join(ROOT, "data", "raw_data")
FACE = os.path.join(ROOT, "chew_detection", "video", "outputs")
AUD = os.path.join(ROOT, "chew_detection", "audio")
REV = os.path.join(HERE, "reviews")
os.makedirs(os.path.join(REV, "history"), exist_ok=True)

AUDIO_PRED_FILES = {   # name shown in UI -> out-of-fold prediction file (wav time)
    "ensemble": "outputs/ensemble_best_preds.npz",
    "cnn": "outputs/cnn_preds_noaug_long.npz",
    "dsp": "outputs/dsp_preds.npz",
}
AUDIO_SCORE_FILE = "outputs/cnn_scores_noaug_long.npz"
# label-explain analysis (vendor/label_explain/gui/, wav time): per-key-press evidence
# categories, interpretable feature curves and the rule-based detector ("rules" audio model)
LXDIR = os.path.join(HERE, "vendor", "label_explain")   # vendored from chew pipeline audit/cycle2/label_explain
LX = os.path.join(LXDIR, "gui")
LX_LANES = [   # (curve in <sid>_features.npz, lane name, colour, shown by default)
    ("decay_db", "fast decay after the burst", "#ff9f6b", True),
    ("evidence", "rule evidence", "#e3d26f", False),
]
SID_RE = re.compile(r"^P\d+_[a-z]+$")

_review_lock = threading.Lock()
app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")


@app.errorhandler(Exception)
def _api_error(e):
    """API errors come back as JSON (the client shows the message), pages keep Flask's default."""
    from werkzeug.exceptions import HTTPException
    code = e.code if isinstance(e, HTTPException) else 500
    if not request.path.startswith("/api/"):
        return (e if isinstance(e, HTTPException) else Response("server error", 500))
    if code == 500:
        import traceback; traceback.print_exc()
    return jsonify(dict(ok=False, error=f"{type(e).__name__}: {getattr(e, 'description', None) or e}")), code


# ----------------------------------------------------------------------------- discovery
def _sid_ok(sid):
    if not SID_RE.fullmatch(sid):
        abort(404)
    return sid


def _mov_ok(path):
    """True if the QuickTime/MP4 file has a top-level 'moov' atom (P9_rice_video.mov has none:
    "moov atom not found"; the browser cannot play it, and the app would wait on its clock)."""
    try:
        with open(path, "rb") as f:
            size, pos = os.fstat(f.fileno()).st_size, 0
            while pos + 8 <= size:
                f.seek(pos); h = f.read(8); n = int.from_bytes(h[:4], "big")
                if h[4:] == b"moov":
                    return True
                if n == 1:
                    n = int.from_bytes(f.read(8), "big")
                if n < 8:
                    return False
                pos += n
    except OSError:
        pass
    return False


@lru_cache(maxsize=1)
def sessions():
    out = {}
    for wav in sorted(glob.glob(os.path.join(DATA, "Study_data_P*", "P*_*.wav"))):
        sid = os.path.basename(wav)[:-4]
        if not SID_RE.fullmatch(sid):
            continue
        pdir = os.path.dirname(wav)
        movs = [m for m in sorted(glob.glob(os.path.join(pdir, sid + "*.mov"))) if "copy" not in m and _mov_ok(m)]
        fdir = os.path.join(FACE, sid)
        ann = os.path.join(fdir, f"{sid}_chews.mp4")
        out[sid] = dict(
            sid=sid, pid=sid.split("_")[0], food=sid.split("_")[1], wav=wav,
            txt=wav[:-4] + ".txt" if os.path.exists(wav[:-4] + ".txt") else None,
            video=movs[0] if movs else None,
            annotated=ann if os.path.exists(ann) else None,
            face=os.path.exists(os.path.join(fdir, "chews.csv")),
        )
        if sync_of(sid) == "no_overlap":   # the video is a different take from the wav: review as audio only
            out[sid].update(video=None, annotated=None, face=False)
    return out


def _sess(sid):
    s = sessions().get(_sid_ok(sid))
    if not s:
        abort(404)
    return s


def offset_of(sid):
    """(offset_s, xcorr_z, known). offset_s already includes the .mov audio-stream start and any
    audited correction (chew_detection/video/offset_overrides.json)."""
    p = os.path.join(FACE, sid, "audio_offset.json")
    if os.path.exists(p):
        d = json.load(open(p))
        if d.get("offset_s") is None:          # no_overlap: video and wav are different takes
            return 0.0, 0.0, False
        return float(d["offset_s"]), float(d.get("xcorr_z", 0)), True
    return 0.0, 0.0, False



def sync_of(sid):
    p = os.path.join(FACE, sid, "audio_offset.json")
    return json.load(open(p)).get("sync", "") if os.path.exists(p) else ""


def tap_of(sid):
    """Check against the 3 calibration slaps on the right earring (tap_confirmed, tap_corrected, ...)."""
    p = os.path.join(FACE, sid, "audio_offset.json")
    return (json.load(open(p)).get("tap") or "") if os.path.exists(p) else ""


def load_labels(txt):
    t = []
    if txt:
        for line in open(txt):
            p = line.split()
            if p:
                try: t.append(float(p[0]))
                except ValueError: pass
    t = np.sort(np.asarray(t, float))
    return t[np.r_[True, np.diff(t) >= 0.2]] if len(t) > 1 else t   # drop key-repeat labels (audit)


@lru_cache(maxsize=8)
def _npz(path):
    return dict(np.load(path)) if os.path.exists(path) else {}


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- matching
def match(pred, true, tol):
    """Greedy one-to-one matching by distance (= chew_detection/audio/common.py match()). Returns tp."""
    pred, true = np.sort(np.asarray(pred, float)), np.sort(np.asarray(true, float))
    if not len(pred) or not len(true):
        return 0
    pairs = []
    for i, p in enumerate(pred):
        lo, hi = np.searchsorted(true, p - tol), np.searchsorted(true, p + tol, "right")
        pairs += [(abs(true[j] - p), i, j) for j in range(lo, hi)]
    pairs.sort()
    up, ut = set(), set()
    for _, i, j in pairs:
        if i not in up and j not in ut:
            up.add(i); ut.add(j)
    return len(up)


def prf(pred, true, tol):
    tp = match(pred, true, tol)
    P = tp / len(pred) if len(pred) else 0.0
    R = tp / len(true) if len(true) else 0.0
    return dict(n=len(pred), tp=tp, precision=P, recall=R, f1=2 * P * R / (P + R) if P + R else 0.0)


# ----------------------------------------------------------------------------- session payload
def session_payload(sid):
    s = _sess(sid)
    off, z, has_off = offset_of(sid)
    lab_w = load_labels(s["txt"])
    d = dict(sid=sid, pid=s["pid"], food=s["food"], offset=off, offset_z=z, offset_known=has_off, sync=sync_of(sid), tap=tap_of(sid),
             has_video=bool(s["video"]), has_annotated=bool(s["annotated"]), has_face=s["face"])
    d["labels"] = (lab_w + off).tolist()      # full precision: matching at +-tol must equal the Python recompute

    # facial pipeline (already video time)
    fdir = os.path.join(FACE, sid)
    ch = _read_csv(os.path.join(fdir, "chews.csv"))
    d["video_chews"] = [float(r["t"]) for r in ch]
    d["video_open"] = [round(float(r["open_t"]), 4) for r in ch]
    d["video_prom"] = [round(float(r["prominence"]), 3) for r in ch]
    d["bites"] = [round(float(r["t"]), 4) for r in _read_csv(os.path.join(fdir, "bites.csv"))]
    d["bouts"] = [[float(r["start_s"]), float(r["end_s"])] for r in _read_csv(os.path.join(fdir, "bouts.csv"))]
    sig = os.path.join(fdir, "signals.csv")
    if os.path.exists(sig):
        a = np.genfromtxt(sig, delimiter=",", names=True, usecols=("t", "jaw", "face_found"))
        t = a["t"]
        # resample onto an exact uniform grid: the client draws v[i] at t0 + i*dt, and a median dt
        # from 5-decimal times (or a dropped-frame gap) drifted up to 0.2 s against the chew markers
        dt = float((t[-1] - t[0]) / (len(t) - 1)) if len(t) > 1 else 1 / 30
        tu = t[0] + np.arange(len(t)) * dt
        jaw = np.interp(tu, t, np.nan_to_num(a["jaw"]))
        near = np.clip(np.searchsorted(t, tu), 0, len(t) - 1)
        prev = np.clip(near - 1, 0, len(t) - 1)
        near = np.where(np.abs(t[prev] - tu) < np.abs(t[near] - tu), prev, near)
        d["jaw"] = dict(t0=float(t[0]), dt=dt, v=np.round(jaw, 3).tolist(),
                        face=a["face_found"][near].astype(int).tolist())

    # audio models (wav time -> video time)
    d["audio_preds"] = {}
    for name, rel in AUDIO_PRED_FILES.items():
        z_ = _npz(os.path.join(AUD, rel))
        if sid in z_:
            d["audio_preds"][name] = (np.sort(z_[sid].astype(float)) + off).tolist()
    rp = os.path.join(LX, f"{sid}_rule_preds.npy")
    if os.path.exists(rp):   # rule-based detector, key-press convention (wav s)
        d["audio_preds"]["rules"] = (np.sort(np.load(rp).astype(float)) + off).tolist()
    # evidence category of each key press (aligned with d["labels"]; None where the analysis has no row)
    d["label_cats"] = None
    lc = _read_csv(os.path.join(LX, f"{sid}_labels.csv"))
    if lc and len(lab_w):
        lt = np.array([float(r["t"]) for r in lc])
        o = np.argsort(lt); lt = lt[o]
        cats = []
        for t in lab_w:
            i = int(np.clip(np.searchsorted(lt, t), 0, len(lt) - 1))
            j = min((k for k in (i - 1, i) if 0 <= k < len(lt)), key=lambda k: abs(lt[k] - t))
            r = lc[o[j]]
            cats.append(dict(cat=r["cat"], reason=r.get("reason", "")) if abs(lt[j] - t) < 0.01 else None)
        d["label_cats"] = cats
    sc = _npz(os.path.join(AUD, AUDIO_SCORE_FILE))
    if sid in sc:
        v = sc[sid].astype(np.float32)
        # full 100 Hz (a 2:1 max-pool put each value up to 10 ms early); frame k is at k/100 s wav time
        d["audio_score"] = dict(t0=off, dt=0.01, v=np.round(v, 3).tolist())
    d["duration"] = _duration(s, off)
    d["video_span"] = None
    if d["has_video"]:
        vend = None
        sigp = os.path.join(fdir, "signals.csv")
        if os.path.exists(sigp):
            with open(sigp) as f:
                last = None
                for last in f:
                    pass
            try:
                vend = float(last.split(",")[0])
            except (AttributeError, ValueError):
                vend = None
        if vend is None:
            ft = os.path.join(fdir, "frame_times.npy")
            if os.path.exists(ft):
                vend = float(np.load(ft)[-1])
        if vend is not None:
            import wave
            with wave.open(s["wav"], "rb") as w:
                wav_dur = w.getnframes() / w.getframerate()
            d["video_span"] = [max(0.0, off), min(vend, off + wav_dur)]
    return d


def _duration(s, off):
    import wave
    with wave.open(s["wav"], "rb") as w:
        dur_w = w.getnframes() / w.getframerate()
    return round(max(dur_w + off, 1.0), 3)


ENV_BANDS = {"full": None, "low": (30, 250), "mid": (250, 1000), "high": (1000, None)}   # Hz; the waveform lane's band choice


@lru_cache(maxsize=3)
def _wave_audio(sid, band="full"):
    """(samples float32, sample rate, 99.9th percentile of |x|) of the contact-mic audio, band-pass filtered (ENV_BANDS)."""
    s = _sess(sid)
    cache = os.path.join(AUD, "cache", sid + ".npz")
    if os.path.exists(cache):
        x = np.load(cache)["audio"].astype(np.float32); sr = 16000
    else:
        from scipy.io import wavfile
        sr, x = wavfile.read(s["wav"], mmap=True); x = np.asarray(x, np.float32) / 32768
        if x.ndim > 1:
            x = x.mean(1)
    lo_hi = ENV_BANDS.get(band)
    if lo_hi:
        from scipy import signal as _sg
        lo, hi = lo_hi
        sos = _sg.butter(4, lo, "high", fs=sr, output="sos") if hi is None else _sg.butter(4, [lo, min(hi, sr / 2 * 0.95)], "band", fs=sr, output="sos")
        x = _sg.sosfiltfilt(sos, x).astype(np.float32)
    return x, int(sr), float(np.percentile(np.abs(x[::7]), 99.9) + 1e-9)


def wave_minmax(sid, band, t0, t1, n):
    """The real waveform between wav times t0..t1 as n columns of (min, max), in units of the band's 99.9th
    percentile level (so 1.0 = a loud sample). With fewer than one sample per column it is the sample itself."""
    x, sr, ref = _wave_audio(sid, band)
    n = int(np.clip(n, 16, 4000))
    edges = np.round(np.linspace(t0, t1, n + 1) * sr).astype(np.int64)
    out = np.zeros((n, 2), np.float32)
    a = np.clip(edges[:-1], 0, len(x)); b = np.clip(np.maximum(edges[1:], edges[:-1] + 1), 0, len(x))
    ok = b > a
    if ok.any():
        if (b - a).max() <= 1:
            out[ok, 0] = out[ok, 1] = x[a[ok]]
        else:
            idx = a[ok]
            out[ok, 0] = np.minimum.reduceat(x, idx)[: ok.sum()]; out[ok, 1] = np.maximum.reduceat(x, idx)[: ok.sum()]
            # reduceat runs each segment to the next start: right for touching columns; trim the last one
            last = np.flatnonzero(ok)[-1]
            out[last] = (x[a[last]:b[last]].min(), x[a[last]:b[last]].max())
    return (out / ref).astype(np.float32).tobytes()


@lru_cache(maxsize=8)
def envelope_bytes(sid, band="full"):
    """Contact-mic |x| peak per 10 ms, sqrt-compressed to uint8 (wav time, starts at 0); band as in _wave_audio."""
    x, sr, _ = _wave_audio(sid, band)
    x = np.abs(x); hop = sr // 100
    n = len(x) // hop
    e = x[: n * hop].reshape(n, hop).max(1)
    e = np.sqrt(e / (np.percentile(e, 99.9) + 1e-9))
    return np.clip(e * 255, 0, 255).astype(np.uint8).tobytes()


@lru_cache(maxsize=8)
def spectrogram_bytes(sid):
    """Log-mel (64 bands x frames, 100 fps, wav time), per-band robust-normalised -> uint8,
    stored frame-major (frame0 band0..63, frame1 ...)."""
    p = os.path.join(AUD, "features", f"{sid}_mel64.npy")
    if not os.path.exists(p):
        return b""
    M = np.load(p).astype(np.float32)
    med = np.median(M, 0, keepdims=True); q1, q3 = np.percentile(M, [25, 75], axis=0, keepdims=True)
    Z = (M - med) / (q3 - q1 + 1e-6)
    return np.clip((Z + 1.5) / 5.0 * 255, 0, 255).astype(np.uint8).tobytes()


# ----------------------------------------------------------------------------- interpretable feature lanes (comparison tabs)
# Each feature: dict(key, name, unit, help, color, t0, dt, v, lo, hi, on, agg) in VIDEO time; the client draws
# any number of them, so new ones (e.g. from the label-explain analysis) only need to be appended here.
FEAT_CACHE = os.path.join(HERE, "cache", "features")
FEAT_VERSION = 1
PLUGIN_DIR = os.path.join(LXDIR, "gui_features")   # optional; absent = no plugin lanes


def _rng(v, lo_q=1, hi_q=99.5):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    lo, hi = np.percentile(v, [lo_q, hi_q])
    return float(lo), float(hi if hi > lo else lo + 1)


def _rhythm(x, fps, win_s=3.0, hop_s=0.1, pmin=0.35, pmax=1.5):
    """Windowed autocorrelation of a chew signal: strength (0-1, peak of the normalised ACF over lags
    pmin..pmax s) and the lag of that peak (= local chew period, s). Returned at 1/hop_s Hz, window centres."""
    x = np.nan_to_num(np.asarray(x, float))
    W, H = int(round(win_s * fps)), max(1, int(round(hop_s * fps)))
    l0, l1 = int(round(pmin * fps)), int(round(pmax * fps))
    if len(x) < W + 1:
        return np.zeros(0), np.zeros(0)
    starts = np.arange(0, len(x) - W, H)
    seg = np.lib.stride_tricks.sliding_window_view(x, W)[starts]
    seg = seg - seg.mean(1, keepdims=True)
    F = np.fft.rfft(seg, 2 * W, axis=1)
    ac = np.fft.irfft(F * np.conj(F), axis=1)[:, :W]
    ac = ac / (ac[:, :1] + 1e-12)
    # unbiased: divide by the overlap so long lags are not penalised
    ac = ac * (W / (W - np.arange(W)))[None, :]
    part = ac[:, l0:l1 + 1]
    k = part.argmax(1)
    strength = np.clip(part[np.arange(len(k)), k], 0, 1)
    period = (k + l0) / fps
    return strength, period


def _band_db(x, sr, lo, hi, hop):
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import uniform_filter1d
    y = sosfiltfilt(butter(4, [lo, min(hi, sr / 2 * 0.99)], btype="band", fs=sr, output="sos"), x)
    e = uniform_filter1d(y ** 2, int(0.02 * sr))
    n = len(x) // hop
    return 10 * np.log10(e[np.arange(n) * hop + hop // 2] + 1e-12)


def _feat_cached(name, sources, build):
    """Disk cache under cache/features/, rebuilt when a source file is newer."""
    os.makedirs(FEAT_CACHE, exist_ok=True)
    p = os.path.join(FEAT_CACHE, f"{name}.v{FEAT_VERSION}.npz")
    if os.path.exists(p) and all(os.path.getmtime(p) >= os.path.getmtime(s) for s in sources if os.path.exists(s)):
        return dict(np.load(p))
    d = build()
    np.savez(p + ".tmp.npz", **d); os.replace(p + ".tmp.npz", p)
    return d


def _audio_features_raw(sid):
    src = os.path.join(AUD, "cache", sid + ".npz")
    def build():
        from scipy.ndimage import percentile_filter, minimum_filter1d
        z = np.load(src); sr = int(z["sr"]); x = z["audio"].astype(np.float64); x -= x.mean()
        hop = sr // 100
        L = _band_db(x, sr, 30, 250, hop); Hh = _band_db(x, sr, 1000, 8000, hop); B = _band_db(x, sr, 30, 8000, hop)
        bL = percentile_filter(L, 30, size=201, mode="nearest"); bH = percentile_filter(Hh, 30, size=201, mode="nearest")
        # burst -> dip: how far the broadband level falls in the 50-350 ms after this frame (a chew is a burst followed by quiet)
        after = minimum_filter1d(B, 31, mode="nearest")          # min over [t-150, t+150] ms ...
        after = np.r_[after[20:], np.full(20, after[-1])]       # ... shifted to [t+50, t+350] ms
        dip = np.clip(B - after, 0, None)
        lo = np.clip(L - bL, 0, None)
        st, per = _rhythm(lo, 100)
        return dict(low=(L - bL).astype(np.float32), crack=(Hh - bH).astype(np.float32), dip=dip.astype(np.float32),
                    rstr=st.astype(np.float32), rper=per.astype(np.float32))
    return _feat_cached(f"{sid}_audio", [src, __file__], build) if os.path.exists(src) else None


def _video_features_raw(sid):
    fdir = os.path.join(FACE, sid); sig = os.path.join(fdir, "signals.csv"); lm = os.path.join(fdir, "landmarks.npz")
    if not os.path.exists(sig):
        return None
    def build():
        a = np.genfromtxt(sig, delimiter=",", names=True, usecols=("t", "face_found", "lip_gap", "jaw"))
        t = a["t"]; dt = float((t[-1] - t[0]) / (len(t) - 1)) if len(t) > 1 else 1 / 30
        tu = t[0] + np.arange(len(t)) * dt
        ff = a["face_found"].astype(float)
        interp = lambda v: np.interp(tu, t, np.nan_to_num(v))
        d = dict(t0=np.float64(t[0]), dt=np.float64(dt), face=np.interp(tu, t, ff).round().astype(np.float32),
                 lip=interp(a["lip_gap"]).astype(np.float32))
        if os.path.exists(lm):
            z = np.load(lm)
            for k in ("pitch", "yaw"):
                v = np.asarray(z[k], float); tt = np.asarray(z["t"], float); ok = (np.asarray(z["found"]) > 0) & np.isfinite(v)
                v = np.interp(tt, tt[ok], v[ok]) if ok.sum() > 1 else np.zeros_like(tt)
                d[k] = (np.interp(tu, tt, v) - np.median(v)).astype(np.float32)
        jaw = np.nan_to_num(a["jaw"]) * (ff > 0)
        st, per = _rhythm(jaw, 1 / dt)
        d["rstr"], d["rper"] = st.astype(np.float32), per.astype(np.float32)
        return d
    return _feat_cached(f"{sid}_video", [sig, lm, __file__], build)


def _plugin_features(sid, kind, off):
    """Optional extra lanes: <PLUGIN_DIR>/<sid>.json = {"features": [{key, name, kind: audio|video, time: wav|video,
    t0, dt, v, color?, unit?, help?}]} (written by the label-explain analysis, if it ever does)."""
    p = os.path.join(PLUGIN_DIR, f"{sid}.json")
    out = []
    try:
        for f in json.load(open(p)).get("features", []) if os.path.exists(p) else []:
            if f.get("kind", "audio") != kind or not f.get("v"):
                continue
            v = np.asarray(f["v"], float); lo, hi = _rng(v)
            out.append(dict(key="plugin_" + str(f.get("key", len(out))), name=str(f.get("name", "extra")), unit=str(f.get("unit", "")),
                            help=str(f.get("help", "from label_explain")), color=str(f.get("color", "#9fd36b")),
                            t0=float(f.get("t0", 0)) + (off if f.get("time", "wav") == "wav" else 0), dt=float(f.get("dt", 0.01)),
                            v=np.round(v, 3).tolist(), lo=lo, hi=hi, on=False, agg=str(f.get("agg", "max"))))
    except (OSError, ValueError, TypeError) as e:
        print("plugin features", sid, e, flush=True)
    return out


@lru_cache(maxsize=8)
def features_json(sid, kind):
    s = _sess(sid); off, _, _ = offset_of(sid)
    F = []
    def add(key, name, unit, help_, color, t0, dt, v, on, agg="max", rng=None, nd=2):
        v = np.asarray(v, float); lo, hi = rng or _rng(v)
        F.append(dict(key=key, name=name, unit=unit, help=help_, color=color, t0=float(t0), dt=float(dt),
                      v=np.round(np.nan_to_num(v), nd).tolist(), lo=lo, hi=hi, on=on, agg=agg))
    if kind == "audio":
        d = _audio_features_raw(sid)
        if d is not None:
            add("low", "low band 30–250 Hz (rumble)", "dB above floor", "jaw-closing rumble: level of the 30–250 Hz band above its local (2 s) floor",
                "#ffb347", off, 0.01, d["low"], True, rng=(0.0, float(max(6, np.percentile(d["low"], 99.5)))), nd=1)
            add("crack", "crack band 1–8 kHz", "dB above floor", "food crack / crunch: level of the 1–8 kHz band above its local floor",
                "#7ee0ff", off, 0.01, d["crack"], True, rng=(0.0, float(max(6, np.percentile(d["crack"], 99.5)))), nd=1)
            add("dip", "burst → dip", "dB", "how far the sound level falls in the 50–350 ms after this moment: a chew is a short burst followed by quiet",
                "#f78fb3", off, 0.01, d["dip"], False, rng=(0.0, float(max(6, np.percentile(d["dip"], 99.5)))), nd=1)
            add("rstr", "rhythm strength", "0–1", "how regular the rumble is over the surrounding 3 s (autocorrelation peak at a 0.35–1.5 s lag): chewing is rhythmic",
                "#b8e986", off + 1.5, 0.1, d["rstr"], False, agg="at", rng=(0.0, 1.0))
            add("rper", "chew period", "s", "the lag of that autocorrelation peak = local time between chews",
                "#d0b3ff", off + 1.5, 0.1, d["rper"], False, agg="at", rng=(0.3, 1.5))
    else:
        d = _video_features_raw(sid)
        if d is not None:
            t0, dt = float(d["t0"]), float(d["dt"])
            add("lip", "mouth open (inner-lip gap)", "face-normalised", "gap between the inner lips: opens and closes once per chew", "#ffb347", t0, dt, d["lip"], True, nd=4)
            add("face", "face tracked", "1 = yes", "1 when the face model found the face in that frame (no face = no video chews possible)", "#3ecf8e", t0, dt, d["face"], True, agg="min", rng=(0.0, 1.0), nd=0)
            if "pitch" in d:
                add("pitch", "head pitch (nod)", "deg from median", "head nodding: large swings can fake or hide jaw movement", "#7ee0ff", t0, dt, d["pitch"], False, agg="at", nd=1)
                add("yaw", "head yaw (turn)", "deg from median", "head turning left / right", "#f78fb3", t0, dt, d["yaw"], False, agg="at", nd=1)
            add("rstr", "rhythm strength", "0–1", "how regular the jaw wave is over the surrounding 3 s (autocorrelation peak at a 0.35–1.5 s lag)", "#b8e986", t0 + 1.5, 0.1, d["rstr"], True, agg="at", rng=(0.0, 1.0))
            add("rper", "chew period", "s", "the lag of that autocorrelation peak = local time between chews", "#d0b3ff", t0 + 1.5, 0.1, d["rper"], False, agg="at", rng=(0.3, 1.5))
    if kind == "audio":
        lx = os.path.join(LX, f"{sid}_features.npz")
        if os.path.exists(lx):
            z = np.load(lx)
            try:
                meta = json.load(open(os.path.join(LX, "features.json")))
            except (OSError, ValueError):
                meta = {}
            fps = float(meta.get("fps", 100)); t0w = float(meta.get("t0_s", 0.0)); cm = meta.get("curves", {})
            for key, name, color, on in LX_LANES:
                if key in z.files:
                    v = np.nan_to_num(z[key].astype(np.float32))
                    add("lx_" + key, name, cm.get(key, {}).get("unit", ""), "label-explain analysis: " + cm.get(key, {}).get("meaning", key),
                        color, off + t0w, 1 / fps, v, on, rng=(0.0, float(max(1e-3, np.percentile(v, 99.5)))), nd=2)
    F += _plugin_features(sid, kind, off)
    return json.dumps(dict(sid=sid, kind=kind, features=F), separators=(",", ":"))


# ----------------------------------------------------------------------------- video chew detector variants
# video_methods.py runs detect_chews' chain on other jaw signals; it needs the face pipeline's python (pandas),
# so it runs in a subprocess and its result is cached in cache/video_methods/<sid>.v<N>.npz
FACE_PY = os.path.join(ROOT, "chew_detection", "video", ".venv", "bin", "python")
VM_VERSION = 1
_vm_lock = threading.Lock()


def _vm_meta():
    import ast
    src = open(os.path.join(HERE, "video_methods.py")).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "METHODS")
    return ast.literal_eval(node.value)


@lru_cache(maxsize=8)
def video_methods_json(sid):
    import subprocess
    fdir = os.path.join(FACE, sid)
    lm = os.path.join(fdir, "landmarks.npz")
    meta = _vm_meta()
    if not os.path.exists(lm) or not _sess(sid)["face"]:
        return json.dumps(dict(sid=sid, methods=[]))
    os.makedirs(os.path.join(HERE, "cache", "video_methods"), exist_ok=True)
    p = os.path.join(HERE, "cache", "video_methods", f"{sid}.v{VM_VERSION}.npz")
    srcs = [lm, os.path.join(fdir, "signals.csv"), os.path.join(fdir, "frame_times.npy"), os.path.join(fdir, "chews.csv"),
            os.path.join(ROOT, "chew_detection", "video", "detect_chews.py"), os.path.join(HERE, "video_methods.py")]
    with _vm_lock:
        if not (os.path.exists(p) and all(os.path.getmtime(p) >= os.path.getmtime(x) for x in srcs if os.path.exists(x))):
            r = subprocess.run([FACE_PY, os.path.join(HERE, "video_methods.py"), fdir, p], capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                print("video methods", sid, r.stderr[-2000:], flush=True)
                return json.dumps(dict(sid=sid, methods=[], error=r.stderr.strip().splitlines()[-1][:300] if r.stderr.strip() else "failed"))
    z = np.load(p)
    t = z["t"].astype(float)
    dt = float((t[-1] - t[0]) / (len(t) - 1)) if len(t) > 1 else 1 / 30
    tu = t[0] + np.arange(len(t)) * dt
    out = []
    for k, name, desc in meta:
        jaw = np.interp(tu, t, np.nan_to_num(z[k + "_jaw"].astype(float)))
        out.append(dict(key=k, name=name, desc=desc, chews=z[k + "_chews"].astype(float).tolist(), open=np.round(z[k + "_open"], 4).tolist(),
                        jaw=dict(t0=float(t[0]), dt=dt, v=np.round(jaw, 3).tolist())))
    lf = _lower_face(sid)   # experimental mouth-and-chin tracker: only for the sessions it has been run on
    if lf is not None:
        jaw = np.interp(tu, lf["t"], np.nan_to_num(lf["jaw"]))
        jaw = jaw / (np.nanstd(jaw) + 1e-6)
        out.append(dict(key="lower_face", name="lower face (mouth + chin motion)",
                        desc="experimental: chin motion relative to the head from optical flow; works when eyes/forehead are out of frame",
                        chews=lf["chews"].tolist(), open=[], jaw=dict(t0=float(t[0]), dt=dt, v=np.round(jaw, 3).tolist())))
    return json.dumps(dict(sid=sid, methods=out), separators=(",", ":"))


LF_DIR = os.path.join(FACE, "..", "experiments", "lower_face", "results")


@lru_cache(maxsize=None)
def _lower_face_rate(sid):
    f = os.path.join(LF_DIR, sid + ".npz")
    return float(np.load(f)["valid"].mean()) if os.path.exists(f) else None


def _lower_face(sid):
    """Chews of the lower-face tracker (chew_detection/video/experiments/lower_face), or None if not run for this session."""
    f = os.path.join(LF_DIR, _sid_ok(sid) + ".npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return dict(t=z["t"].astype(float), jaw=z["jaw"].astype(float), chews=np.sort(z["chews_lf"].astype(float)))


# ----------------------------------------------------------------------------- chew features ranked by AUC (label analysis)
CF_KEYS = [   # (key, plain-language meaning, what "hear it" plays)
    ("dec", "fast decay: how far the rumble falls in the next 250 ms (a chew stops abruptly)", "transient"),
    ("dom", "dominance: louder than any other click 80–300 ms around it (one click per chew cycle)", "transient"),
    ("rel", "level compared with this recording's typical chew", "low"),
    ("promL", "rumble peak stands out from its surroundings (prominence)", "low"),
    ("hL", "rumble above the 2 s background", "bgsub"),
    ("w6", "short: the rumble burst is narrower than 0.29 s at −6 dB (speech / handling are long)", "transient"),
    ("dip", "silence after: the rumble drops below background 100–300 ms later (teeth closed)", "low"),
    ("phres", "rhythm: falls where the chewing rhythm expects the next chew", None),
    ("crack", "food crack: 1–8 kHz energy above background", "crack"),
]


@lru_cache(maxsize=1)
def _auc_table():
    """feature -> (auc, op, threshold, meaning) from tables/feature_auc.txt (target: labels)."""
    out = {}
    try:
        txt = open(os.path.join(LXDIR, "tables", "feature_auc.txt")).read().split("=== target: video")[0]
    except OSError:
        return out
    for line in txt.splitlines():
        m = re.match(r"^(\w+)\s+(.+?)\s+(0\.\d+)\s+\S+\s+\S+\s+\S+\s+\S+\s+(>=|<)\s+(-?[\d.]+)", line)
        if m:
            out[m.group(1)] = (float(m.group(3)), m.group(4), float(m.group(5)), m.group(2).strip())
    return out


@lru_cache(maxsize=1)
def _cands_all():
    p = os.path.join(LXDIR, "cache", "cands.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in ["t", "rid"] + [k for k, _, _ in CF_KEYS]}


@lru_cache(maxsize=8)
def cands_json(sid):
    _sess(sid); off, _, _ = offset_of(sid)
    tab = _auc_table(); c = _cands_all()
    feats = [dict(key=k, plain=pl, hear=h, auc=tab[k][0], op=tab[k][1], thr=tab[k][2], meaning=tab[k][3]) for k, pl, h in CF_KEYS if k in tab]
    feats.sort(key=lambda f: -f["auc"])
    cand = None
    if c is not None:
        m = c["rid"] == sid
        cand = {"t": np.round(c["t"][m] + off, 3).tolist()}
        for f in feats:
            cand[f["key"]] = np.round(np.nan_to_num(c[f["key"]][m].astype(float)), 3).tolist()
    return json.dumps(dict(sid=sid, features=feats, cands=cand), separators=(",", ":"))


# ----------------------------------------------------------------------------- "hear it": processed contact-mic audio
HEAR_MODES = ("low", "crack", "transient", "bgsub")


def _hear_signal(sid, mode):
    """Processed 16 kHz audio (wav time) of a hear mode; cached in cache/hear/<sid>_<mode>.npy (float16)."""
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import percentile_filter, minimum_filter1d, maximum_filter1d
    src = os.path.join(AUD, "cache", sid + ".npz")
    os.makedirs(os.path.join(HERE, "cache", "hear"), exist_ok=True)
    p = os.path.join(HERE, "cache", "hear", f"{sid}_{mode}.v2.npy")
    if os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(src):
        return np.load(p).astype(np.float32), 16000
    z = np.load(src); sr = int(z["sr"]); x = z["audio"].astype(np.float64); x -= x.mean()
    band = (1000, min(7900, sr / 2 * 0.99)) if mode == "crack" else (30, 250)
    y = sosfiltfilt(butter(4, band, btype="band", fs=sr, output="sos"), x)
    if mode in ("transient", "bgsub"):
        hop = sr // 100
        L = _band_db(x, sr, 30, 250, hop)
        bL = percentile_filter(L, 30, size=201, mode="nearest")
        if mode == "bgsub":   # remove the 2 s background level: power subtraction on the rumble band
            g = np.sqrt(np.clip(1 - 10 ** ((bL - L) / 10), 0, 1))
        else:                 # transient emphasis: keep short bursts that stand out AND fall fast (dec, dom, w6)
            after = minimum_filter1d(L, 25, mode="nearest"); after = np.r_[after[13:], np.full(13, after[-1])]
            dec = maximum_filter1d(np.clip(L - after, 0, None), 9, mode="nearest")   # hold through the burst
            g = np.clip((L - bL - 3) / 9, 0, 1) * np.clip((dec - 4) / 8, 0, 1)
        gs = np.interp(np.arange(len(y)), np.arange(len(g)) * hop + hop // 2, g)
        y = y * gs
    # loudness-matched to the original (RMS over the session), so A/B compares content, not level
    y = y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-12))
    y = np.clip(y, -1, 1).astype(np.float32)
    np.save(p, y.astype(np.float16))
    return y, sr


@app.get("/media/hear/<sid>")
def media_hear(sid):
    mode = request.args.get("mode", "")
    if mode not in HEAR_MODES:
        abort(400)
    _sess(sid)
    wp = os.path.join(HERE, "cache", "hear", f"{sid}_{mode}.v2.wav")
    if not os.path.exists(wp):
        import wave
        y, sr = _hear_signal(sid, mode)
        with wave.open(wp + ".tmp", "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((y * 32767).astype("<i2").tobytes())
        os.replace(wp + ".tmp", wp)
    return send_file(wp, mimetype="audio/wav", conditional=True)


@lru_cache(maxsize=16)
def hear_env_bytes(sid, mode):
    y, sr = _hear_signal(sid, mode); hop = sr // 100
    n = len(y) // hop
    e = np.abs(y[: n * hop]).reshape(n, hop).max(1)
    e = np.sqrt(e / (np.percentile(e, 99.9) + 1e-9))
    return np.clip(e * 255, 0, 255).astype(np.uint8).tobytes()


@app.get("/api/session/<sid>/hear_env")
def api_hear_env(sid):
    mode = request.args.get("mode", "")
    if mode not in HEAR_MODES:
        abort(400)
    _sess(sid)
    return Response(hear_env_bytes(sid, mode), mimetype="application/octet-stream")


# ----------------------------------------------------------------------------- step-by-step pipelines (layers + adjustable filters)
# audio: pipelines.py (this python); video: video_methods.pipeline() in a persistent worker running the face pipeline's
# python (keeps each session's signals in memory: a recompute takes ~0.1-0.5 s). Results are cached by parameters.
_pipe_cache, _pipe_lock = {}, threading.Lock()
_vw = {"p": None}
_vw_lock = threading.Lock()


def _video_worker(q):
    import subprocess
    with _vw_lock:
        for attempt in (0, 1):
            if _vw["p"] is None or _vw["p"].poll() is not None:
                _vw["p"] = subprocess.Popen([FACE_PY, os.path.join(HERE, "video_methods.py"), "--worker"], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            try:
                _vw["p"].stdin.write(json.dumps(q) + "\n"); _vw["p"].stdin.flush()
                line = _vw["p"].stdout.readline()
                if line:
                    return json.loads(line)
            except (BrokenPipeError, OSError, ValueError):
                pass
            _vw["p"] = None
    return dict(ok=False, error="video worker failed")


def _b64f16(v):
    import base64
    return base64.b64encode(np.asarray(v, np.float16).tobytes()).decode()


@app.post("/api/session/<sid>/pipeline")
def api_pipeline(sid):
    """body {kind: video|dsp|rules|cnn|ensemble, method (video variant), params, lanes: bool}"""
    s = _sess(sid); off, _, _ = offset_of(sid)
    q = request.get_json(force=True) or {}
    kind = q.get("kind"); params = q.get("params") or {}; want_lanes = bool(q.get("lanes", True))
    if kind not in ("video", "dsp", "rules", "cnn", "ensemble") or not isinstance(params, dict):
        abort(400)
    key = json.dumps([sid, kind, q.get("method", "current"), params, want_lanes], sort_keys=True)
    with _pipe_lock:
        if key in _pipe_cache:
            return Response(_pipe_cache[key], mimetype="application/json")
    if kind == "video":
        if not s["face"]:
            return jsonify(dict(ok=False, error="no face-model output"))
        r = _video_worker(dict(fdir=os.path.join(FACE, sid), method=q.get("method", "current"), params=params, lanes=want_lanes))
        if not r.get("ok"):
            return jsonify(r)
        res = r["result"]   # video time already
    else:
        import pipelines as PL
        try:
            res = PL.run(kind, sid, params)
        except (KeyError, FileNotFoundError, OSError) as e:
            return jsonify(dict(ok=False, error=f"{type(e).__name__}: {e}"))
        # wav time -> video time
        res["chews"] = [t + off for t in res["chews"]]
        lanes = {}
        for ln in res["lanes"]:
            if "v" in ln:
                ln["v"] = _b64f16(ln["v"]) if want_lanes else None; ln["t0"] = off; ln["dt"] = 0.01
            for k in ("kept", "rejA", "rejB", "t", "rej"):
                if k in ln:
                    ln[k] = [round(x + off, 4) for x in ln[k]]
    out = json.dumps(dict(ok=True, result=res), separators=(",", ":"), default=float)
    with _pipe_lock:
        if len(_pipe_cache) > 200:
            _pipe_cache.clear()
        _pipe_cache[key] = out
    return Response(out, mimetype="application/json")


VIZ_ROWS, VIZ_FPS = 128, 50


@lru_cache(maxsize=12)
def vizspec_bytes(sid, mode):
    """Log-frequency spectrogram for the visualizer: STFT with a 128 ms window (7.8 Hz bins, fine at 30-250 Hz),
    50 frames/s centred on k/50 s wav time, 128 rows 20 Hz-8 kHz (log), robust-normalised -> uint8, frame-major.
    mode "" = the contact mic; a hear mode = its rendered audio (what you hear)."""
    from scipy.signal import stft
    if mode:
        x, sr = _hear_signal(sid, mode)
    else:
        z = np.load(os.path.join(AUD, "cache", sid + ".npz")); sr = int(z["sr"]); x = z["audio"].astype(np.float32)
    hop = sr // VIZ_FPS; n = 2048
    f, _, Z = stft(x, sr, nperseg=n, noverlap=n - hop, boundary="zeros", padded=True)
    P = np.log10(np.abs(Z) ** 2 + 1e-12).astype(np.float32)          # freq x frames, frame k centred at k*hop
    fr = 20 * np.power(400, np.arange(VIZ_ROWS) / (VIZ_ROWS - 1))      # row 0 = 20 Hz
    M = np.empty((VIZ_ROWS, P.shape[1]), np.float32)
    for i, fc in enumerate(fr):                                      # average the bins of each log band (>= 1 bin)
        lo, hi = fc * 2 ** (-np.log2(400) / (VIZ_ROWS - 1) / 2), fc * 2 ** (np.log2(400) / (VIZ_ROWS - 1) / 2)
        m = (f >= lo) & (f <= hi)
        M[i] = P[m].mean(0) if m.any() else P[np.argmin(np.abs(f - fc))]
    med = np.median(M, 1, keepdims=True); q1, q3 = np.percentile(M, [25, 75], axis=1, keepdims=True)
    Zs = (M - med) / (q3 - q1 + 1e-6)
    return np.clip((Zs + 1.5) / 5.0 * 255, 0, 255).astype(np.uint8).T.copy().tobytes()


@app.get("/api/session/<sid>/vizspec")
def api_vizspec(sid):
    mode = request.args.get("mode", "")
    if mode and mode not in HEAR_MODES:
        abort(400)
    _sess(sid)
    return Response(vizspec_bytes(sid, mode), mimetype="application/octet-stream", headers={"X-Rows": str(VIZ_ROWS), "X-Fps": str(VIZ_FPS)})


@app.get("/api/session/<sid>/video_methods")
def api_video_methods(sid):
    _sess(sid)
    return Response(video_methods_json(sid), mimetype="application/json")


@app.get("/api/session/<sid>/cands")
def api_cands(sid):
    return Response(cands_json(sid), mimetype="application/json")


# ----------------------------------------------------------------------------- per-session scores (list page)
_scores, _scores_lock = {}, threading.Lock()
SCORE_CACHE = os.path.join(HERE, "reviews", "_scores_cache.json")


def _clip(arr, span):
    a = np.asarray(arr, float)
    return a if span is None else a[(a >= span[0]) & (a <= span[1])]


def compute_scores(sid):
    """Audio vs key presses: the whole wav. Anything with video chews: only the span the video covers
    (as chew_detection/video/run_detect_all.py scores), both sides clipped."""
    d = session_payload(sid)
    lab = d["labels"]; out = dict(n_labels=len(lab))
    sp = d.get("video_span")
    out["video"] = prf(_clip(d["video_chews"], sp), _clip(lab, sp), 0.15) if d["has_face"] else None
    if d["has_face"] and sp is not None:
        out["n_labels_video"] = int(len(_clip(lab, sp)))
    lf = _lower_face(sid)
    out["video_lf"] = prf(_clip(lf["chews"], sp), _clip(lab, sp), 0.15) if (lf is not None and d["has_face"]) else None
    # chews inside the stretches where the full-face model lost the face: how many each tracker still finds
    lmf = os.path.join(FACE, sid, "landmarks.npz")
    if d["has_face"] and os.path.exists(lmf):
        z = np.load(lmf); t = z["t"].astype(float); fo = z["found"].astype(bool)
        kl = _clip(lab, sp)
        inl = ~fo[np.clip(np.searchsorted(t, kl), 0, len(t) - 1)] if len(kl) else np.zeros(0, bool)
        ll = kl[inl]
        out["lost"] = dict(frames=float((~fo).mean()), keys=int(len(ll)), keys_all=int(len(kl)),
                           cur=int(match(d["video_chews"], ll, 0.15)) if len(ll) else 0,
                           lf=(int(match(lf["chews"], ll, 0.15)) if len(ll) else 0) if lf is not None else None,
                           audio=(int(match(d["audio_preds"]["ensemble"], ll, 0.15)) if len(ll) else 0) if d["audio_preds"].get("ensemble") is not None else None)
    a = d["audio_preds"].get("ensemble")
    out["audio"] = prf(a, lab, 0.15) if a is not None else None
    out["agree"] = prf(_clip(d["video_chews"], sp), _clip(a, sp), 0.15) if (a is not None and d["has_face"]) else None
    return out


SCORE_VERSION = "dedupe0.2|tol0.15|v7-lost-coverage"   # bump when the scoring rules change


def _inputs_sig():
    """Hash of the scoring version and (path, mtime, size) of every input the scores depend on:
    any edit, deletion, addition or restore of an input invalidates the cache."""
    import hashlib
    pats = [os.path.join(AUD, "outputs", "*.npz"), os.path.join(FACE, "*", "audio_offset.json"),
            os.path.join(FACE, "*", "chews.csv"), os.path.join(DATA, "Study_data_P*", "P*_*.txt")]
    h = hashlib.sha1(SCORE_VERSION.encode())
    for f in sorted(f for p in pats for f in glob.glob(p)):
        st = os.stat(f)
        h.update(f"{f}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return h.hexdigest()


def warm_scores():
    global _scores
    sig = _inputs_sig()
    if os.path.exists(SCORE_CACHE):
        cached = json.load(open(SCORE_CACHE))
        if cached.get("__sig__") == sig:
            _scores = cached
    _scores["__sig__"] = sig
    for sid in sessions():
        if sid not in _scores:
            try:
                _scores[sid] = compute_scores(sid)
            except Exception as e:  # keep the app usable even if one session is broken
                _scores[sid] = dict(error=str(e))
    tmp = f"{SCORE_CACHE}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(_scores, f)
    os.replace(tmp, SCORE_CACHE)


def _stamp():
    """History file stamp with ms resolution, so two archives in one second never collide."""
    return time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() // 1_000_000 % 1000:03d}"


# ----------------------------------------------------------------------------- reviews
def review_path(sid):
    return os.path.join(REV, _sid_ok(sid) + ".json")


def _no_nan(c):
    raise ValueError(f"non-JSON constant {c}")   # NaN / Infinity: browsers cannot parse the GET body


def _load_review(f):
    return json.load(f, parse_constant=_no_nan)


def _review_ok(r):
    """Shape check of a stored review: what the GET / PUT / export / list code relies on
    (rev must compare equal to the client's String(rv.rev ?? 0): no float / bool / object)."""
    return (isinstance(r, dict) and isinstance(r.get("events"), list) and
            (r.get("rev") is None or isinstance(r.get("rev"), str) or type(r.get("rev")) is int) and
            all(isinstance(e, dict) and isinstance(e.get("t"), (int, float)) and not isinstance(e.get("t"), bool)
                for e in r["events"]))


def _rev_of(r):
    """The stored rev as the client sees it (app.js: rv.rev ?? 0)."""
    v = r.get("rev")
    return str(0 if v is None else v)


def review_summary(sid):
    p = review_path(sid)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            r = _load_review(f)
    except (OSError, ValueError):
        r = None
    if not _review_ok(r):   # a damaged file must not take down the session list
        return dict(n=0, accepted=0, done=False, reviewer="", updated=None, error="unreadable review file")
    ev = r.get("events", [])
    return dict(n=len(ev), accepted=sum(e.get("st") == "a" for e in ev), done=bool(r.get("done")),
                reviewer=r.get("reviewer", ""), updated=r.get("updated"))


# ----------------------------------------------------------------------------- review change log
# Every saved change is also appended, one JSON object per line, to reviews/log/<sid>__<reviewer>.jsonl
# (append-only; one file per session and reviewer, so two people reviewing on different git branches
# never edit the same file; .gitattributes marks the files merge=union for the same-reviewer case).
# reviews/<sid>.json is the current state. When the log holds lines the state has not applied (after a
# git pull / merge brought in someone else's lines) the state is rebuilt by replaying every line in
# time order (_log_sync); the previous state is kept in reviews/history/<sid>-<stamp>-premerge.json.
LOG = os.path.join(REV, "log")
os.makedirs(LOG, exist_ok=True)


def _by(name):
    return re.sub(r"[^A-Za-z0-9_-]", "", str(name or ""))[:24] or "unknown"


def _utc(ts=None):
    import datetime
    d = datetime.datetime.fromtimestamp(time.time() if ts is None else ts, datetime.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{d.microsecond // 1000:03d}Z"


def _log_files(sid):
    return sorted(glob.glob(os.path.join(LOG, f"{sid}__*.jsonl")))


def _log_lines(sid):
    """All logged changes of a session, oldest first (ties: reviewer, then order within a save)."""
    out, seen = [], set()
    for p in _log_files(sid):
        with open(p) as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue   # blank line or a git conflict marker
                if isinstance(e, dict) and isinstance(e.get("op"), str) and e.get("u") not in seen:
                    seen.add(e.get("u")); out.append(e)
    out.sort(key=lambda e: (str(e.get("ts")), str(e.get("by")), e.get("n", 0)))
    return out


def _log_append(sid, by, ops, ts=None):
    if not ops:
        return
    ts = ts or _utc()
    with open(os.path.join(LOG, f"{sid}__{_by(by)}.jsonl"), "a") as f:
        for n, o in enumerate(ops):
            f.write(json.dumps(dict(ts=ts, by=_by(by), n=n, u=uuid.uuid4().hex[:12], **o), separators=(",", ":")) + "\n")


def _ev(e):
    d = dict(id=e["id"], t=e["t"], o=e.get("o", "manual"), st=e.get("st", "p"), t0=e.get("t0"))
    if e.get("c") and d["st"] == "a":
        d["c"] = 1
    return d


def _diff_ops(old, new):
    """The changes that turn review `old` ({} = none) into `new`, as log operations."""
    ops = []
    if not old:
        ops.append(dict(op="start", base=new.get("base"), events=[_ev(e) for e in new["events"]]))
    else:
        oe = {e.get("id"): e for e in old.get("events", [])}; ne = {e["id"]: e for e in new["events"]}
        for i, e in ne.items():
            o = oe.get(i)
            if o is None:
                ops.append(dict(op="add", **_ev(e)))
                continue
            if o.get("t") != e["t"]:
                ops.append(dict(op="move", id=i, t=e["t"], was=o.get("t")))
            if o.get("st") != e["st"] or bool(o.get("c")) != bool(e.get("c")):
                ops.append(dict(op="status", id=i, st=e["st"], c=1 if e.get("c") else 0))
        for i, o in oe.items():
            if i not in ne:
                ops.append(dict(op="del", id=i, t=o.get("t"), o=o.get("o"), t0=o.get("t0")))
        od, nd = old.get("decisions") or {}, new.get("decisions") or {}
        for k, v in nd.items():
            if od.get(k) != v:
                ops.append(dict(op="decision", key=k, val=v))
        for k in od:
            if k not in nd:
                ops.append(dict(op="decision", key=k, val=None))
    for fld, dflt in (("done", False), ("notes", ""), ("reviewer", "")):
        if (old.get(fld, dflt) if old else dflt) != new.get(fld, dflt):
            ops.append(dict(op="meta", field=fld, val=new.get(fld, dflt)))
    return ops


def _replay(ops):
    """Review state from the logged changes, or None when there is no review (never started, or reset).
    Chews are keyed by id. A second 'start' (another reviewer began the same session on another branch)
    only adds chews that are not there yet and were not deleted; later lines win on the same chew."""
    ev, dead, st, live = {}, set(), dict(base=None, done=False, notes="", reviewer="", decisions={}), False
    for e in ops:
        op = e["op"]
        if op in ("start", "snapshot"):
            live = True
            st["base"] = st["base"] or e.get("base")
            for x in e.get("events") or []:
                if isinstance(x, dict) and x.get("id") not in ev and x.get("id") not in dead:
                    ev[x["id"]] = _ev(x)
            if op == "snapshot":
                for k in ("done", "notes", "reviewer"):
                    if k in e:
                        st[k] = e[k]
                st["decisions"].update(e.get("decisions") or {})
        elif op == "reset":
            ev, dead, st, live = {}, set(), dict(base=None, done=False, notes="", reviewer="", decisions={}), False
        elif op == "add":
            live = True; dead.discard(e.get("id")); ev[e["id"]] = _ev(e)
        elif op == "del":
            ev.pop(e.get("id"), None); dead.add(e.get("id"))
        elif op == "move":
            if e.get("id") in ev:
                ev[e["id"]]["t"] = e["t"]
        elif op == "status":
            if e.get("id") in ev:
                x = ev[e["id"]]; x["st"] = "a" if e.get("st") == "a" else "p"; x.pop("c", None)
                if e.get("c") and x["st"] == "a":
                    x["c"] = 1
        elif op == "decision":
            if e.get("val") in ("chew", "not"):
                st["decisions"][e["key"]] = e["val"]
            else:
                st["decisions"].pop(e.get("key"), None)
        elif op == "meta" and e.get("field") in ("done", "notes", "reviewer"):
            st[e["field"]] = e.get("val")
    if not live:
        return None
    st["events"] = sorted(ev.values(), key=lambda x: x["t"])
    return st


def _write_review(p, out):
    tmp = f"{p}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, p)


def _log_sync(sid):
    """Call with _review_lock held. Bring reviews/<sid>.json in line with the change log:
    * a review saved before logging existed gets a 'snapshot' line, so the log is complete;
    * if the log holds lines the state has not applied (a pull / merge added them), rebuild the state."""
    p = review_path(sid)
    cur = None
    if os.path.exists(p):
        try:
            with open(p) as f:
                cur = _load_review(f)
        except (OSError, ValueError):
            return
        if not _review_ok(cur):
            return   # damaged: left to _read_review
    if cur is not None and cur.get("log_n") is None:
        _log_append(sid, cur.get("reviewer"), [dict(op="snapshot", base=cur.get("base"), events=[_ev(e) for e in cur["events"]],
                    done=bool(cur.get("done")), notes=cur.get("notes", ""), reviewer=cur.get("reviewer", ""),
                    decisions=cur.get("decisions") or {})], ts=_utc(os.path.getmtime(p)))
    ops = _log_lines(sid)
    if not ops or (cur is not None and cur.get("log_n") == len(ops)):
        return
    st = _replay(ops)
    if cur is not None and st is not None and cur.get("log_n") is None and len(_log_files(sid)) == 1:
        _write_review(p, dict(cur, log_n=len(ops)))   # only our own snapshot line: keep the state (and its rev) as is
        return
    if cur is not None:
        shutil.copy(p, os.path.join(REV, "history", f"{sid}-{_stamp()}-premerge.json"))
    if st is None:
        if cur is not None:
            os.replace(p, os.path.join(REV, "history", f"{sid}-{_stamp()}-reset.json"))
        return
    off = offset_of(sid)[0]
    _write_review(p, dict(sid=sid, base=st["base"], reviewer=str(st["reviewer"] or "")[:64], notes=str(st["notes"] or "")[:4000],
                          done=bool(st["done"]), offset=off, offset_first=(cur or {}).get("offset_first", off),
                          rev=uuid.uuid4().hex[:12], updated=time.strftime("%Y-%m-%dT%H:%M:%S"), events=st["events"],
                          decisions=st["decisions"], log_n=len(ops)))


def log_sync_all():
    """At start-up: every session with a review or a log (e.g. after a git pull)."""
    sids = {os.path.basename(f).split("__")[0] for f in glob.glob(os.path.join(LOG, "*__*.jsonl"))}
    sids |= {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(REV, "*.json")) if not os.path.basename(f).startswith("_")}
    known = sessions()
    with _review_lock:
        for sid in sorted(sids & set(known)):
            try:
                _log_sync(sid)
            except Exception as e:   # one bad log must not stop the server
                print(f"review log sync failed for {sid}: {e}", flush=True)


# ----------------------------------------------------------------------------- routes
@app.get("/")
def index():
    return send_from_directory(os.path.join(HERE, "static"), "index.html")


@lru_cache(maxsize=1)
def face_found_rates():
    return {r["session"]: float(r["face_found"]) for r in _read_csv(os.path.join(FACE, "summary.csv"))}


@app.get("/api/sessions")
def api_sessions():
    rows = []
    for sid, s in sessions().items():
        off, z, known = offset_of(sid)
        rows.append(dict(sid=sid, pid=s["pid"], food=s["food"], has_video=bool(s["video"]),
                         has_face=s["face"], offset=off, offset_z=z, offset_known=known, sync=sync_of(sid), tap=tap_of(sid),
                         face_found=face_found_rates().get(sid),
                         lower_face_found=_lower_face_rate(sid),
                         scores=_scores.get(sid), review=review_summary(sid)))
    rows.sort(key=lambda r: (int(r["pid"][1:]), r["food"]))
    return jsonify(rows)


@app.get("/api/session/<sid>")
def api_session(sid):
    return jsonify(session_payload(sid))


@app.get("/api/session/<sid>/spectrogram")
def api_spec(sid):
    _sess(sid)
    return Response(spectrogram_bytes(sid), mimetype="application/octet-stream")


@app.get("/api/session/<sid>/envelope")
def api_env(sid):
    band = request.args.get("band", "full")
    if band not in ENV_BANDS:
        abort(400)
    return Response(envelope_bytes(sid, band), mimetype="application/octet-stream")


@lru_cache(maxsize=8)
def chin_json(sid):
    """Chin position per 0.1 s of video time, as fractions of the picture (x right, y down), for placing the
    chew cue under the mouth. Frames without a face are interpolated; None when the session has no landmarks."""
    lm = os.path.join(FACE, sid, "landmarks.npz")
    if not os.path.exists(lm):
        return json.dumps(None)
    z = np.load(lm)
    names = [str(n) for n in z["key_names"]]; f = z["found"].astype(bool); t = z["t"].astype(float)
    if "chin" not in names or f.sum() < 10:
        return json.dumps(None)
    c = z["pts"][:, names.index("chin"), :2].astype(float)
    dt = 0.1; tu = np.arange(t[0], t[-1] + dt, dt)
    k = np.ones(5) / 5   # 0.5 s smoothing: the word should not jitter with the jaw
    x = np.convolve(np.pad(np.interp(tu, t[f], c[f, 0]), 2, mode="edge"), k, "valid")
    y = np.convolve(np.pad(np.interp(tu, t[f], c[f, 1]), 2, mode="edge"), k, "valid")
    return json.dumps(dict(t0=float(tu[0]), dt=dt, x=np.round(np.clip(x, 0, 1), 3).tolist(), y=np.round(np.clip(y, 0, 1), 3).tolist()))


@app.get("/api/session/<sid>/wave")
def api_wave(sid):
    _sess(sid)
    band = request.args.get("band", "full")
    try:
        t0, t1, n = float(request.args["t0"]), float(request.args["t1"]), int(request.args.get("n", 1200))
    except (KeyError, ValueError):
        abort(400)
    if band not in ENV_BANDS or not (np.isfinite(t0) and np.isfinite(t1)) or not 0 < t1 - t0 < 1e5:
        abort(400)
    return Response(wave_minmax(sid, band, t0, t1, n), mimetype="application/octet-stream")


@app.get("/api/session/<sid>/chin")
def api_chin(sid):
    _sess(sid)
    return Response(chin_json(sid), mimetype="application/json")


@app.get("/api/session/<sid>/features")
def api_features(sid):
    kind = request.args.get("kind", "audio")
    if kind not in ("audio", "video"):
        abort(400)
    _sess(sid)
    return Response(features_json(sid, kind), mimetype="application/json")


@app.get("/media/video/<sid>")
def media_video(sid):
    s = _sess(sid)
    kind = request.args.get("kind", "annotated")
    p = s["annotated"] if kind == "annotated" and s["annotated"] else s["video"]
    if not p:
        abort(404)
    return send_file(p, mimetype="video/mp4", conditional=True)   # range requests -> seeking


@app.get("/media/audio/<sid>")
def media_audio(sid):
    return send_file(_sess(sid)["wav"], mimetype="audio/wav", conditional=True)


def _read_review(sid, p):
    """The stored review, or None. A file that cannot be parsed (only after a manual edit or a disk
    fault: saves are atomic) is moved to history/<sid>-<stamp>-damaged.json, so the session can be
    opened and re-reviewed instead of failing with a 500."""
    if not os.path.exists(p):
        return None
    with open(p) as f:   # an OSError (EMFILE, EACCES ...) is not damage: fail the request, keep the file
        try:
            r = _load_review(f)
        except ValueError:
            r = None
    if _review_ok(r):
        return r
    os.replace(p, os.path.join(REV, "history", f"{sid}-{_stamp()}-damaged.json"))
    return None


@app.get("/api/review/<sid>")
def get_review(sid):
    p = review_path(sid)
    with _review_lock:
        if sid in sessions():
            _log_sync(sid)
        return jsonify(_read_review(sid, p))


@app.get("/api/review/<sid>/log")
def get_review_log(sid):
    """Every logged change of the session, oldest first (all reviewers' files merged)."""
    _sess(sid)
    with _review_lock:
        return jsonify(dict(files=[os.path.basename(f) for f in _log_files(sid)], lines=_log_lines(sid)))


@app.put("/api/review/<sid>")
def put_review(sid):
    _sess(sid)
    r = request.get_json(force=True)
    if not isinstance(r, dict) or not isinstance(r.get("events"), list):
        abort(400)
    ev = []
    for e in r["events"]:
        try:
            t = float(e["t"]); t0 = e.get("t0"); t0 = None if t0 is None else float(t0)
        except (KeyError, TypeError, ValueError, AttributeError):
            abort(400)
        if not np.isfinite(t) or (t0 is not None and not np.isfinite(t0)) or not -1.0 <= t <= 1e5:
            abort(400)
        ev.append(dict(id=str(e.get("id")), t=round(t, 4), o=str(e.get("o", "manual"))[:16],
                       st="a" if e.get("st") == "a" else "p", t0=None if t0 is None else round(t0, 4)))
        if e.get("c") and ev[-1]["st"] == "a":   # c = accepted by a person (not automatically at review start)
            ev[-1]["c"] = 1
    ev.sort(key=lambda e: e["t"])
    # comparison-tab verdicts: {"k:<wav ms>" | "a:<wav ms>" | "v:<video ms>": "chew" | "not"}
    dec = r.get("decisions") or {}
    if not isinstance(dec, dict):
        abort(400)
    dec = {str(k)[:24]: v for k, v in list(dec.items())[:50000] if v in ("chew", "not")}
    off, _, _ = offset_of(sid)
    p = review_path(sid)
    with _review_lock:   # overlapping saves (autosave, Cmd-S, done box) must not share a tmp file
        # offset_first = offset when the review was started: the client warns if it has changed since
        old = _read_review(sid, p) or {}
        # optimistic concurrency: the client sends the rev it last loaded/saved (-1 = none on disk);
        # a save from a stale tab (another tab saved or reset since) is refused instead of overwriting
        # rev is a random token, not a counter: a counter restarts at 1 after a reset, so a stale tab
        # holding rev 1 of the old review would match (and overwrite) the new review's rev 1
        cur = _rev_of(old) if os.path.exists(p) else "-1"
        want = request.headers.get("X-Review-Rev")
        if want is not None and want != cur:
            # keep the refused tab's latest edits recoverable (one file per stale rev, overwritten by
            # that tab's later autosaves)
            with open(os.path.join(REV, "history", f"{sid}-conflict-{re.sub(r'[^0-9a-z-]', '', want)[:16]}-{re.sub(r'[^0-9a-z]', '', request.headers.get('X-Tab-Id', '').lower())[:12] or 'tab'}.json"), "w") as f:
                json.dump(dict(r, refused_rev=want), f)
            return jsonify(dict(ok=False, conflict=True, rev=cur, updated=old.get("updated"))), 409
        out = dict(sid=sid, base=None if r.get("base") is None else str(r.get("base"))[:64], reviewer=str(r.get("reviewer", ""))[:64],
                   notes=str(r.get("notes", ""))[:4000], done=bool(r.get("done")), offset=off,
                   offset_first=old.get("offset_first", old.get("offset", off)),
                   rev=uuid.uuid4().hex[:12], updated=time.strftime("%Y-%m-%dT%H:%M:%S"), events=ev, decisions=dec)
        # snapshot at most every 5 min of editing (by newest snapshot, not by this file's mtime,
        # which every autosave refreshes)
        snaps = [f for f in glob.glob(os.path.join(REV, "history", f"{sid}-*.json")) if f"{sid}-conflict-" not in f]
        last = max((os.path.getmtime(f) for f in snaps), default=0.0)
        if os.path.exists(p) and time.time() - last > 300:
            shutil.copy(p, os.path.join(REV, "history", f"{sid}-{_stamp()}.json"))
        if old and old.get("log_n") is None:   # a review from before the change log: record it first
            _log_sync(sid)
        _log_append(sid, out["reviewer"], _diff_ops(old, out))   # the log is written first: a state is never ahead of it
        out["log_n"] = len(_log_lines(sid))
        _write_review(p, out)
        if not snaps:   # the first save of a review also leaves a snapshot
            shutil.copy(p, os.path.join(REV, "history", f"{sid}-{_stamp()}.json"))
    return jsonify(dict(ok=True, updated=out["updated"], n=len(ev), rev=out["rev"]))


@app.delete("/api/review/<sid>")
def delete_review(sid):
    p = review_path(sid)
    with _review_lock:
        want = request.headers.get("X-Review-Rev")   # a reset from a stale tab must not archive newer work
        if want is not None and os.path.exists(p):
            try:
                with open(p) as f:
                    cur = _rev_of(_load_review(f))
            except (OSError, ValueError, AttributeError):
                cur = want   # damaged file: let the reset archive it
            if want != cur:
                return jsonify(dict(ok=False, conflict=True, rev=cur)), 409
        if os.path.exists(p):   # never destroyed: archived to history/
            try:
                with open(p) as f:
                    who = (_load_review(f) or {}).get("reviewer")
            except (OSError, ValueError, AttributeError):
                who = None
            _log_append(sid, request.headers.get("X-Reviewer") or who, [dict(op="reset")])
            os.replace(p, os.path.join(REV, "history", f"{sid}-{_stamp()}-reset.json"))
    return jsonify(dict(ok=True))


@app.get("/api/review/<sid>/export")
def export_review(sid):
    p = review_path(sid)
    with _review_lock:
        r = _read_review(sid, p)
    if r is None:
        abort(404)
    # reviewed chews are video times; map them with the CURRENT offset (same as the app's readout)
    off, _, _ = offset_of(sid); fmt = request.args.get("fmt", "csv")
    buf = io.StringIO()
    if fmt == "txt":   # Audacity point labels in WAV time -- same format as the original P#_food.txt
        for e in r["events"]:
            if e.get("st") != "a":     # accepted chews only: pending ones are unreviewed model guesses
                continue
            tw = e["t"] - off
            buf.write(f"{tw:.6f}\t{tw:.6f}\t\n")
        name, mt = f"{sid}_reviewed.txt", "text/plain"
    else:
        buf.write("chew,video_t,wav_t,origin,status,original_t\n")
        for i, e in enumerate(r["events"], 1):
            buf.write(f"{i},{e['t']:.4f},{e['t'] - off:.4f},{e.get('o', 'manual')},{'accepted' if e.get('st') == 'a' else 'pending'},"
                      f"{'' if e.get('t0') is None else e['t0']}\n")
        name, mt = f"{sid}_reviewed.csv", "text/csv"
    return Response(buf.getvalue(), mimetype=mt, headers={"Content-Disposition": f"attachment; filename={name}"})


if __name__ == "__main__":
    import scipy.signal, scipy.ndimage, pipelines   # noqa: F401  import once here: a first import from two request threads deadlocked (py3.14)
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("REVIEW_PORT", 8765)))
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print("computing per-session scores (cached after first run) ...", flush=True)
    warm_scores()
    log_sync_all()
    print(f"open http://{a.host}:{a.port}", flush=True)
    app.run(host=a.host, port=a.port, threaded=True, debug=False)

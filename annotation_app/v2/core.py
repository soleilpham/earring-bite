"""Data + flag logic for the v2 chew annotation app (read-only on every input).

What is edited: the VIDEO CHEWS (detector predictions). Key presses are the read-only reference.
Clocks: the browser works in VIDEO time.  video_time = wav_time + offset_s
(offset_s from chew_detection/video/outputs/<sid>/audio_offset.json, which already includes the
audited corrections of chew_detection/video/offset_overrides.json and the .mov audio-stream start).
Video chews (chews.csv `t`) are in video time, in the key-press convention (jaw trough - 0.08 s).
"""
import csv, glob, json, os, re, wave
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data", "raw_data")
FACE = os.path.join(ROOT, "chew_detection", "video", "outputs")
OVERRIDES = os.path.join(ROOT, "chew_detection", "video", "offset_overrides.json")
SID_RE = re.compile(r"^P\d+_[a-z]+$")

MATCH_TOL = 0.25      # s, greedy one-to-one key press <-> video chew (= common.py match rule)
MERGE_GAP = 0.30      # s, flags closer than this become one item
DOUBLE_GAP = 0.20     # s, a key press this soon after the previous one is a key repeat (ignored)
BOUT_PAD = 0.30       # s, video bouts are padded by this when deciding "inside chewing"
RUN_GAP = 2.0         # s, key presses closer than this form one key-press run
CHEW_SHIFT = 0.08     # s, chew time = jaw-closing trough - 0.08 s (detect_chews.CHEW_SHIFT_S)
BURST_SHIFT = 0.12    # s, burst_t = trough_t - 0.12 s (detect_chews.BURST_SHIFT_S)
DEFAULTS = dict(k=3.0, floor_ms=60.0)
WARN_SYNC = {
    "ambiguous": "Sync between video and earring audio is uncertain for this session.",
    "corrected_video": "Sync was recovered from the video chews; timing may be optimistic.",
    "auto_unreliable": "Automatic sync is unreliable for this session.",
}
CHEW_COLS = ["chew", "frame", "t", "open_t", "trough_t", "burst_t", "prominence", "rate_hz"]


def _mov_ok(path):
    """True if the .mov has a top-level 'moov' atom (otherwise the browser cannot play it)."""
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
    """sid -> paths. Only sessions with a playable video, key presses and video chews."""
    out = {}
    for wav in sorted(glob.glob(os.path.join(DATA, "Study_data_P*", "P*_*.wav"))):
        sid = os.path.basename(wav)[:-4]
        if not SID_RE.fullmatch(sid):
            continue
        movs = [m for m in sorted(glob.glob(os.path.join(os.path.dirname(wav), sid + "*.mov")))
                if "copy" not in m and _mov_ok(m)]
        txt = wav[:-4] + ".txt"
        chews = os.path.join(FACE, sid, "chews.csv")
        if not movs or not os.path.exists(txt) or not os.path.exists(chews):
            continue          # e.g. P3_beef: no video
        out[sid] = dict(sid=sid, wav=wav, txt=txt, video=movs[0], fdir=os.path.join(FACE, sid))
    return dict(sorted(out.items(), key=lambda kv: (int(kv[0].split("_")[0][1:]), kv[0])))


def sync_info(sid):
    """(offset_s, sync status). audio_offset.json first, offset_overrides.json as fallback."""
    p = os.path.join(FACE, sid, "audio_offset.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    off, sync = d.get("offset_s"), d.get("sync", "")
    if off is None and os.path.exists(OVERRIDES):
        o = json.load(open(OVERRIDES)).get(sid) or {}
        off, sync = o.get("offset_s"), o.get("sync", sync)
    return (float(off) if off is not None else 0.0), sync or ""


def read_keys(txt):
    """Key-press times (wav s) from the Audacity label file, sorted."""
    t = []
    with open(txt) as f:
        for line in f:
            p = line.split()
            try:
                t.append(float(p[0]))
            except (ValueError, IndexError):
                pass
    return np.sort(np.asarray(t, float))


def _csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=128)
def session_data(sid):
    s = sessions()[sid]
    off, sync = sync_info(sid)
    keys_w = read_keys(s["txt"])
    rows = sorted(_csv(os.path.join(s["fdir"], "chews.csv")), key=lambda r: float(r["t"]))
    chews = np.array([float(r["t"]) for r in rows], float)
    bouts = [(float(r["start_s"]), float(r["end_s"])) for r in _csv(os.path.join(s["fdir"], "bouts.csv"))]
    with wave.open(s["wav"], "rb") as w:
        wav_dur = w.getnframes() / w.getframerate()
    ft = os.path.join(s["fdir"], "frame_times.npy")
    if os.path.exists(ft):
        vend = float(np.load(ft)[-1])
    else:
        j = jaw_data(sid)
        vend = j["t0"] + j["dt"] * (len(j["v"]) - 1) if j else off + wav_dur
    span = (max(0.0, off), min(vend, off + wav_dur))      # video time where both video and wav exist
    return dict(sid=sid, offset=off, sync=sync, warning=WARN_SYNC.get(sync, ""),
                keys_wav=keys_w, keys=keys_w + off, chew_rows=rows, chews=chews, bouts=bouts,
                span=span, video_end=vend, wav_dur=wav_dur)


@lru_cache(maxsize=16)
def jaw_data(sid):
    """The detector's jaw wave (signals.csv `jaw`: fused band-passed chin-nasion + jawOpen, the
    signal render_video.py draws; up = mouth opening), resampled to an exact uniform grid."""
    sig = os.path.join(sessions()[sid]["fdir"], "signals.csv")
    if not os.path.exists(sig):
        return None
    a = np.genfromtxt(sig, delimiter=",", names=True, usecols=("t", "jaw"))
    t = a["t"]
    dt = float((t[-1] - t[0]) / (len(t) - 1)) if len(t) > 1 else 1 / 30
    tu = t[0] + np.arange(len(t)) * dt
    v = np.interp(tu, t, np.nan_to_num(a["jaw"]))
    return dict(t0=float(t[0]), dt=dt, v=np.round(v, 3).tolist(),
                lo=float(np.percentile(v, 1)), hi=float(np.percentile(v, 99)))


@lru_cache(maxsize=16)
def face_track(sid, hz=10.0):
    """Face position for the on-video CHEW cue, from chew_detection/video/outputs/<sid>/landmarks.npz
    (MediaPipe key landmarks, x/y normalised to the video frame). Averaged in 1/hz s bins:
    chin x/y and the face box (min/max x of all key points, forehead y). None where no face was found."""
    p = os.path.join(sessions()[sid]["fdir"], "landmarks.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    t, found, pts = z["t"], z["found"].astype(bool), z["pts"][:, :, :2]
    names = list(z["key_names"])
    ci = names.index("chin")
    n = int(np.ceil((t[-1] + 1e-9) * hz)) + 1
    b = np.clip(np.round(t * hz).astype(int), 0, n - 1)
    out = dict(hz=hz, cx=[None] * n, cy=[None] * n, x0=[None] * n, x1=[None] * n, y0=[None] * n)
    for k in range(n):
        m = (b == k) & found
        if not m.any():
            continue
        q = pts[m]
        out["cx"][k] = round(float(q[:, ci, 0].mean()), 4); out["cy"][k] = round(float(q[:, ci, 1].mean()), 4)
        out["x0"][k] = round(float(q[:, :, 0].min(axis=1).mean()), 4); out["x1"][k] = round(float(q[:, :, 0].max(axis=1).mean()), 4)
        out["y0"][k] = round(float(q[:, :, 1].min(axis=1).mean()), 4)
    return out


# ----------------------------------------------------------------------------- matching
def match_pairs(keys, chews, tol=MATCH_TOL):
    """Greedy one-to-one matching, closest pairs first (= audio common.py match()).
    Returns sorted list of (key_index, chew_index)."""
    keys, chews = np.asarray(keys, float), np.asarray(chews, float)
    if not len(keys) or not len(chews):
        return []
    order = np.argsort(chews); cs = chews[order]
    cand = []
    for i, k in enumerate(keys):
        lo, hi = np.searchsorted(cs, k - tol), np.searchsorted(cs, k + tol, "right")
        cand += [(abs(cs[j] - k), i, int(order[j])) for j in range(lo, hi)]
    cand.sort()
    uk, uc, out = set(), set(), []
    for _, i, j in cand:
        if i not in uk and j not in uc:
            uk.add(i); uc.add(j); out.append((i, j))
    return sorted(out)


def agreement(keys, chews, span):
    """Key-vs-video agreement inside the video span: counts, F1, lags (key - video, s)."""
    keys, chews = np.asarray(keys, float), np.asarray(chews, float)
    a, b = span
    k = keys[(keys >= a) & (keys <= b)]
    c = chews[(chews >= a) & (chews <= b)]
    pairs = match_pairs(k, c)
    lags = np.array([k[i] - c[j] for i, j in pairs])
    n = len(pairs)
    med = float(np.median(lags)) if n else 0.0
    return dict(n_keys=int(len(k)), n_chews=int(len(c)), matched=n,
                f1=round(2 * n / (len(k) + len(c)), 4) if len(k) + len(c) else 0.0,
                median_lag_ms=round(med * 1000, 1),
                sd_ms=round(float(np.std(lags, ddof=1)) * 1000, 1) if n > 1 else 0.0,
                robust_sd_ms=round(float(np.median(np.abs(lags - med))) * 1482.6, 1) if n else 0.0), lags


def _inside(t, ivs, pad=0.0):
    return any(a - pad <= t <= b + pad for a, b in ivs)


def _runs(times, gap=RUN_GAP):
    """Key-press runs: [start, end] of key presses closer than `gap`, at least 3 presses."""
    t = np.sort(np.asarray(times, float))
    out, i = [], 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and t[j + 1] - t[j] <= gap:
            j += 1
        if j - i >= 2:
            out.append((t[i], t[j]))
        i = j + 1
    return out


def compute_flags(keys_v, chews, bouts, span, k=DEFAULTS["k"], floor_ms=DEFAULTS["floor_ms"]):
    """Flags on the ORIGINAL video chews, key presses as reference (both video time, sorted).
    Returns (stats, items). Item: id, kind, t, key (index|None), key_t, chew (index|None), chew_t, lag_ms.
    kinds: lag   - matched, but the chew is far from its key press compared with the session's typical lag
           far   - unmatched key press next to an unmatched chew (the chew is > 0.25 s off)
           nochew- key press with no video chew while the video sees chewing (chew probably missed)
           nokey - video chew with no key press inside a key-press run (chew probably spurious)"""
    keys_v, chews = np.asarray(keys_v, float), np.asarray(chews, float)
    a, b = span
    kidx = np.flatnonzero((keys_v >= a) & (keys_v <= b))
    cidx = np.flatnonzero((chews >= a) & (chews <= b))
    pairs = [(int(kidx[i]), int(cidx[j])) for i, j in match_pairs(keys_v[kidx], chews[cidx])]
    lags = np.array([keys_v[i] - chews[j] for i, j in pairs])
    med = float(np.median(lags)) if len(lags) else 0.0
    mad = float(np.median(np.abs(lags - med)) * 1.4826) if len(lags) else 0.0
    thr = max(k * mad, floor_ms / 1000.0)
    stats = dict(median_lag_ms=round(med * 1000, 1), spread_ms=round(mad * 1000, 1), threshold_ms=round(thr * 1000, 1))

    raw = []   # (t, kind, key, chew)
    mk = {i for i, _ in pairs}; mc = {j for _, j in pairs}
    for (i, j), lag in zip(pairs, lags):
        if abs(lag - med) > thr:
            raw.append((chews[j], "lag", i, j))
    vb = [(s - BOUT_PAD, e + BOUT_PAD) for s, e in bouts]
    runs = _runs(keys_v[kidx])
    for i in kidx:
        if i in mk:
            continue
        if i > 0 and keys_v[i] - keys_v[i - 1] < DOUBLE_GAP:
            continue          # key repeat: a label error, not a chew question
        if _inside(keys_v[i], vb):
            raw.append((keys_v[i], "nochew", int(i), None))
    for j in cidx:
        if j not in mc and _inside(chews[j], vb) and _inside(chews[j], runs, pad=0.3):
            raw.append((chews[j], "nokey", None, int(j)))
    raw.sort(key=lambda r: r[0])

    groups = []
    for r in raw:
        if groups and r[0] - groups[-1][-1][0] < MERGE_GAP:
            groups[-1].append(r)
        else:
            groups.append([r])
    items = []
    for g in groups:
        kinds = [r[1] for r in g]
        if "nochew" in kinds and "nokey" in kinds:      # key press and chew just too far apart
            ki, cj = g[kinds.index("nochew")][2], g[kinds.index("nokey")][3]
            it = dict(kind="far", key=ki, chew=cj)
        else:
            it = dict(kind=g[0][1], key=g[0][2], chew=g[0][3])
        it["key_t"] = float(keys_v[it["key"]]) if it["key"] is not None else None
        it["chew_t"] = float(chews[it["chew"]]) if it["chew"] is not None else None
        it["lag_ms"] = round((it["key_t"] - it["chew_t"]) * 1000) if it["key"] is not None and it["chew"] is not None else None
        it["t"] = it["chew_t"] if it["chew_t"] is not None else it["key_t"]
        it["n"] = len(g)
        it["id"] = f"c{it['chew']}" if it["chew"] is not None else f"k{it['key']}"
        it["text"] = describe(it, stats["median_lag_ms"])
        items.append(it)
    return stats, items


def describe(it, med_ms):
    if it["kind"] in ("lag", "far"):
        d = it["lag_ms"] - med_ms          # > 0: key later than usual -> chew early
        return f"video chew {abs(d):.0f} ms {'early' if d > 0 else 'late'} vs key"
    return {"nochew": "no video chew for this key press", "nokey": "video chew without key press"}[it["kind"]]


# ----------------------------------------------------------------------------- export
def _f4(x):
    return f"{x:.4f}"


EXTRA_COLS = ["edit", "t_original", "key_t", "lag_ms", "match", "by"]
KEY_COLS = ["key_t", "key_t_wav", "chew", "lag_ms", "match"]


def _export_rows(sid, corrected):
    """Sorted corrected chews as chews.csv rows (plus private fields) and the key presses matched to them."""
    d = session_data(sid)
    rows = d["chew_rows"]
    j = jaw_data(sid)
    t0, dtf = (j["t0"], j["dt"]) if j else (0.0, 1 / 30)
    out = []
    for c in sorted(corrected, key=lambda c: c["t"]):
        t = float(c["t"])
        i = int(c["id"][1:]) if str(c["id"]).startswith("o") and str(c["id"])[1:].isdigit() else None
        r = dict(rows[i]) if i is not None and i < len(rows) else None
        if r is not None and abs(float(r["t"]) - t) < 5e-5:
            r.update(_t=t, edit="original", t_original=r["t"], by=c.get("by", "")); out.append(r); continue
        tr = t + CHEW_SHIFT
        nr = dict(frame=str(int(round((tr - t0) / dtf))), t=_f4(t), trough_t=_f4(tr), burst_t=_f4(tr - BURST_SHIFT),
                  open_t="", prominence="", rate_hz="", _t=t, edit="added", t_original="", by=c.get("by", ""))
        if r is not None:      # moved original chew
            dt_ = t - float(r["t"])
            nr.update(open_t=_f4(float(r["open_t"]) + dt_) if r.get("open_t") else "",
                      prominence=r.get("prominence", ""), rate_hz=r.get("rate_hz", ""), edit="moved", t_original=r["t"])
        out.append(nr)
    for n, r in enumerate(out, 1):
        r["chew"] = str(n)
    # key presses <-> corrected chews: the app's greedy ±0.25 s match, inside the video/audio span
    a, b = d["span"]
    kidx = np.flatnonzero((d["keys"] >= a) & (d["keys"] <= b))
    cidx = [n for n, r in enumerate(out) if a <= r["_t"] <= b]
    ct = np.array([out[n]["_t"] for n in cidx], float)
    pairs = {int(kidx[i]): cidx[jj] for i, jj in match_pairs(d["keys"][kidx], ct)}
    for r in out:
        r.update(key_t="", lag_ms="", match="no_key" if a <= r["_t"] <= b else "outside_audio")
    keys = []
    for k in kidx:
        kt = float(d["keys"][k]); n = pairs.get(int(k))
        if n is not None:
            r = out[n]; lag = (kt - r["_t"]) * 1000
            r.update(key_t=_f4(kt), lag_ms=f"{lag:.1f}", match="matched")
            keys.append(dict(key_t=_f4(kt), key_t_wav=f"{d['keys_wav'][k]:.6f}", chew=r["chew"], lag_ms=f"{lag:.1f}", match="matched"))
        else:
            keys.append(dict(key_t=_f4(kt), key_t_wav=f"{d['keys_wav'][k]:.6f}", chew="", lag_ms="", match="no_chew"))
    return out, keys


def chews_csv(sid, corrected, extra=False):
    """corrected: list of dicts {id, t, by?} (video time). The chews.csv columns come first, unchanged:
    untouched original chews keep their row (renumbered); moved/added chews get frame / trough_t /
    burst_t derived from t, open_t moved by the same shift, prominence/rate_hz kept for moved and empty
    for added. extra=True appends: edit, t_original, key_t (matched key press, video clock), lag_ms
    (key_t - t), match (matched / no_key / outside_audio), by."""
    out, _ = _export_rows(sid, corrected)
    cols = CHEW_COLS + (EXTRA_COLS if extra else [])
    return "\n".join([",".join(cols)] + [",".join(str(r.get(c, "")) for c in cols) for r in out]) + "\n"


def keys_csv(sid, corrected):
    """Every key press inside the video/audio span: key_t (video clock), key_t_wav (label file clock),
    the corrected chew it matched (number in the chews export), lag_ms (key - chew), match."""
    _, keys = _export_rows(sid, corrected)
    return "\n".join([",".join(KEY_COLS)] + [",".join(r[c] for c in KEY_COLS) for r in keys]) + "\n"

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
# Predictions shown to reviewers: the learned (TCN) video model + audio fill where the face is lost.
# Its `t_reviewer` column (chew placed where reviewers put it, ~0.16 s before the key press) is used as t.
# Set CHEW_PREDS=rule to go back to the rule detector's outputs/<sid>/chews.csv.
PRED_DIR = os.path.join(ROOT, "chew_detection", "video", "experiments", "learned_model", "preds", "tcn_ann+audio_fill")
USE_LEARNED = os.environ.get("CHEW_PREDS", "learned") != "rule"
# Reviewer-placed chews sit this far before their key press (median over SP gold, learned_model train.py);
# key presses are shifted back by it before matching, so the fixed ±0.25 s window still centres on the chew.
KEY_LEAD = 0.158 if USE_LEARNED else 0.0


def chews_path(sid):
    p = os.path.join(PRED_DIR, sid + "_chews.csv")
    return p if USE_LEARNED and os.path.exists(p) else os.path.join(FACE, sid, "chews.csv")


def _chew_rows(sid):
    p = chews_path(sid)
    rows = _csv(p)
    if p.startswith(PRED_DIR):
        for r in rows:
            if r.get("t_reviewer"):
                r["t"] = r["t_reviewer"]
    return sorted(rows, key=lambda r: float(r["t"]))
OVERRIDES = os.path.join(ROOT, "chew_detection", "video", "offset_overrides.json")
SID_RE = re.compile(r"^P\d+_[a-z]+$")

MATCH_TOL = 0.25      # s, greedy one-to-one key press <-> video chew (= common.py match rule)
DOUBLE_GAP = 0.20     # s, a key press this soon after the previous one is a key repeat (ignored)
CHEW_SHIFT = 0.08     # s, chew time = jaw-closing trough - 0.08 s (detect_chews.CHEW_SHIFT_S)
BURST_SHIFT = 0.12    # s, burst_t = trough_t - 0.12 s (detect_chews.BURST_SHIFT_S)
DEFAULTS = dict(k=3.0, floor_ms=60.0, peak_offset_ms=50.0, loop_s=1.2)   # loop_s: auto-loop length around a flag   # peak_offset_ms: new/moved chew = mouth-open peak + this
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


def _mtimes(*paths):
    return tuple(os.path.getmtime(p) if os.path.exists(p) else 0.0 for p in paths)


def session_data(sid):
    """Cached per session, re-read whenever chews.csv / bouts.csv / the labels / the offset file change
    (e.g. after the detector is re-run)."""
    s = sessions()[sid]
    return _session_data(sid, _mtimes(chews_path(sid), os.path.join(s["fdir"], "bouts.csv"),
                                      s["txt"], os.path.join(s["fdir"], "audio_offset.json"), OVERRIDES,
                                      os.path.join(s["fdir"], "frame_times.npy")))


@lru_cache(maxsize=128)
def _session_data(sid, _mt):
    s = sessions()[sid]
    off, sync = sync_info(sid)
    keys_w = read_keys(s["txt"])
    rows = _chew_rows(sid)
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


def jaw_data(sid):
    return _jaw_data(sid, _mtimes(os.path.join(sessions()[sid]["fdir"], "signals.csv")))


@lru_cache(maxsize=16)
def _jaw_data(sid, _mt):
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


def face_track(sid, hz=10.0):
    return _face_track(sid, hz, _mtimes(os.path.join(sessions()[sid]["fdir"], "landmarks.npz")))


@lru_cache(maxsize=16)
def _face_track(sid, hz, _mt):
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
    order = np.argsort(chews, kind="stable"); cs = chews[order]
    los, his = np.searchsorted(cs, keys - tol), np.searchsorted(cs, keys + tol, "right")   # vectorised
    cs_l, order_l = cs.tolist(), order.tolist()
    cand = []
    for i, (k, lo, hi) in enumerate(zip(keys.tolist(), los.tolist(), his.tolist())):
        cand += [(abs(cs_l[j] - k), i, order_l[j]) for j in range(lo, hi)]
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
    pairs = match_pairs(np.asarray(k, float) - KEY_LEAD, c)
    lags = np.array([k[i] - c[j] for i, j in pairs])
    n = len(pairs)
    med = float(np.median(lags)) if n else 0.0
    return dict(n_keys=int(len(k)), n_chews=int(len(c)), matched=n,
                f1=round(2 * n / (len(k) + len(c)), 4) if len(k) + len(c) else 0.0,
                median_lag_ms=round(med * 1000, 1),
                sd_ms=round(float(np.std(lags, ddof=1)) * 1000, 1) if n > 1 else 0.0,
                robust_sd_ms=round(float(np.median(np.abs(lags - med))) * 1482.6, 1) if n else 0.0), lags


RUN_GAP_S = 1.5      # s, same-kind mismatches closer than this form one stretch item
PAIR_GAP = 0.30      # s, an unmatched key press this close to an unmatched chew = one "far" item


def compute_flags(keys_v, chews, bouts, span, k=DEFAULTS["k"], floor_ms=DEFAULTS["floor_ms"]):
    """Flags on the ORIGINAL video chews, key presses as reference (both video time, sorted).
    Every mismatch inside the video/audio span is flagged:
      lag      - matched, but the chew is far from its key press compared with the session's typical lag
      far      - unmatched key press with an unmatched chew within 0.3 s (the chew is > 0.25 s off)
      nochew   - key press with no video chew            (key repeats < 0.2 s after a press are ignored)
      nokey    - video chew with no key press
    Every mismatch is its own item. Same-kind nochew / nokey closer than 1.5 s to each other are a
    run: their items carry run (stable id from the first/last index, e.g. "rc8-13"), run_kind, run_n,
    run_t, run_t_end, for the bulk actions. Returns (stats, items)."""
    keys_v, chews = np.asarray(keys_v, float), np.asarray(chews, float)
    a, b = span
    kidx = np.flatnonzero((keys_v >= a) & (keys_v <= b))
    cidx = np.flatnonzero((chews >= a) & (chews <= b))
    pairs = [(int(kidx[i]), int(cidx[j])) for i, j in match_pairs(keys_v[kidx] - KEY_LEAD, chews[cidx])]
    lags = np.array([keys_v[i] - chews[j] for i, j in pairs])
    med = float(np.median(lags)) if len(lags) else 0.0
    mad = float(np.median(np.abs(lags - med)) * 1.4826) if len(lags) else 0.0
    thr = max(k * mad, floor_ms / 1000.0)
    stats = dict(median_lag_ms=round(med * 1000, 1), spread_ms=round(mad * 1000, 1), threshold_ms=round(thr * 1000, 1))

    mk = {i for i, _ in pairs}; mc = {j for _, j in pairs}
    singles = []      # (t, kind, key, chew)
    for (i, j), lag in zip(pairs, lags):
        if abs(lag - med) > thr:
            singles.append((chews[j], "lag", i, j))
    uk = [int(i) for i in kidx if i not in mk and not (i > 0 and keys_v[i] - keys_v[i - 1] < DOUBLE_GAP)]
    uc = [int(j) for j in cidx if j not in mc]
    # pair an unmatched key press with an unmatched chew right next to it -> "far"
    used_c = set()
    rest_k = []
    for i in uk:
        cand = [j for j in uc if j not in used_c and abs(chews[j] - (keys_v[i] - KEY_LEAD)) < PAIR_GAP]
        if cand:
            j = min(cand, key=lambda j: abs(chews[j] - (keys_v[i] - KEY_LEAD))); used_c.add(j)
            singles.append((chews[j], "far", i, j))
        else:
            rest_k.append(i)
    rest_c = [j for j in uc if j not in used_c]

    def runs(members, times):
        grp = []
        for m in members:
            if grp and times[m] - times[grp[-1]] >= RUN_GAP_S:
                yield grp; grp = []
            grp.append(m)
        if grp:
            yield grp
    run_of = {}       # ("k"|"c", index) -> run info, for runs of >= 2 same-kind mismatches
    for pre, grp_list, times, kind in (("k", runs(rest_k, keys_v), keys_v, "nochew"), ("c", runs(rest_c, chews), chews, "nokey")):
        for grp in grp_list:
            if len(grp) < 2:
                continue
            info = dict(run=f"r{pre}{grp[0]}-{grp[-1]}", run_kind=kind, run_n=len(grp),
                        run_t=float(times[grp[0]]), run_t_end=float(times[grp[-1]]))
            for m in grp:
                run_of[(pre, m)] = info
    for i in rest_k:
        singles.append((keys_v[i], "nochew", i, None))
    for j in rest_c:
        singles.append((chews[j], "nokey", None, j))
    items = []
    for t, kind, ki, cj in singles:
        it = dict(kind=kind, key=ki, chew=cj)
        it["key_t"] = float(keys_v[ki]) if ki is not None else None
        it["chew_t"] = float(chews[cj]) if cj is not None else None
        it["lag_ms"] = round((it["key_t"] - it["chew_t"]) * 1000) if ki is not None and cj is not None else None
        it["t"] = it["chew_t"] if cj is not None else it["key_t"]
        it["id"] = f"c{cj}" if cj is not None else f"k{ki}"
        r = run_of.get(("k", ki)) if kind == "nochew" else run_of.get(("c", cj)) if kind == "nokey" else None
        if r:
            it.update(r)
        it["text"] = describe(it, stats["median_lag_ms"])
        items.append(it)
    items.sort(key=lambda it: it["t"])
    return stats, items


CATEGORY = {"accept": "accept", "snap": "snap/move", "move": "snap/move", "delete": "delete", "add": "add"}


RESOLVE_MOVED_S = 0.001   # an original chew further than this from its predicted time counts as moved


def in_reviewed(t, reviewed):
    return any(a - 1e-6 <= t <= b + 1e-6 for a, b in (reviewed or []))


def resolved_by_chews(it, chews_t, orig_ids):
    """True when the reviewer's chews already settle this mismatch, so it needs no separate decision:
    nochew   - a reviewer chew now matches the key press
    nokey    - the predicted chew was deleted or moved
    lag/far  - the predicted chew was moved or deleted, or a reviewer chew now sits on the key press
    chews_t: sorted times of chews the reviewer placed or moved; orig_ids: {'o<i>': t} of reviewer chews still carrying a prediction id."""
    kt = it.get("key_t")
    # only chews the reviewer placed or moved count (an untouched prediction near the key is what was flagged)
    near_key = kt is not None and any(abs(t - (kt - KEY_LEAD)) <= MATCH_TOL for t in chews_t)
    if it["kind"] == "nochew":
        return near_key
    ct = it.get("chew_t"); oid = f"o{it['chew']}" if it.get("chew") is not None else None
    gone_or_moved = oid is not None and (oid not in orig_ids or abs(orig_ids[oid] - ct) > RESOLVE_MOVED_S)
    if it["kind"] == "nokey":
        return gone_or_moved
    return gone_or_moved or (kt is not None and any(abs(t - (kt - KEY_LEAD)) <= 0.08 for t in chews_t))


def done_checker(a):
    """item -> done? for reviewer annotation `a` (None = not started): explicitly decided, inside a stretch
    the reviewer marked as reviewed, or already resolved by the reviewer's own chews."""
    if not a:
        return lambda it: False
    dec = a.get("decisions") or {}
    rev = a.get("reviewed") or []
    orig = {c["id"]: float(c["t"]) for c in a.get("chews") or [] if str(c.get("id", "")).startswith("o")}
    pred = session_data(a["sid"])["chews"] if a.get("sid") in sessions() else np.array([])

    def touched(c):            # placed or moved by the reviewer, i.e. not an untouched prediction
        cid = str(c.get("id", ""))
        if not cid.startswith("o") or not cid[1:].isdigit():
            return True
        i = int(cid[1:])
        return i >= len(pred) or abs(float(c["t"]) - pred[i]) > RESOLVE_MOVED_S
    chews_t = sorted(float(c["t"]) for c in a.get("chews") or [] if touched(c))
    return lambda it: it["id"] in dec or in_reviewed(it["t"], rev) or resolved_by_chews(it, chews_t, orig)


def item_done(it, dec, a=None):
    if a is not None:
        return done_checker(a)(it)
    return it["id"] in dec


def outcomes_all(items, a):
    """flag id -> outcome category for every flag that is done for reviewer annotation `a`: explicit decisions,
    plus flags inside a reviewed stretch (= accepted as predicted) or settled by the reviewer's own chews
    (nochew -> add, nokey -> delete, lag/far -> snap/move, or delete if the chew is gone)."""
    if not a:
        return {}
    dec = a.get("decisions") or {}
    out = outcomes(items, dec)
    done = done_checker(a)
    ids = {c["id"] for c in a.get("chews") or []}
    for it in items:
        if it["id"] in out or not done(it):
            continue
        if in_reviewed(it["t"], a.get("reviewed")):
            out[it["id"]] = "accept"
        elif it["kind"] == "nochew":
            out[it["id"]] = "add"
        elif it["kind"] == "nokey" or f"o{it['chew']}" not in ids:
            out[it["id"]] = "delete"
        else:
            out[it["id"]] = "snap/move"
    return out


def pred_sig(sid):
    """Fingerprint of the predictions a reviewer's chew / flag ids (o<i>, c<i>) index into."""
    import hashlib
    t = session_data(sid)["chews"]
    return f"{len(t)}:" + hashlib.sha1(np.round(t, 3).tobytes()).hexdigest()[:12]


def rebase(a, sid):
    """Carry a reviewer's annotation over to NEW predictions (after a model retrain) without re-pointing ids:
      * chews inside reviewed stretches, and chews the reviewer placed or moved, are kept (prediction ids
        become r<i>, so they no longer point at a prediction);
      * untouched old predictions outside reviewed stretches are replaced by the new predictions there;
      * index-based decisions are moved to decisions_stale (their flags are recomputed; flags settled by the
        kept chews or inside reviewed stretches stay done).
    Needs the old prediction times stored in the file (preds_t); without them every old prediction id
    outside reviewed stretches counts as untouched."""
    old_t = a.get("preds_t") or []
    rev = a.get("reviewed") or []
    new_t = session_data(sid)["chews"]
    keep = []
    for c in a.get("chews") or []:
        cid = str(c.get("id", ""))
        is_pred = cid.startswith("o") and cid[1:].isdigit()
        moved = is_pred and (int(cid[1:]) >= len(old_t) or abs(float(c["t"]) - old_t[int(cid[1:])]) > RESOLVE_MOVED_S) if old_t else False
        if not is_pred or moved or in_reviewed(float(c["t"]), rev):
            c = dict(c)
            if is_pred:
                c["id"] = "r" + cid[1:] + "_" + (a.get("preds_sig") or "old").split(":")[-1][:6]
            keep.append(c)
    add = [dict(id=f"o{i}", t=float(t)) for i, t in enumerate(new_t) if not in_reviewed(float(t), rev)]
    b = dict(a)
    b["chews"] = sorted(keep + add, key=lambda c: c["t"])
    stale = dict(b.get("decisions_stale") or {}); stale[a.get("preds_sig") or "unknown"] = a.get("decisions") or {}
    b["decisions_stale"] = stale; b["decisions"] = {}
    b["preds_sig"] = pred_sig(sid); b["preds_t"] = [round(float(t), 4) for t in new_t]
    return b


def outcomes(items, dec):
    """flag id -> decision category, for the decided flags (every flag is one individual mismatch)."""
    return {it["id"]: CATEGORY.get(dec[it["id"]].get("a"), "accept") for it in items if it["id"] in dec}


def describe(it, med_ms):
    if it["kind"] in ("lag", "far"):
        d = it["lag_ms"] - med_ms          # > 0: key later than usual -> chew early
        return f"video chew {abs(d):.0f} ms {'early' if d > 0 else 'late'} vs key"
    return {"nochew": "no video chew for this key press", "nokey": "video chew without key press"}[it["kind"]]


# ----------------------------------------------------------------------------- export
def _f4(x):
    return f"{x:.4f}"


EXTRA_COLS = ["edit", "t_original", "key_t", "lag_ms", "match", "by", "unsure", "note", "anchor"]
KEY_COLS = ["key_t", "key_t_wav", "chew", "lag_ms", "match"]


def _export_rows(sid, corrected):
    """Sorted corrected chews as chews.csv rows (plus private fields) and the key presses matched to them."""
    d = session_data(sid)
    rows = d["chew_rows"]
    j = jaw_data(sid)
    t0, dtf = (j["t0"], j["dt"]) if j else (0.0, 1 / 30)
    # trough offset of this session's predictions (rule detector: +0.08 s; learned model's reviewer-convention t: larger)
    sh = [float(r["trough_t"]) - float(r["t"]) for r in rows if r.get("trough_t")]
    shift = float(np.median(sh)) if sh else CHEW_SHIFT
    out = []
    for c in sorted(corrected, key=lambda c: c["t"]):
        t = float(c["t"])
        i = int(c["id"][1:]) if str(c["id"]).startswith("o") and str(c["id"])[1:].isdigit() else None
        r = dict(rows[i]) if i is not None and i < len(rows) else None
        un = dict(unsure="1" if c.get("unsure") else "0", note=_csv_cell(c.get("note", "") if c.get("unsure") else ""),
                  anchor=c.get("anchor", "") if c.get("anchor") in ("peak", "exact") else "")
        if r is not None and abs(float(r["t"]) - t) < 5e-5:
            r.update(_t=t, edit="original", t_original=r["t"], by=c.get("by", ""), **un); out.append(r); continue
        tr = t + shift
        nr = dict(frame=str(int(round((tr - t0) / dtf))), t=_f4(t), trough_t=_f4(tr), burst_t=_f4(tr - BURST_SHIFT),
                  open_t="", prominence="", rate_hz="", _t=t, edit="added", t_original="", by=c.get("by", ""), **un)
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
    pairs = {int(kidx[i]): cidx[jj] for i, jj in match_pairs(d["keys"][kidx] - KEY_LEAD, ct)}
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


def _csv_cell(s):
    s = str(s or "").replace("\r", " ").replace("\n", " ")
    return '"' + s.replace('"', '""') + '"' if any(ch in s for ch in ',"') else s


def chews_csv(sid, corrected, extra=False):
    """corrected: list of dicts {id, t, by?} (video time). The chews.csv columns come first, unchanged:
    untouched original chews keep their row (renumbered); moved/added chews get frame / trough_t /
    burst_t derived from t, open_t moved by the same shift, prominence/rate_hz kept for moved and empty
    for added. extra=True appends: edit, t_original, key_t (matched key press, video clock), lag_ms
    (key_t - t), match (matched / no_key / outside_audio), by, unsure (0/1), note (reviewer's note, CSV-quoted), anchor (peak = placed at the mouth-open peak
    + peak_offset_ms, exact = placed exactly; empty = the detector's own placement)."""
    out, _ = _export_rows(sid, corrected)
    cols = CHEW_COLS + (EXTRA_COLS if extra else [])
    return "\n".join([",".join(cols)] + [",".join(str(r.get(c, "")) for c in cols) for r in out]) + "\n"


def keys_csv(sid, corrected):
    """Every key press inside the video/audio span: key_t (video clock), key_t_wav (label file clock),
    the corrected chew it matched (number in the chews export), lag_ms (key - chew), match."""
    _, keys = _export_rows(sid, corrected)
    return "\n".join([",".join(KEY_COLS)] + [",".join(r[c] for c in KEY_COLS) for r in keys]) + "\n"

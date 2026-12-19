"""Chew annotation app v2: video + synced audio; the video chew detector's chews are checked against
the key presses, disagreements are flagged, and a human corrects the CHEWS.

Read-only inputs: data/raw_data/Study_data_P#/P#_<food>{_video.mov,.wav,.txt},
                  chew_detection/video/outputs/<sid>/{chews.csv,bouts.csv,signals.csv,audio_offset.json}
Written:          annotation_app/v2/annotations/<sid>/<INITIALS>.json   one file per annotator: corrected
                                                                        chews + decisions (nobody else writes it)
                  annotation_app/v2/annotations/export/<sid>_<INITIALS>_chews.csv
                  annotation_app/v2/annotations/merged/<sid>.json        only on request (merge.py)
                  annotation_app/v2/annotations/_settings.json          flag sensitivity

Run: ../../.venv/bin/python server.py [--port 8770]  ->  http://127.0.0.1:8770
"""
import argparse, glob, json, os, re, threading, time, uuid

import numpy as np
from flask import Flask, abort, jsonify, request, send_file

import core
import merge as merge_mod
import compare as compare_mod

HERE = core.HERE
ANN = os.path.join(HERE, "annotations")
EXPORT = os.path.join(ANN, "export")
SETTINGS = os.path.join(ANN, "_settings.json")
FORMAT = "v2-chews"
WHO_RE = re.compile(r"^[A-Z]{2,4}$")
os.makedirs(EXPORT, exist_ok=True)

app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")
_lock = threading.Lock()


@app.errorhandler(Exception)
def _err(e):
    from werkzeug.exceptions import HTTPException
    code = e.code if isinstance(e, HTTPException) else 500
    if code == 500:
        import traceback; traceback.print_exc()
    if not request.path.startswith("/api/"):
        return e if isinstance(e, HTTPException) else ("server error", 500)
    return jsonify(ok=False, error=getattr(e, "description", None) or str(e)), code


# ----------------------------------------------------------------------------- storage
def _atomic_write(path, text):
    tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def settings():
    s = dict(core.DEFAULTS)
    if os.path.exists(SETTINGS):
        try:
            s.update({k: float(v) for k, v in json.load(open(SETTINGS)).items() if k in s})
        except (ValueError, OSError, AttributeError):
            pass
    return s


def _sid(sid):
    if sid not in core.sessions():
        abort(404, f"unknown session {sid}")
    return sid


def _who(w, required=False):
    w = (w or "").strip().upper()
    if WHO_RE.fullmatch(w):
        return w
    if required:
        abort(400, "initials required (2-4 letters)")
    return None


def ann_path(sid, who):
    return os.path.join(ANN, sid, f"{who}.json")


def annotators(sid):
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(ANN, sid, "*.json"))
                  if WHO_RE.fullmatch(os.path.basename(p)[:-5]))


def load_ann(sid, who):
    """This annotator's saved correction, or None. Files of another format or unreadable files are
    ignored (never read as someone's work)."""
    if not who:
        return None
    p = ann_path(sid, who)
    if not os.path.exists(p):
        return None
    try:
        a = json.load(open(p))
    except (ValueError, OSError):
        return None
    if not isinstance(a, dict) or a.get("format") != FORMAT or not isinstance(a.get("chews"), list):
        return None
    return a


_flag_cache = {}


def flags_for(sid):
    """compute_flags, memoised per session data (session_data is re-read when its files change) + settings."""
    d = core.session_data(sid)
    st = settings()
    hit = _flag_cache.get(sid)
    if hit is None or hit[0] is not d or hit[1] != (st["k"], st["floor_ms"]):
        hit = _flag_cache[sid] = (d, (st["k"], st["floor_ms"]), core.compute_flags(d["keys"], d["chews"], d["bouts"], d["span"], k=st["k"], floor_ms=st["floor_ms"]))
    return hit[2]


# ----------------------------------------------------------------------------- blind assignments
ASSIGN = os.path.join(ANN, "assignments.json")


def assignments():
    """annotations/assignments.json (make_assignments.py), or {} when there is none."""
    try:
        a = json.load(open(ASSIGN))
        return a if isinstance(a.get("reviewers"), dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def queue_of(who):
    """The ordered session list of an assigned reviewer, or None (= not assigned: sees everything)."""
    q = assignments().get("reviewers", {}).get(who or "")
    return [s for s in q if s in core.sessions()] if isinstance(q, list) else None


def _allowed(sid, who):
    """Every reviewer may open any session (their own queue is only the default order); kept as the
    single place to restrict access again if needed."""
    return None


def _not_reviewer(who):
    if queue_of(who) is not None:
        abort(403, "not available to assigned reviewers")


def _progress(items, a):
    done = core.done_checker(a)
    return sum(1 for it in items if not done(it))


def summary(sid, who):
    """Session row for annotator `who` (stats on their corrected chews; original chews if none),
    plus everybody's progress on this session."""
    d = core.session_data(sid)
    _, items = flags_for(sid)
    a = load_ann(sid, who)
    left = _progress(items, a)
    chews = [c["t"] for c in a["chews"]] if a else d["chews"]
    ag, lags = core.agreement(d["keys"], chews, d["span"])
    people = []
    blind = queue_of(who) is not None      # assigned reviewers never see anybody else's work
    for w in ([] if blind else annotators(sid)):
        aw = load_ann(sid, w)
        if aw:
            lw = _progress(items, aw)
            people.append(dict(who=w, left=lw, total=len(items), done=lw == 0))
    n_unsure = sum(1 for c in a["chews"] if c.get("unsure")) + len(a.get("flag_notes") or {}) if a else 0
    return dict(sid=sid, pid=sid.split("_")[0], total=len(items), left=left, done=left == 0, started=bool(a), n_unsure=n_unsure,
                warning=d["warning"], annotators=people,
                n_chews_orig=int(np.sum((d["chews"] >= d["span"][0]) & (d["chews"] <= d["span"][1]))),
                **ag), lags


# ----------------------------------------------------------------------------- pages / api
@app.get("/")
def index():
    return send_file(os.path.join(HERE, "static", "index.html"))


@app.get("/api/sessions")
def api_sessions():
    who = _who(request.args.get("who"))
    q = queue_of(who)
    if q is not None:      # assigned reviewer: own queue first (its random order), then all others by name
        mine = [dict(summary(s, who)[0], mine=True) for s in q]
        rest = [dict(summary(s, who)[0], mine=False) for s in sorted(core.sessions(), key=lambda s: (int(s.split("_")[0][1:]), s)) if s not in q]
        return jsonify(mine + rest)
    out = [summary(s, who)[0] for s in core.sessions()]
    out.sort(key=lambda r: (-r["left"], r["sid"]))
    return jsonify(out)


@app.get("/api/overview")
def api_overview():
    """Per-session key-vs-video agreement on the corrected chews, grouped by participant."""
    who = _who(request.args.get("who"))
    q = queue_of(who)
    groups = {}
    for sid in core.sessions():
        row, lags = summary(sid, who)
        g = groups.setdefault(row["pid"], dict(pid=row["pid"], sessions=[], lags=[]))
        g["sessions"].append(row); g["lags"].extend(lags.tolist())
    out = []
    for pid, g in groups.items():
        rows, lags = g["sessions"], np.array(g["lags"])
        nk, nc, m = (sum(r[k] for r in rows) for k in ("n_keys", "n_chews", "matched"))
        med = float(np.median(lags)) if len(lags) else 0.0
        out.append(dict(pid=pid, sessions=rows, n_keys=nk, n_chews=nc, matched=m,
                        n_chews_orig=sum(r["n_chews_orig"] for r in rows),
                        f1=round(2 * m / (nk + nc), 4) if nk + nc else 0.0,
                        median_lag_ms=round(med * 1000, 1),
                        sd_ms=round(float(np.std(lags, ddof=1)) * 1000, 1) if len(lags) > 1 else 0.0,
                        total=sum(r["total"] for r in rows), left=sum(r["left"] for r in rows),
                        done=sum(r["done"] for r in rows), n_unsure=sum(r["n_unsure"] for r in rows)))
    out.sort(key=lambda g: int(g["pid"][1:]))
    return jsonify(dict(blind=q is not None, groups=out))


@app.get("/api/reviewers")
def api_reviewers():
    """Initials of the assigned reviewers (no queues, no overlap): for the initials typo check."""
    return jsonify(sorted(assignments().get("reviewers", {})))


@app.get("/api/settings")
def get_settings():
    return jsonify(settings())


@app.put("/api/settings")
def put_settings():
    body = request.get_json(force=True) or {}
    s = settings()
    who = _who(request.args.get("who") or body.get("by"))
    for k in s:
        if k in body and k in ("k", "floor_ms") and float(body[k]) != s[k] and (not who or queue_of(who) is not None):
            abort(403, "flag sensitivity (k, floor) is set by the coordinator, not by reviewers")
        if k in body:
            v = float(body[k])
            if not (0 <= v <= 1000):
                abort(400, f"bad {k}")
            s[k] = v
    with _lock:
        _atomic_write(SETTINGS, json.dumps(s, indent=1))
    return jsonify(s)


@app.get("/api/session/<sid>")
def api_session(sid):
    _sid(sid)
    d = core.session_data(sid)
    stats, items = flags_for(sid)
    who = _who(request.args.get("who"))
    _allowed(sid, who)
    a = load_ann(sid, who)
    rebased = False
    if a and a.get("preds_sig") and a["preds_sig"] != core.pred_sig(sid):
        with _lock:     # predictions changed since this reviewer saved: carry the work over (backup first)
            p = ann_path(sid, who)
            _atomic_write(p[:-5] + time.strftime(".before_rebase_%Y%m%d_%H%M%S.json.bak"), json.dumps(a, indent=1))
            a = core.rebase(a, sid); a["rev"] = uuid.uuid4().hex[:12]
            _atomic_write(p, json.dumps(a, indent=1))
        rebased = True
    return jsonify(dict(
        rebased=rebased, sid=sid, offset=d["offset"], sync=d["sync"], warning=d["warning"], span=d["span"],
        video_end=d["video_end"], keys=d["keys"].tolist(),
        chews=[dict(id=f"o{i}", t=float(t)) for i, t in enumerate(d["chews"])],
        jaw=core.jaw_data(sid), stats=stats, items=items, settings=settings(),
        annotation=a, who=who, annotators=summary(sid, who)[0]["annotators"] if who else [], match_tol=core.MATCH_TOL, chew_shift=core.CHEW_SHIFT, key_lead=core.KEY_LEAD))


@app.get("/api/session/<sid>/face")
def api_face(sid):
    _sid(sid)
    return jsonify(core.face_track(sid))


@app.put("/api/annotation/<sid>")
def put_annotation(sid):
    _sid(sid)
    body = request.get_json(force=True)
    if not isinstance(body, dict) or not isinstance(body.get("chews"), list) or not isinstance(body.get("decisions"), dict):
        abort(400, "bad body")
    who = _who(body.get("by"), required=True)
    _allowed(sid, who)
    chews = []
    for c in body["chews"]:
        t = float(c["t"])
        if not (-1e4 < t < 1e5):
            abort(400, "bad chew time")
        e = dict(id=str(c["id"]), t=round(t, 5))
        if c.get("by"):
            e["by"] = _who(c["by"]) or who
        if c.get("anchor") in ("peak", "exact"):    # how a new / moved chew was placed
            e["anchor"] = c["anchor"]
        if c.get("unsure"):        # reviewer not sure about this chew (+ optional short note)
            e.update(unsure=True, note=str(c.get("note") or "")[:300], unsure_by=who, unsure_at=str(c.get("unsure_at") or "")[:32])
        chews.append(e)
    flag_notes = {}               # flags / stretches marked unsure: id -> {unsure, note, by, at}
    for k, v in (body.get("flag_notes") or {}).items():
        if isinstance(v, dict) and v.get("unsure"):
            flag_notes[str(k)[:40]] = dict(unsure=True, note=str(v.get("note") or "")[:300], by=who, at=str(v.get("at") or "")[:32])
    log = [dict(a=str(x.get("a", ""))[:12], target=str(x.get("target", ""))[:40], note=str(x.get("note") or "")[:300],
                at=str(x.get("at", ""))[:32], by=who)
           for x in (body.get("log") or [])[-5000:] if isinstance(x, dict)]
    chews.sort(key=lambda c: c["t"])
    reviewed = []                 # stretches the reviewer marked as reviewed: [[t0, t1], ...] (video s), merged
    for r in (body.get("reviewed") or [])[:500]:
        try:
            a_, b_ = sorted((float(r[0]), float(r[1])))
        except (TypeError, ValueError, IndexError):
            continue
        if b_ > a_ >= 0 and np.isfinite(b_):
            reviewed.append([round(a_, 3), round(b_, 3)])
    reviewed.sort()
    merged = []
    for a_, b_ in reviewed:
        if merged and a_ <= merged[-1][1] + 1e-3:
            merged[-1][1] = max(merged[-1][1], b_)
        else:
            merged.append([a_, b_])
    reviewed = merged
    p = ann_path(sid, who)
    with _lock:
        cur = load_ann(sid, who)
        if (cur and body.get("rev") != cur.get("rev")) or (not cur and body.get("rev")):
            return jsonify(ok=False, error="changed in another tab: reload the page", rev=(cur or {}).get("rev")), 409
        out = dict(format=FORMAT, sid=sid, by=who, rev=uuid.uuid4().hex[:12],
                   created=(cur or {}).get("created") or time.strftime("%Y-%m-%dT%H:%M:%S"),
                   updated=time.strftime("%Y-%m-%dT%H:%M:%S"), clock="video time (s)",
                   source=os.path.relpath(core.chews_path(sid), core.ROOT), settings=settings(),
                   chews=chews, decisions=body["decisions"], flag_notes=flag_notes, log=log, reviewed=reviewed,
                   preds_sig=core.pred_sig(sid), preds_t=[round(float(t), 4) for t in core.session_data(sid)["chews"]])
        for k_ in ("decisions_stale", "decisions_before_learned_model"):      # history kept across saves
            if cur and cur.get(k_):
                out[k_] = cur[k_]
        os.makedirs(os.path.dirname(p), exist_ok=True)
        _atomic_write(p, json.dumps(out, indent=1))
    return jsonify(ok=True, rev=out["rev"], summary=summary(sid, who)[0])


@app.post("/api/export/<sid>")
def api_export(sid):
    _sid(sid)
    who = _who(request.args.get("who"), required=True)
    _allowed(sid, who)
    a = load_ann(sid, who)
    chews = a["chews"] if a else [dict(id=f"o{i}", t=float(t)) for i, t in enumerate(core.session_data(sid)["chews"])]
    txt = core.chews_csv(sid, chews, extra=True)
    p = os.path.join(EXPORT, f"{sid}_{who}_chews.csv")
    pk = os.path.join(EXPORT, f"{sid}_{who}_keys.csv")
    with _lock:
        _atomic_write(p, txt)
        _atomic_write(pk, core.keys_csv(sid, chews))
    return jsonify(ok=True, path=os.path.relpath(p, core.ROOT), keys_path=os.path.relpath(pk, core.ROOT), n=txt.count("\n") - 1)


@app.post("/api/merge/<sid>")
def api_merge(sid):
    _sid(sid)
    _not_reviewer(_who(request.args.get("who")))
    with _lock:
        m = merge_mod.merge(sid, write=True)
    return jsonify(ok=True, path=os.path.relpath(merge_mod.merged_path(sid), core.ROOT),
                   annotators=m["annotators"], n_agree=len(m["agreed"]), n_conflicts=len(m["conflicts"]))


@app.get("/compare")
def compare_page():
    return send_file(os.path.join(HERE, "static", "compare.html"))


@app.get("/api/compare")
def api_compare():
    """Agreement between reviewers on the overlap sessions. Never for an assigned reviewer."""
    _not_reviewer(_who(request.args.get("who")))
    revs = list(assignments().get("reviewers", {}))
    a, b = (request.args.get("a") or (revs[0] if revs else "")).upper(), (request.args.get("b") or (revs[1] if len(revs) > 1 else "")).upper()
    if not (WHO_RE.fullmatch(a) and WHO_RE.fullmatch(b)):
        abort(400, "need two reviewers (?a=FY&b=SP or an assignments.json)")
    return jsonify(compare_mod.compare(a, b))


@app.get("/media/video/<sid>")
def media_video(sid):
    return send_file(core.sessions()[_sid(sid)]["video"], mimetype="video/mp4", conditional=True)


@app.get("/media/audio/<sid>")
def media_audio(sid):
    return send_file(core.sessions()[_sid(sid)]["wav"], mimetype="audio/wav", conditional=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print(f"chew annotation v2 -> http://{a.host}:{a.port}  ({len(core.sessions())} sessions)")
    app.run(host=a.host, port=a.port, threaded=True, debug=False)

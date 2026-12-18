"""JSON behind /signals, /chewing and /evolution."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

import numpy as np

import analysis_data as analysis_data

bp = Blueprint("api_analysis", __name__)


@bp.route("/api/analysis/sessions")
def api_analysis_sessions():
    w = request.args.get("window", type=int) or analysis_data.DEFAULT_WINDOW
    # Stage 1 is the canonical session list: it is one row per sample and does
    # not depend on a window size at all.
    ss = analysis_data.stage1_sessions() or analysis_data.sessions(w)
    return jsonify({"window_sec": w, "source": "stage1",
                    "windows": analysis_data.available_windows(),
                    "sessions": [{k: v for k, v in x.items() if k != "path"} for x in ss]})


@bp.route("/api/analysis/series")
def api_analysis_series():
    """Decimated channel traces for a time range, with chews and food bands."""
    sid = request.args.get("session", "")
    w = request.args.get("window", type=int) or analysis_data.DEFAULT_WINDOW
    req = [c for c in (request.args.get("channels", "") or "").split(",") if c]
    specs = [c for c in req if c in analysis_data.SPEC_CHANNELS]
    chans = [c for c in req if c in analysis_data.ALL_CHANNELS]
    if not chans and not specs:
        chans = ["acc_mag"]
    maxpts = min(6000, request.args.get("max_points", type=int) or 2000)
    try:
        sess = analysis_data.load(sid, w, request.args.get("source", "stage1"))
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 404

    t = sess["t_ms"]
    t0 = request.args.get("t0", type=int) or int(t[0])
    t1 = request.args.get("t1", type=int) or int(t[-1])
    lo, hi = np.searchsorted(t, [t0, t1])
    lo, hi = int(max(0, lo)), int(min(t.size, max(lo + 2, hi)))
    tt = t[lo:hi]

    out = []
    for c in chans:
        y = analysis_data.derive(sess, c)[lo:hi]
        xs, ys = analysis_data.decimate(tt, y, maxpts)
        out.append({"kind": "line", "channel": c, "t": xs, "y": ys,
                    "drift_suspect": c in analysis_data.DRIFT_SUSPECT})

    # Spectrogram panels share the request so they stay locked to the same view
    # as the traces: one range, one set of chew ticks, one cursor.
    fmax = request.args.get("fmax", type=float) or 10.0
    nper = min(512, max(32, request.args.get("nperseg", type=int) or 128))
    hop = request.args.get("hop", type=int)
    hop = min(nper, max(1, hop)) if hop else None
    zoom = min(8, max(1, request.args.get("freq_zoom", type=int) or 1))
    cap = min(6000, max(200, request.args.get("max_cols", type=int) or 1400))
    for c in specs:
        y = analysis_data.derive(sess, analysis_data.SPEC_CHANNELS[c])[lo:hi]
        sp = analysis_data.spectrogram_series(y, analysis_data.FS, nper, fmax,
                                              max_frames=cap, hop=hop,
                                              freq_zoom=zoom)
        # `spectrogram` returns seconds from the start of the slice; the page
        # plots on the session's absolute millisecond axis like everything else
        t_ms = [int(tt[0]) + int(round(v * 1000)) for v in sp["t"]] if len(tt) else []
        out.append({"kind": "spec", "channel": c,
                    "source": analysis_data.SPEC_CHANNELS[c],
                    "t": t_ms, "f": sp["f"], "z": sp["z"],
                    "nperseg": nper, "fmax": fmax, "hop": hop or nper // 4,
                    "freq_zoom": zoom})

    ch = sess["chew_ms"]
    ch = ch[(ch >= t0) & (ch <= t1)]
    spans = [s for s in analysis_data.label_spans(sess)
             if s["t1"] >= t0 and s["t0"] <= t1]
    return jsonify({"session": sid, "window_sec": w,
                    "t_start": int(t[0]), "t_end": int(t[-1]),
                    "t0": int(tt[0]), "t1": int(tt[-1]),
                    "series": out, "chews": ch.tolist(), "spans": spans,
                    "fs": analysis_data.FS})


@bp.route("/api/analysis/behaviour")
def api_analysis_behaviour():
    w = request.args.get("window", type=int) or analysis_data.DEFAULT_WINDOW
    gap = request.args.get("gap_s", type=float) or analysis_data.BURST_GAP_S
    ids = [i for i in (request.args.get("sessions", "") or "").split(",") if i]
    if not ids:
        # stage1 FIRST, like /api/analysis/sessions does. `sessions(w)` lists
        # machine_learning_/data/<w>_sec_with_filtered_ppg/, a directory that no
        # longer exists, so it returns [] -- and an empty session list here does
        # not error, it renders an empty page. That is what /chewing and
        # /evolution were doing.
        ids = [s["id"] for s in (analysis_data.stage1_sessions()
                                 or analysis_data.sessions(w))]
    src = request.args.get("source", "stage1")
    return jsonify(analysis_data.behaviour(ids, w, gap, src))


@bp.route("/api/analysis/evolution")
def api_analysis_evolution():
    w = request.args.get("window", type=int) or analysis_data.DEFAULT_WINDOW
    bins = min(40, max(3, request.args.get("bins", type=int) or 10))
    gap = request.args.get("gap_s", type=float) or analysis_data.BURST_GAP_S
    ids = [i for i in (request.args.get("sessions", "") or "").split(",") if i]
    if not ids:
        # stage1 FIRST, like /api/analysis/sessions does. `sessions(w)` lists
        # machine_learning_/data/<w>_sec_with_filtered_ppg/, a directory that no
        # longer exists, so it returns [] -- and an empty session list here does
        # not error, it renders an empty page. That is what /chewing and
        # /evolution were doing.
        ids = [s["id"] for s in (analysis_data.stage1_sessions()
                                 or analysis_data.sessions(w))]
    src = request.args.get("source", "stage1")
    return jsonify(analysis_data.evolution(ids, w, bins, gap, src))


@bp.route("/api/analysis/spectrogram")
def api_analysis_spectrogram():
    sid = request.args.get("session", "")
    w = request.args.get("window", type=int) or analysis_data.DEFAULT_WINDOW
    chan = request.args.get("channel", "acc_mag")
    if chan not in analysis_data.ALL_CHANNELS:
        return jsonify({"error": "unknown channel"}), 400
    try:
        sess = analysis_data.load(sid, w, request.args.get("source", "stage1"))
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 404
    t = sess["t_ms"]
    t0 = request.args.get("t0", type=int) or int(t[0])
    t1 = request.args.get("t1", type=int) or int(t[-1])
    lo, hi = np.searchsorted(t, [t0, t1])
    y = analysis_data.derive(sess, chan)[int(lo):int(hi)]
    fmax = request.args.get("fmax", type=float) or 10.0
    nper = min(512, max(32, request.args.get("nperseg", type=int) or 128))
    spec = analysis_data.spectrogram(y, analysis_data.FS, nper, fmax=fmax)
    spec.update({"channel": chan, "t0": int(t0)})
    return jsonify(spec)


@bp.route("/api/analysis/spectrogram-grid")
def api_analysis_spectrogram_grid():
    """All foods' spectrograms for one session+channel, shared scales."""
    sid = request.args.get("session", "")
    w = request.args.get("window", type=int) or analysis_data.DEFAULT_WINDOW
    chan = request.args.get("channel", "acc_mag")
    if chan not in analysis_data.ALL_CHANNELS:
        return jsonify({"error": "unknown channel"}), 400
    secs = min(600, max(20, request.args.get("seconds", type=int) or 120))
    fmax = request.args.get("fmax", type=float) or 10.0
    nper = min(512, max(32, request.args.get("nperseg", type=int) or 128))
    try:
        return jsonify(analysis_data.spectrogram_grid(
            sid, chan, w, secs, nper, fmax, request.args.get("source", "stage1")))
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 404


@bp.route("/api/analysis/spectrogram-matrix")
def api_analysis_spectrogram_matrix():
    """Every participant x food x ear-side spectrogram, one shared scale."""
    chan = request.args.get("channel", "acc_mag")
    if chan not in analysis_data.ALL_CHANNELS:
        return jsonify({"error": "unknown channel"}), 400
    return jsonify(analysis_data.spectrogram_matrix(
        chan,
        seconds=min(300, max(20, request.args.get("seconds", type=int) or 60)),
        nperseg=min(512, max(32, request.args.get("nperseg", type=int) or 128)),
        fmax=request.args.get("fmax", type=float) or 10.0,
        frames=min(120, max(8, request.args.get("frames", type=int) or 32))))


@bp.route("/api/analysis/spectrogram-stack")
def api_analysis_spectrogram_stack():
    """Participants stacked into one composite per food (image-stacking style)."""
    chan = request.args.get("channel", "acc_mag")
    if chan not in analysis_data.ALL_CHANNELS:
        return jsonify({"error": "unknown channel"}), 400
    return jsonify(analysis_data.spectrogram_stack(
        chan,
        method=request.args.get("method", "median"),
        seconds=min(300, max(20, request.args.get("seconds", type=int) or 60)),
        nperseg=min(512, max(32, request.args.get("nperseg", type=int) or 128)),
        fmax=request.args.get("fmax", type=float) or 10.0,
        frames=min(120, max(8, request.args.get("frames", type=int) or 32)),
        side=request.args.get("side", "both")))


@bp.route("/api/analysis/chew-average")
def api_analysis_chew_average():
    sid = request.args.get("session", "")
    w = request.args.get("window", type=int) or analysis_data.DEFAULT_WINDOW
    try:
        sess = analysis_data.load(sid, w, request.args.get("source", "stage1"))
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 404
    chan = (request.args.get("channel", "jerk_mag") or "jerk_mag").strip()

    if chan in {"all", "*"}:
        channels = list(analysis_data.ALL_CHANNELS)
        out = {
            c: {food: analysis_data.chew_triggered_average(sess, c, food=food)
                for food in analysis_data.FOODS}
            for c in channels
        }
        return jsonify({"mode": "all", "channels": channels, "session": sid, "by_channel": out})

    if chan not in analysis_data.ALL_CHANNELS:
        return jsonify({"error": "unknown channel"}), 400

    out = {food: analysis_data.chew_triggered_average(sess, chan, food=food)
           for food in analysis_data.FOODS}
    return jsonify({"mode": "single", "channel": chan, "session": sid, "by_food": out})




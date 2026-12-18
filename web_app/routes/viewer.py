"""/signal-viewer — the participant x device signal viewer, and its JSON.

Page and API live together here because they are one tool: every query
parameter below is a control on the page, and splitting them across two files
means a new knob is edited in two places.

The API is deliberately thin. viewer_data owns the DSP and every clamp that
protects it; these handlers only turn query strings into arguments, and answer
404 for an unknown session rather than 500.

Two data layers sit behind one API. The 50 Hz earring channels come from
viewer_data; the `audio` channel -- the 48 kHz contact microphone -- comes from
viewer_audio, which places each wav on the session clock from the stage-2
record. The SPLIT HAPPENS HERE, in `_split` below, and nowhere else: the page
asks for a mixed list of channels and gets one response in the order it asked,
so a panel does not have to know which module drew it.
"""
from __future__ import annotations

import csv
import io

from flask import Blueprint, Response, jsonify, render_template, request

import viewer_audio as A
import viewer_data as V
from core import gz

bp = Blueprint("viewer", __name__)


@bp.route("/signal-viewer")
def signal_viewer_page():
    """Signal viewer: any session's channels as 1-D traces and 2-D spectrograms."""
    return render_template(
        "signal_viewer.html",
        groups=V.channel_groups() + A.channel_groups(),
        defaults=V.DEFAULT_CHANNELS,
        audio_npersegs=A.NPERSEG_CHOICES,
        audio_max_clip_s=A.MAX_CLIP_S,
        scales=V.SCALES,
        windows=V.WINDOWS,
        detrends=V.DETRENDS,
        npersegs=V.NPERSEG_CHOICES,
        fs=V.FS,
        nyquist=V.NYQUIST,
    )


@bp.route("/api/viewer/sessions")
def api_sessions():
    return jsonify({"fs": V.FS, "nyquist": V.NYQUIST,
                    "sessions": V.sessions(),
                    "channels": V.channel_groups() + A.channel_groups(),
                    "defaults": V.DEFAULT_CHANNELS})


@bp.route("/api/viewer/session")
def api_session():
    try:
        return gz(V.summary(request.args.get("session", "")))
    except (KeyError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 404


def _channels() -> list[str]:
    req = [c for c in (request.args.get("channels", "") or "").split(",") if c]
    keep = [c for c in req if c in V.CHANNELS or c in A.CHANNELS]
    return keep or list(V.DEFAULT_CHANNELS)


def _split(chans: list[str]) -> tuple[list[str], list[str]]:
    """(sensor channels, audio channels), each in the order they were asked for."""
    return ([c for c in chans if c in V.CHANNELS],
            [c for c in chans if c in A.CHANNELS])


def _range(sess_id: str) -> tuple[int, int]:
    """[t0, t1] in absolute ms, defaulting to the whole session.

    Both ends are clamped into the session and ordered, so a hand-edited URL
    cannot ask for a backwards or out-of-range window.
    """
    s = V.load(sess_id)
    lo, hi = int(s["t_ms"][0]), int(s["t_ms"][-1])
    t0 = request.args.get("t0", type=int)
    t1 = request.args.get("t1", type=int)
    t0 = lo if t0 is None else max(lo, min(hi, t0))
    t1 = hi if t1 is None else max(lo, min(hi, t1))
    if t1 < t0:
        t0, t1 = t1, t0
    return t0, max(t1, t0 + 20)


@bp.route("/api/viewer/series")
def api_series():
    sid = request.args.get("session", "")
    try:
        t0, t1 = _range(sid)
        # 20k, not 8k: min/max decimation wants two points per DEVICE pixel, and a
        # wide panel on a 2x display is ~3,000 device pixels of plot.
        maxp = min(20000, max(200, request.args.get("max_points", type=int) or 3000))
        chans = _channels()
        sensor, audio = _split(chans)
        out = (V.series(sid, sensor, t0, t1, maxp) if sensor else
               {"session": sid, "fs": V.FS, "t0": t0, "t1": t1, "n_samples": 0,
                "series": []})
        for ch in audio:
            out["series"].append(A.waveform(sid, t0, t1, maxp))
        # Back into the order the page asked for, so panels do not reshuffle
        # depending on which layer answered.
        order = {c: i for i, c in enumerate(chans)}
        out["series"].sort(key=lambda d: order.get(d["channel"], 0))
        return gz(out)
    except (KeyError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 404


@bp.route("/api/viewer/spectrogram")
def api_spectrogram():
    sid = request.args.get("session", "")
    chan = request.args.get("channel", "acc_x")
    try:
        t0, t1 = _range(sid)
        ov = request.args.get("overlap", type=float)
        if chan in A.CHANNELS:
            # fmax is NOT defaulted to V.NYQUIST here: the audio axis runs to
            # 24 kHz, and silently capping it at 25 Hz would draw a correct-
            # looking panel of the bottom thousandth of the band.
            return gz(A.spectrogram(
                sid, t0, t1,
                nperseg=request.args.get("nperseg", type=int),
                overlap=None if ov is None else min(0.98, max(0.0, ov)),
                hop=request.args.get("hop", type=int),
                nfft_mult=request.args.get("nfft_mult", type=int) or 1,
                window=request.args.get("window", "hann"),
                detrend=request.args.get("detrend", "mean"),
                scale=request.args.get("scale", "linear"),
                fmin=request.args.get("fmin", type=float) or 0.0,
                fmax=request.args.get("fmax", type=float),
                bands=request.args.get("bands", type=int) or 256,
                max_cols=request.args.get("max_cols", type=int) or 1800,
                overlays=request.args.get("overlays", "1") != "0",
            ))
        return gz(V.spectrogram(
            sid, chan, t0, t1,
            nperseg=request.args.get("nperseg", type=int),
            overlap=None if ov is None else min(0.98, max(0.0, ov)),
            hop=request.args.get("hop", type=int),
            nfft_mult=request.args.get("nfft_mult", type=int) or 1,
            window=request.args.get("window", "hann"),
            detrend=request.args.get("detrend", "mean"),
            scale=request.args.get("scale", "linear"),
            fmin=request.args.get("fmin", type=float) or 0.0,
            fmax=(request.args.get("fmax", type=float) or V.NYQUIST),
            bands=request.args.get("bands", type=int) or 256,
            max_cols=request.args.get("max_cols", type=int) or 1800,
            # clamped inside viewer_data against MAX_BANDS / MAX_COLS / CELL_BUDGET
            overlays=request.args.get("overlays", "1") != "0",
        ))
    except (KeyError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 404


@bp.route("/api/viewer/audio")
def api_audio():
    """What contact-mic audio exists for a session, and how it was placed."""
    try:
        return jsonify(A.clips(request.args.get("session", "")))
    except (KeyError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 404


@bp.route("/api/viewer/audio.wav")
def api_audio_wav():
    """The visible range as one wav, for playback.

    Silence stands in wherever no clip covers the range, so the file's timeline
    is the page's timeline and a playhead drawn from currentTime stays true.
    `X-Audio-Covered-Ms` says how much of it is real recording.
    """
    sid = request.args.get("session", "")
    try:
        t0, t1 = _range(sid)
        data, meta = A.clip_wav(sid, t0, t1)
    except (KeyError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 404
    name = f"{sid}_{int(meta['t0'])}_{int(meta['t1'])}.wav"
    return Response(data, mimetype="audio/wav", headers={
        "Content-Disposition": f'inline; filename="{name}"',
        "X-Audio-T0": str(meta["t0"]),
        "X-Audio-T1": str(meta["t1"]),
        "X-Audio-Fs": str(meta["fs"]),
        "X-Audio-Covered-Ms": str(round(meta["covered"] * 1000.0 / meta["fs"])),
        "X-Audio-Truncated": "1" if meta["truncated"] else "0",
    })


@bp.route("/api/viewer/export.csv")
def api_export_csv():
    """The visible range as raw, undecimated samples."""
    sid = request.args.get("session", "")
    try:
        t0, t1 = _range(sid)
        # Sensor channels only. One second of audio is 48,000 rows against the
        # grid's 50, so putting it in this file would bury the columns the export
        # exists for -- ⤓ WAV is the audio export.
        chans = _split(_channels())[0]
        if not chans:
            return jsonify({"error": "no sensor channels selected — the CSV export "
                                     "covers the 50 Hz channels; use ⤓ WAV for audio"}), 400
        buf = io.StringIO()
        w = csv.writer(buf)
        for row in V.export_rows(sid, chans, t0, t1):
            w.writerow(row)
    except (KeyError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 404
    name = f"{sid}_{t0}_{t1}.csv"
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})

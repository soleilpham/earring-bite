"""JSON behind the two tap-alignment tools, plus their shared readers.

These are the only routes that touch raw study data (data/Study_data_P#/*.wav)
and stage-1 output (processed_outputs/.../stage_1). Both roots come from
core.C, which resolves them against REPO_ROOT -- see core.py for why that is
not the same directory as this app's own parent.
"""
from __future__ import annotations
import json
import os
import re as _re

import numpy as np
import pandas as pd

from flask import Blueprint, abort, jsonify, request, send_from_directory

from core import C, gz

# The tap solution shown by /api/taps/tap_solution must be the one the pipeline
# itself computes, not a lookalike, so import the real module. core.REPO_ROOT is
# the repo root; only CURR/web is on sys.path by default (see app.py).
import sys as _sys
from core import REPO_ROOT as _REPO_ROOT
if _REPO_ROOT not in _sys.path:
    _sys.path.append(_REPO_ROOT)
try:
    from pipeline.stage2_dataset.align import tap_refine as _tap_refine
except Exception:                                        # pragma: no cover
    _tap_refine = None

bp = Blueprint("api_taps", __name__)

# The six controlled-study foods, the same list pipeline/config.py:files.foods
# uses. Kept here rather than derived from the filesystem so that a stray or
# duplicated .wav cannot invent a seventh.
STUDY_FOODS = ("broccoli", "cabbage", "chicken", "beef", "rice", "noodle")


# THE file the pipeline reads: pipeline/config.py resolves
# `stage2.tap_annotations` to <repo>/web/tap_annotations.json, which is the
# directory ABOVE this one. Pointing at os.path.dirname(__file__) instead put it
# in routes/, so every annotation saved here was written to a file the pipeline
# never opens and every annotation already made was invisible to these pages --
# /api/taps/list returned audio_offset_s: null for all 60 existing entries.
# Keep these two in step; if this file ever moves, move the pipeline's path
# with it.
_TAP_ANN_PATH = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tap_annotations.json')
)


def _load_tap_ann() -> dict:
    if os.path.isfile(_TAP_ANN_PATH):
        with open(_TAP_ANN_PATH) as f:
            return json.load(f)
    return {}


def _save_tap_ann(data: dict) -> None:
    os.makedirs(os.path.dirname(_TAP_ANN_PATH), exist_ok=True)
    with open(_TAP_ANN_PATH, 'w') as f:
        json.dump(data, f, indent=2)


def _require(d, *keys):
    """Return `d[k] for k in keys`, or abort 400 naming what is missing.

    The four POST handlers below indexed the decoded body directly, so a client
    that omitted a field got a 500 and an HTML error page instead of a 400 and
    a reason -- a malformed request is the caller's problem, not a server fault,
    and the tools' JS needs to be able to read the message.
    """
    if not isinstance(d, dict):
        abort(400, description="body must be a JSON object")
    missing = [k for k in keys if k not in d]
    if missing:
        abort(400, description=f"missing field(s): {', '.join(missing)}")
    return [d[k] for k in keys]


# Device stems, right ear first. The taps are struck on the RIGHT earring, so
# that is the reference these tools want. Both naming conventions in the study
# data are listed, the same pair pipeline/config.py carries: Earring2_* for most
# participants and Earring_* for P4 and P7.
_DEVICE_STEMS = ('Earring2_R', 'Earring_R', 'Earring1_R',
                 'Earring2_L', 'Earring_L', 'Earring1_L')


def _find_resampled_in(out_dir: str, session_name: str) -> str | None:
    """The MEAL-family resampled file for one session, right ear preferred.

    Every candidate name is constructed rather than globbed. The old version
    listed only the Earring2_*/Earring1_* spellings and fell back to
    `glob('P#_*resampled*.txt')[0]` -- and for the two Earring_* participants
    that fallback returned `P7_Earring_R_outside_resampled_with_filter.txt`,
    the POST-SESSION file, whose rows all lie outside the meal window. It
    contains no samples in any food bout, so /api/taps/xcorr died on an empty
    array ("a cannot be empty") and P7 could not be aligned at all. Constructing
    the names makes an outside file unreachable from here by definition.
    """
    m = _re.search(r'P(\d+)', session_name)
    if not m:
        return None
    n = m.group(1)
    for stem in _DEVICE_STEMS:
        for sfx in ('_resampled.txt', '_resampled_with_filter.txt'):
            p = os.path.join(out_dir, f'P{n}_{stem}{sfx}')
            if os.path.exists(p):
                return p
    return None


def _resolve_clean_log(session_name: str, n: str) -> str | None:
    """Path of the clean activity log for one session, or None.

    Mirrors pipeline/stage0_clean/activity_log.py:resolve_log -- stage_0 before
    stage_1. These four call sites used to hard-code stage_1/, which is where
    the OLD pipeline wrote the log; stage 0 has owned it since, and the only
    reason the ten original sessions kept working is that each still carries a
    legacy copy in stage_1. Any session processed since (P13, P14) has the log
    only in stage_0, so every tap route 404'd on it with "no clean log".

    The generated log is preferred over the hand-edited one here on purpose:
    these routes want the six controlled food bouts, and the _edit copy carries
    the same twelve lines plus a post-session tail they have no use for.
    """
    for stage in ("stage_0", "stage_1"):
        path = os.path.join(C.paths.outputs, session_name, stage,
                            f"P{n}_clean_activity_log.txt")
        if os.path.isfile(path):
            return path
    return None


def _parse_clean_log_intervals(log_path: str) -> dict[str, dict]:
    """Return {food: {start_ms, end_ms}} from a clean activity log."""
    pending: dict[str, int] = {}
    out: dict[str, dict] = {}
    with open(log_path) as fh:
        for line in fh:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 3:
                continue
            try:
                ts = int(parts[0])
            except ValueError:
                continue
            try:
                action, food = parts[2].split(' ', 1)
            except ValueError:
                continue
            if action == 'start':
                pending[food] = ts
            elif action == 'end' and food in pending:
                out[food] = {'start_ms': pending.pop(food), 'end_ms': ts}
    return out


# ---------------------------------------------------------------------------
# Interactive analysis tools (not reports -- these read the dataset live)

@bp.route('/api/taps/list')
def api_taps_list():
    ann = _load_tap_ann()
    items = []
    for sess_dir in C.get_all_sessions():
        sname = os.path.basename(sess_dir)
        out_dir = os.path.join(C.paths.outputs, sname, 'stage_1')
        if not os.path.isdir(out_dir):
            continue
        if not _find_resampled_in(out_dir, sname):
            continue
        # Only the six study foods. Globbing *.wav and taking whatever follows
        # the participant number as the food name means any stray file in the
        # session directory becomes a phantom entry: P13 ships five
        # "P13_<food> copy.wav" duplicates, which showed up in the tool as five
        # extra foods ("beef copy", "rice copy", ...) that no downstream stage
        # will ever read, since the pipeline enumerates config.files.foods.
        for food in STUDY_FOODS:
            wpath = os.path.join(sess_dir, f'{_re.match(r"Study_data_(P\d+)", sname).group(1)}_{food}.wav')
            if not os.path.isfile(wpath):
                continue
            fn = os.path.basename(wpath)
            key = f'{sname}/{food}'
            a = ann.get(key, {})
            items.append({
                'session':        sname,
                'food':           food,
                'wav':            fn,
                'key':            key,
                'has_taps':       bool(a.get('tap_times_s')),
                'tap_times_s':    a.get('tap_times_s', []),
                'audio_offset_s': a.get('audio_offset_s'),
                'needs_review':   bool(a.get('needs_review', False)),
            })
    return jsonify(items)


@bp.route('/api/taps/audio_data/<session_name>/<food>')
def api_taps_audio_data(session_name, food):
    from scipy.io import wavfile as _wf
    from scipy.signal import spectrogram as _spec
    import base64 as _b64

    m = _re.search(r'P(\d+)', session_name)
    n = m.group(1) if m else ''
    wav_path = os.path.join(C.paths.data, session_name, f'P{n}_{food}.wav')
    if not os.path.isfile(wav_path):
        return jsonify({'error': 'WAV not found'}), 404

    t_start  = float(request.args.get('t_start',   0))
    window_s = float(request.args.get('window_s', 90))
    view     = request.args.get('view', 'spec')

    fs, raw = _wf.read(wav_path)
    sig = raw.mean(axis=1).astype(np.float64) if raw.ndim > 1 else raw.astype(np.float64)
    sig /= (np.max(np.abs(sig)) or 1.0)
    total_dur = len(sig) / fs

    # Full waveform (downsampled for overview)
    wf_ds  = max(1, len(sig) // 6000)
    wf_t   = (np.arange(0, len(sig), wf_ds) / fs).tolist()
    wf_y   = sig[::wf_ds].tolist()

    # Spectrogram window
    i0 = max(0, int(t_start * fs))
    i1 = min(len(sig), i0 + int(window_s * fs))
    chunk = sig[i0:i1]

    nperseg  = max(512, min(2048, len(chunk) // 8))
    noverlap = nperseg * 3 // 4
    f, t_spec, Sxx = _spec(chunk, fs=fs, nperseg=nperseg, noverlap=noverlap, window='hann')

    fmask = f <= 8000
    f_arr = f[fmask]
    f_out = f_arr.tolist()
    Sxx_f = Sxx[fmask, :]

    if view == 'bandpass':
        # Suppress energy outside 200–6000 Hz (taps live here; removes DC rumble)
        bp = (f_arr >= 200) & (f_arr <= 6000)
        Sxx_v = Sxx_f.copy(); Sxx_v[~bp, :] = 1e-10
        db = 10 * np.log10(Sxx_v + 1e-10)
    elif view == 'hipass':
        # Only 2 kHz and above — taps are broadband and strong here; chewing is mostly lower
        hp = f_arr >= 2000
        Sxx_v = Sxx_f.copy(); Sxx_v[~hp, :] = 1e-10
        db = 10 * np.log10(Sxx_v + 1e-10)
    elif view == 'flux':
        # Positive spectral flux: onset energy only (change between adjacent frames)
        flux = np.maximum(np.diff(Sxx_f, axis=1, prepend=Sxx_f[:, :1]), 0)
        db = 10 * np.log10(flux + 1e-10)
    elif view == 'delta':
        # Log-domain first-order delta (temporal derivative of log power)
        log_s = np.log10(Sxx_f + 1e-10)
        delta = np.abs(np.diff(log_s, axis=1, prepend=log_s[:, :1]))
        db = 10 * delta
    else:
        db = 10 * np.log10(Sxx_f + 1e-10)

    nt = db.shape[1]
    if nt > 1500:
        idx   = np.round(np.linspace(0, nt - 1, 1500)).astype(int)
        db    = db[:, idx]
        t_out = (t_spec[idx] + t_start).tolist()
    else:
        t_out = (t_spec + t_start).tolist()

    vmin  = float(np.percentile(db, 5))
    vmax  = float(np.percentile(db, 99.5))
    db_u8 = np.clip((db - vmin) / max(vmax - vmin, 1e-6) * 255, 0, 255).astype(np.uint8)

    return gz({
        'fs':            fs,
        'total_dur':     total_dur,
        't_start':       t_start,
        'window_dur':    (i1 - i0) / fs,
        'wf_t':          wf_t,
        'wf_y':          wf_y,
        'spec_t':        t_out,
        'spec_f':        f_out,
        'spec_n_freq':   int(db_u8.shape[0]),
        'spec_n_time':   int(db_u8.shape[1]),
        'spec_data_b64': _b64.b64encode(db_u8.tobytes()).decode(),
        'spec_vmin':     vmin,
        'spec_vmax':     vmax,
        'view':          view,
    })


@bp.route('/api/taps/sensor_data/<session_name>/<food>')
def api_taps_sensor_data(session_name, food):
    out_dir   = os.path.join(C.paths.outputs, session_name, 'stage_1')
    resampled = _find_resampled_in(out_dir, session_name)
    if not resampled:
        return jsonify({'error': 'no resampled file'}), 404

    m = _re.search(r'P(\d+)', session_name)
    n = m.group(1) if m else ''
    log_path = _resolve_clean_log(session_name, n)
    if log_path is None:
        return jsonify({'error': 'no clean log'}), 404

    intervals = _parse_clean_log_intervals(log_path)
    if food not in intervals:
        return jsonify({'error': f'{food} not in log'}), 404

    start_ms, end_ms = intervals[food]['start_ms'], intervals[food]['end_ms']
    max_pts = int(request.args.get('max_pts', 4000))

    cols   = ['unix_ms', 'ppg_ir', 'ppg_green', 'acc_x', 'acc_y', 'acc_z']
    dtypes = {'unix_ms': np.int64, **{c: np.float64 for c in cols[1:]}}
    df = pd.read_csv(resampled, usecols=cols, dtype=dtypes)
    df = df[(df.unix_ms >= start_ms) & (df.unix_ms <= end_ms)].reset_index(drop=True)
    ds = max(1, len(df) // max_pts)
    df = df.iloc[::ds].reset_index(drop=True)

    t       = ((df.unix_ms - start_ms) / 1000).tolist()
    acc_mag = np.sqrt(df.acc_x**2 + df.acc_y**2 + df.acc_z**2).tolist()

    lag_s = None
    sensor_tap_times_s = None
    sp = os.path.join(out_dir, 'sync_anchors.json')
    if os.path.isfile(sp):
        with open(sp) as fh:
            for ph in json.load(fh).get('phases', []):
                if ph.get('food') == food:
                    lag_s = ph.get('lag_s')
                    sensor_tap_times_s = ph.get('sensor_tap_times_s')
                    break

    return gz({
        'food_start_ms':      start_ms,
        'food_end_ms':        end_ms,
        'lag_s':              lag_s,
        'sensor_tap_times_s': sensor_tap_times_s,
        't':                  t,
        'acc_mag':            acc_mag,
        'ppg_ir':             df.ppg_ir.tolist(),
        'ppg_green':          df.ppg_green.tolist(),
        'acc_x':              df.acc_x.tolist(),
        'acc_y':              df.acc_y.tolist(),
        'acc_z':              df.acc_z.tolist(),
    })


@bp.route('/api/taps/auto_sync/<session_name>/<food>')
def api_auto_sync(session_name, food):
    """Run the tap-template + xcorr sync algorithm (from commit 759221e) on
    audio + resampled.txt and return the computed audio_offset_s.

    Uses the exact same signal-processing logic as the pipeline's
    align_by_rhythm / align_by_xcorr, inlined here because
    pipeline/01_clean_align can't be imported by name (digit prefix).
    """
    from scipy.io import wavfile as _wf
    from scipy.ndimage import uniform_filter1d as _ufi
    from scipy.interpolate import interp1d as _interp
    from scipy.signal import correlate as _correlate, find_peaks as _fp

    # ── constants (mirrors pipeline config) ───────────────────────────────────
    FS               = C.sensor.fs                      # 50
    ENV_WIN_MS       = C.sync.envelope_win_ms           # 20 ms
    AUDIO_SEARCH_S   = C.sync.audio_search_s            # 30 s
    PEAK_H_FRAC      = C.sync.audio_peak_height_frac    # 0.20
    PEAK_SEP_S       = C.sync.audio_peak_min_sep_s      # 0.25 s
    N_TAPS           = C.sync.n_taps                    # 3
    CLUSTER_MAX_S    = C.sync.tap_cluster_max_s         # 5 s
    GAP_MAX_S        = C.sync.tap_gap_max_s             # 2.5 s
    SMOOTH_S         = C.sync.tap_smooth_s              # 0.05 s
    SCORE_MIN        = 0.30   # lower than pipeline default (0.44); tap-template beats xcorr for most foods
    TAP_SEARCH_S     = 30.0
    AGREE_THRESH_S   = 2.0

    # ── inline DSP helpers (from pipeline/01_clean_align/sync/_dsp.py) ────────
    def audio_envelope(sig, fs_a):
        if sig.ndim > 1: sig = sig.mean(axis=1)
        sig = sig.astype(np.float64)
        sig /= (float(np.max(np.abs(sig))) or 1.0)
        win = max(1, int(ENV_WIN_MS * fs_a / 1000.0))
        return np.sqrt(_ufi(sig * sig, size=win, mode='nearest'))

    def resample_to_fs(env, fs_src, fs_dst):
        n = len(env)
        if n < 2: return np.asarray(env, dtype=np.float32)
        dur  = (n - 1) / fs_src
        n2   = max(2, int(round(dur * fs_dst)) + 1)
        t1   = np.arange(n,  dtype=np.float64) / fs_src
        t2   = np.arange(n2, dtype=np.float64) / fs_dst
        return _interp(t1, env.astype(np.float64), kind='linear',
                       bounds_error=False,
                       fill_value=(float(env[0]), float(env[-1])),
                       assume_sorted=True)(t2).astype(np.float32)

    def xcorr_lag(a_env, b_env):
        a = a_env.astype(np.float64); b = b_env.astype(np.float64)
        a = (a - a.mean()) / (a.std() + 1e-9)
        b = (b - b.mean()) / (b.std() + 1e-9)
        corr  = _correlate(a, b, mode='full')
        k_max = int(np.argmax(corr))
        return k_max - (len(b) - 1), float(corr.max())

    def channel_env(sig, fs, smooth_s, baseline_s=0.5, trough=False):
        bw  = max(1, int(baseline_s * fs))
        s   = sig.astype(np.float64)
        bl  = _ufi(s, size=bw, mode='nearest')
        ac  = np.maximum(bl - s, 0.0) if trough else np.abs(s - bl)
        pk  = float(ac.max()) or 1.0; ac /= pk
        sw  = max(1, int(smooth_s * fs))
        return _ufi(ac, size=sw, mode='nearest')

    def sensor_envs(ppg_gr, ppg_ir, acc_x, acc_y, acc_z, fs):
        mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2).astype(np.float64)
        mag -= float(np.median(mag))
        gr  = channel_env(ppg_gr, fs, SMOOTH_S, baseline_s=2.0, trough=True)
        ir  = channel_env(ppg_ir, fs, SMOOTH_S, baseline_s=2.0, trough=True)
        acc = channel_env(mag,    fs, SMOOTH_S, baseline_s=0.5, trough=False)
        return acc, (gr + ir + acc) / 3.0

    def find_audio_taps(env_full, fs_a):
        n    = min(len(env_full), int(AUDIO_SEARCH_S * fs_a))
        env  = env_full[:n]
        gmax = float(env_full.max())
        if gmax <= 0 or float(env.max()) < 0.05 * gmax:
            return None
        h    = PEAK_H_FRAC * float(env.max())
        dist = max(1, int(PEAK_SEP_S * fs_a))
        pks, _ = _fp(env, height=h, distance=dist)
        mg   = dist; pks = pks[(pks >= mg) & (pks < n - mg)]
        if len(pks) < N_TAPS: return None
        mx_span = int(CLUSTER_MAX_S * fs_a); mx_gap = int(GAP_MAX_S * fs_a)
        best = None; best_amp = -1.0
        for i in range(len(pks) - N_TAPS + 1):
            cl = pks[i:i+N_TAPS]
            if cl[-1]-cl[0] > mx_span or np.any(np.diff(cl) > mx_gap): continue
            amp = float(np.sum(env[cl]))
            if amp > best_amp: best_amp = amp; best = cl.copy()
        return (best if best is not None else pks[:N_TAPS]).astype(np.float64) / fs_a

    def tap_template_lag(sens_env, tap_s, max_lag_s=None):
        tidx = np.round(tap_s * FS).astype(np.int64)
        n    = len(sens_env)
        lo   = int(-tidx[0]); hi = int(n - 1 - tidx[-1])
        if max_lag_s is not None: hi = min(hi, int(max_lag_s * FS))
        if hi < lo: return 0, 0.0
        lags   = np.arange(lo, hi + 1, dtype=np.int64)
        scores = np.zeros(len(lags), dtype=np.float64)
        for t in tidx:
            pos = (lags + t).astype(np.int64)
            ok  = (pos >= 0) & (pos < n)
            scores[ok] += sens_env[pos[ok]].astype(np.float64)
        bi  = int(np.argmax(scores))
        mx  = float(N_TAPS) * float(sens_env.max()) if sens_env.max() > 0 else 1.0
        return int(lags[bi]), float(scores[bi]) / mx

    # ── locate files ──────────────────────────────────────────────────────────
    m = _re.search(r'P(\d+)', session_name)
    if not m:
        return jsonify({'error': 'session_name must contain P<n>'}), 400
    num = m.group(1)

    wav_path = os.path.join(C.paths.data, session_name, f'P{num}_{food}.wav')
    if not os.path.isfile(wav_path):
        return jsonify({'error': f'WAV not found: {wav_path}'}), 404

    out_dir   = os.path.join(C.paths.outputs, session_name, 'stage_1')
    resampled = _find_resampled_in(out_dir, session_name)
    if not resampled:
        return jsonify({'error': 'no resampled file'}), 404

    log_path = _resolve_clean_log(session_name, num) or ''
    if not os.path.isfile(log_path):
        return jsonify({'error': 'no clean log'}), 404

    intervals = _parse_clean_log_intervals(log_path)
    if food not in intervals:
        return jsonify({'error': f'{food} not in log'}), 404

    food_start_ms = intervals[food]['start_ms']
    food_end_ms   = intervals[food]['end_ms']
    food_dur_s    = (food_end_ms - food_start_ms) / 1000.0

    # ── load audio ────────────────────────────────────────────────────────────
    fs_a, raw = _wf.read(wav_path)
    aud_env   = audio_envelope(raw, fs_a)
    audio_dur_s = len(raw) / float(fs_a)

    # ── load sensor (first TAP_SEARCH_S of food interval) ─────────────────────
    end_search_ms = food_start_ms + int(TAP_SEARCH_S * 1000)
    cols  = ['unix_ms', 'ppg_ir', 'ppg_green', 'acc_x', 'acc_y', 'acc_z']
    dtypes = {'unix_ms': np.int64, **{c: np.float64 for c in cols[1:]}}
    df = pd.read_csv(resampled, usecols=cols, dtype=dtypes)
    df = df[(df.unix_ms >= food_start_ms) & (df.unix_ms <= end_search_ms)].reset_index(drop=True)
    if len(df) < FS:
        return jsonify({'error': 'insufficient sensor data'}), 404

    acc_env, _ = sensor_envs(
        df.ppg_green.to_numpy(np.float64), df.ppg_ir.to_numpy(np.float64),
        df.acc_x.to_numpy(np.float64), df.acc_y.to_numpy(np.float64),
        df.acc_z.to_numpy(np.float64), FS,
    )

    # ── tap-template alignment ────────────────────────────────────────────────
    dur_diff_s = food_dur_s - audio_dur_s
    max_lag_s  = max(dur_diff_s + 8.0, 5.0)
    pre_n      = min(int(TAP_SEARCH_S * FS), len(acc_env))

    audio_taps_s = find_audio_taps(aud_env, fs_a)
    tap_lag, tap_score = 0, 0.0
    if audio_taps_s is not None:
        tap_lag, tap_score = tap_template_lag(acc_env[:pre_n], audio_taps_s,
                                              max_lag_s=max_lag_s)

    # ── xcorr alignment ───────────────────────────────────────────────────────
    aud_at_fs = resample_to_fs(aud_env, float(fs_a), float(FS))
    n_xcorr   = min(pre_n, len(aud_at_fs))
    xcorr_lag_raw, xcorr_peak = xcorr_lag(acc_env[:n_xcorr], aud_at_fs[:n_xcorr])
    lo = -int(TAP_SEARCH_S / 3 * FS)
    hi = int(max_lag_s * FS)
    xcorr_lag_s = float(np.clip(xcorr_lag_raw, lo, hi)) / FS

    # ── decide ────────────────────────────────────────────────────────────────
    tap_lag_s = tap_lag / float(FS)
    diff_s    = abs(tap_lag_s - xcorr_lag_s)
    if audio_taps_s is not None and tap_score >= SCORE_MIN and diff_s < AGREE_THRESH_S:
        final_lag_s, method = tap_lag_s, 'rhythm'
    elif audio_taps_s is not None and tap_score >= SCORE_MIN:
        final_lag_s, method = tap_lag_s, 'rhythm_xcorr_disagree'
    else:
        final_lag_s, method = xcorr_lag_s, 'xcorr_fallback'

    return jsonify({
        'lag_s':           round(final_lag_s, 4),
        'method':          method,
        'tap_score':       round(tap_score, 4),
        'xcorr_peak':      round(xcorr_peak, 4),
        'audio_taps_s':    audio_taps_s.tolist() if audio_taps_s is not None else None,
        'tap_lag_s':       round(tap_lag_s, 4),
        'xcorr_lag_s':     round(xcorr_lag_s, 4),
        'audio_dur_s':     round(audio_dur_s, 2),
        'food_dur_s':      round(food_dur_s, 2),
    })


@bp.route('/audio/<session_name>/<filename>')
def serve_audio(session_name, filename):
    """Stream one session's contact-mic .wav to the <audio> element.

    get_taps.html has always pointed its player at /audio/<session>/<wav>, but
    no route ever answered it, so the element got a 404, aud.play() rejected and
    the Play button appeared dead with only a console error to say why.

    Both path components are validated rather than trusted: `session_name` must
    look exactly like a study directory and `filename` must be a bare .wav name.
    Without that, `..%2f..%2fetc%2fpasswd` walks straight out of the data root --
    Flask decodes the escapes before the view sees them, so a raw join here
    would serve any file on the machine.
    """
    if not _re.fullmatch(r'Study_data_P\d+', session_name):
        abort(404)
    if os.path.basename(filename) != filename or not filename.endswith('.wav'):
        abort(404)
    session_dir = os.path.join(C.paths.data, session_name)
    if not os.path.isfile(os.path.join(session_dir, filename)):
        abort(404)
    # conditional=True gives byte-range replies, which is what lets the player
    # seek instead of re-downloading a 30 MB wav on every scrub.
    return send_from_directory(session_dir, filename, conditional=True)


@bp.route('/api/taps/tap_solution/<session_name>/<food>')
def api_taps_tap_solution(session_name, food):
    """Solve the audio->sensor offset from the calibration taps, and show it.

    The pipeline computes this on every build and then does NOT apply it: the
    annotated offset is authoritative (config.stage2.refine_tap_offset). It is
    kept only as a cross-check, which until now lived solely in the dataset
    manifest. This endpoint surfaces it, together with the accelerometer jerk
    around every predicted tap position under BOTH the annotated and the solved
    offset, so the two can be compared by eye rather than by number alone.
    """
    if _tap_refine is None:
        return jsonify({'error': 'pipeline.tap_refine not importable'}), 500

    ann = _load_tap_ann().get(f'{session_name}/{food}') or {}
    taps = sorted(ann.get('tap_times_s') or [])
    seed = ann.get('audio_offset_s')
    if not taps or seed is None:
        return jsonify({'error': 'no annotation for this entry'}), 404

    out_dir = os.path.join(C.paths.outputs, session_name, 'stage_1')
    resampled = _find_resampled_in(out_dir, session_name)
    if not resampled:
        return jsonify({'error': 'no resampled file'}), 404
    m = _re.search(r'P(\d+)', session_name)
    log_path = _resolve_clean_log(session_name, m.group(1)) if m else None
    if not log_path:
        return jsonify({'error': 'no clean log'}), 404
    intervals = _parse_clean_log_intervals(log_path)
    if food not in intervals:
        return jsonify({'error': f'{food} not in log'}), 404
    start_ms = intervals[food]['start_ms']

    cols = ['unix_ms', 'acc_x', 'acc_y', 'acc_z']
    df = pd.read_csv(resampled, usecols=cols,
                     dtype={'unix_ms': np.int64,
                            **{c: np.float64 for c in cols[1:]}})
    # the refiner searches +-30 s around the seed; keep a little more than that
    lo = start_ms + (min(taps) + float(seed) - 40.0) * 1000.0
    hi = start_ms + (max(taps) + float(seed) + 40.0) * 1000.0
    df = df[(df.unix_ms >= lo) & (df.unix_ms <= hi)].reset_index(drop=True)
    if len(df) < 50:
        return jsonify({'error': 'not enough sensor data around the taps'}), 404

    t = df.unix_ms.to_numpy(np.float64)
    ax, ay, az = (df[c].to_numpy(np.float64) for c in ('acc_x', 'acc_y', 'acc_z'))
    solved, resid_ms, n_taps, snr = _tap_refine.refine_offset_s(
        t, ax, ay, az, start_ms, taps, float(seed))

    mag = np.sqrt(ax**2 + ay**2 + az**2)
    jerk = np.abs(np.diff(mag, prepend=mag[0]))
    bg = float(np.median(jerk))

    def window(centre_ms, half_ms=400.0):
        w = np.where(np.abs(t - centre_ms) <= half_ms)[0]
        if not w.size:
            return {'dt_ms': [], 'jerk': []}
        return {'dt_ms': np.round(t[w] - centre_ms, 1).tolist(),
                'jerk':  np.round(jerk[w], 4).tolist()}

    def positions(off):
        return [start_ms + (tp + off) * 1000.0 for tp in taps]

    return gz({
        'food_start_ms':   int(start_ms),
        'tap_times_s':     taps,
        'annotated_s':     round(float(seed), 4),
        'solved_s':        None if solved is None else round(float(solved), 4),
        'delta_ms':        None if solved is None else round((solved - float(seed)) * 1000, 1),
        'residual_ms':     None if resid_ms is None else round(float(resid_ms), 1),
        'tap_snr':         None if snr is None else round(float(snr), 1),
        'n_taps':          int(n_taps or 0),
        'snr_gate':        _tap_refine.MIN_TAP_SNR,
        'background_jerk': round(bg, 5),
        # jerk around each predicted tap, under each offset
        'annotated_windows': [window(c) for c in positions(float(seed))],
        'solved_windows':    ([] if solved is None
                              else [window(c) for c in positions(float(solved))]),
    })


@bp.route('/api/taps/save', methods=['POST'])
def api_taps_save():
    d   = request.get_json(force=True, silent=True)
    session, food = _require(d, 'session', 'food')
    key = f"{session}/{food}"
    ann = _load_tap_ann()
    ann.setdefault(key, {}).update({
        'session':     d['session'],
        'food':        d['food'],
        'tap_times_s': sorted(d.get('tap_times_s', [])),
    })
    _save_tap_ann(ann)
    return jsonify({'ok': True, 'key': key})


@bp.route('/api/taps/save_offset', methods=['POST'])
def api_taps_save_offset():
    d   = request.get_json(force=True, silent=True)
    session, food = _require(d, 'session', 'food')
    key = f"{session}/{food}"
    ann = _load_tap_ann()
    entry = ann.setdefault(key, {})
    entry.update({'session': session, 'food': food,
                  'audio_offset_s': float(d.get('audio_offset_s', 0))})
    _save_tap_ann(ann)
    return jsonify({'ok': True})


@bp.route('/api/taps/mark_review', methods=['POST'])
def api_taps_mark_review():
    d   = request.get_json(force=True, silent=True)
    session, food = _require(d, 'session', 'food')
    key = f"{session}/{food}"
    ann = _load_tap_ann()
    entry = ann.setdefault(key, {})
    entry.update({'session': session, 'food': food,
                  'needs_review': bool(d.get('needs_review', True))})
    _save_tap_ann(ann)
    return jsonify({'ok': True, 'needs_review': entry['needs_review']})


# ─────────────────────────────────────────────────────────────────────────────
# v2 API: new pipeline (stage_1 resampled.txt)
# ─────────────────────────────────────────────────────────────────────────────


@bp.route('/api/taps/audio_analysis/<session_name>/<food>')
def api_taps_audio_analysis(session_name, food):
    """Multi-view audio analysis with configurable processing chain.

    Processing order: HP filter → LP filter → peaking EQ → noise gate → transient shaper.
    Returns amplitude waveform, spectrogram, chromagram, and cepstrogram for the chunk.
    """
    from scipy.io import wavfile as _wf
    from scipy.signal import (spectrogram as _spec, butter as _butter,
                               sosfilt as _sosfilt, lfilter as _lfilter)
    from scipy.ndimage import uniform_filter1d as _ufi, maximum_filter1d as _mfi
    import base64 as _b64

    m = _re.search(r'P(\d+)', session_name)
    n = m.group(1) if m else ''
    wav_path = os.path.join(C.paths.data, session_name, f'P{n}_{food}.wav')
    if not os.path.isfile(wav_path):
        return jsonify({'error': 'WAV not found'}), 404

    t_start    = float(request.args.get('t_start',   0))
    window_s   = float(request.args.get('window_s', 30))
    hp_freq    = float(request.args.get('hp_freq',   0))
    lp_freq    = float(request.args.get('lp_freq',   0))
    eq_center  = float(request.args.get('eq_center', 0))
    eq_q       = max(0.1, float(request.args.get('eq_q', 1.0)))
    eq_gain_db = float(request.args.get('eq_gain_db', 0))
    ng_db      = float(request.args.get('ng_db', -80))
    ng_rel_ms  = float(request.args.get('ng_rel_ms', 50))
    ts_atk     = float(request.args.get('ts_attack',  0))
    ts_sus     = float(request.args.get('ts_sustain', 0))

    fs, raw = _wf.read(wav_path)
    sig_full = (raw.mean(axis=1) if raw.ndim > 1 else raw).astype(np.float64)
    sig_full /= (np.max(np.abs(sig_full)) or 1.0)
    total_dur = len(sig_full) / fs

    wf_ds = max(1, len(sig_full) // 6000)
    wf_t  = (np.arange(0, len(sig_full), wf_ds) / fs).tolist()
    wf_y  = sig_full[::wf_ds].tolist()

    i0    = max(0, int(t_start * fs))
    i1    = min(len(sig_full), i0 + int(window_s * fs))
    chunk = sig_full[i0:i1].copy()
    nyq   = fs / 2.0

    # ── Processing chain (applied in order) ───────────────────────────────────

    if 0 < hp_freq < nyq:
        sos   = _butter(4, hp_freq / nyq, btype='high', output='sos')
        chunk = _sosfilt(sos, chunk)

    if 0 < lp_freq < nyq:
        sos   = _butter(4, lp_freq / nyq, btype='low', output='sos')
        chunk = _sosfilt(sos, chunk)

    if 0 < eq_center < nyq and abs(eq_gain_db) > 0.1:
        w0    = 2 * np.pi * eq_center / fs
        alpha = np.sin(w0) / (2 * eq_q)
        A     = 10 ** (eq_gain_db / 40)
        b0 = 1 + alpha * A; b1 = -2 * np.cos(w0); b2 = 1 - alpha * A
        a0 = 1 + alpha / A; a1 = -2 * np.cos(w0); a2 = 1 - alpha / A
        chunk = _lfilter([b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0], chunk)

    if ng_db > -80:
        thr   = 10 ** (ng_db / 20)
        win   = max(1, int(0.005 * fs))
        env   = np.sqrt(_ufi(chunk ** 2, size=win, mode='nearest'))
        gate  = _mfi((env >= thr).astype(np.float64),
                     size=max(1, int(ng_rel_ms * fs / 1000)))
        chunk = chunk * gate

    if ts_atk > 0 or ts_sus > 0:
        fast  = _ufi(np.abs(chunk), size=max(1, int(0.001 * fs)))
        slow  = _ufi(np.abs(chunk), size=max(1, int(0.080 * fs)))
        gain  = np.ones(len(chunk))
        atk   = fast > slow + 1e-10
        if ts_atk > 0: gain[ atk] *= (1 + ts_atk)
        if ts_sus > 0: gain[~atk] *= max(0.0, 1 - ts_sus)
        chunk = chunk * gain

    peak = float(np.max(np.abs(chunk)))
    if peak > 0:
        chunk = chunk / peak

    # ── Analysis views ────────────────────────────────────────────────────────

    amp_ds = max(1, len(chunk) // 4000)
    amp_t  = (t_start + np.arange(0, len(chunk), amp_ds) / fs).tolist()
    amp_y  = chunk[::amp_ds].tolist()

    nperseg  = max(512, min(2048, len(chunk) // 8))
    noverlap = nperseg * 3 // 4
    f, t_sp, Sxx = _spec(chunk, fs=fs, nperseg=nperseg, noverlap=noverlap, window='hann')

    EPS   = 1e-10
    fmask = f <= 8000
    f_arr = f[fmask]
    S     = Sxx[fmask, :]

    def norm_u8(arr):
        vmin = float(np.percentile(arr, 5))
        vmax = float(np.percentile(arr, 99.5))
        u8   = np.clip((arr - vmin) / max(vmax - vmin, EPS) * 255, 0, 255).astype(np.uint8)
        return u8, vmin, vmax

    def ds_t(arr2d, ts, mx=1500):
        if arr2d.shape[1] <= mx:
            return arr2d, (ts + t_start).tolist()
        idx = np.round(np.linspace(0, arr2d.shape[1] - 1, mx)).astype(int)
        return arr2d[:, idx], (ts[idx] + t_start).tolist()

    # Spectrogram
    db_ds, t_s          = ds_t(10 * np.log10(S + EPS), t_sp)
    spec_u8, sv0, sv1   = norm_u8(db_ds)

    # Chromagram (12 pitch classes, A=440 Hz reference)
    chroma = np.zeros((12, S.shape[1]))
    pos    = f_arr > 0
    f_pos  = f_arr[pos]; S_pos = S[pos, :]
    pc     = (np.round(12 * np.log2(f_pos / 440.0)).astype(int)) % 12
    for c in range(12):
        mk = pc == c
        if mk.any(): chroma[c, :] = S_pos[mk, :].sum(axis=0)
    ch_ds, t_ch         = ds_t(10 * np.log10(chroma + EPS), t_sp)
    chroma_u8, cv0, cv1 = norm_u8(ch_ds)

    # Cepstrogram (real cepstrum — IFFT of log power)
    cepst_raw          = np.abs(np.fft.irfft(np.log(S + EPS), axis=0))
    nb                 = min(64, cepst_raw.shape[0])
    cepst_ds, t_c      = ds_t(cepst_raw[:nb, :], t_sp)
    cepst_u8, pv0, pv1 = norm_u8(cepst_ds)
    quef_ms            = (np.arange(nb) / fs * 1000).tolist()

    return gz({
        'fs': fs, 'total_dur': total_dur, 't_start': t_start,
        'window_dur': (i1 - i0) / fs,
        'wf_t': wf_t, 'wf_y': wf_y,
        'amp_t': amp_t, 'amp_y': amp_y,
        'spec_f':        f_arr.tolist(), 'spec_t': t_s,
        'spec_n_freq':   int(spec_u8.shape[0]),
        'spec_n_time':   int(spec_u8.shape[1]),
        'spec_data_b64': _b64.b64encode(spec_u8.tobytes()).decode(),
        'spec_vmin': sv0, 'spec_vmax': sv1,
        'chroma_t':        t_ch, 'chroma_n_pc': 12,
        'chroma_n_time':   int(chroma_u8.shape[1]),
        'chroma_data_b64': _b64.b64encode(chroma_u8.tobytes()).decode(),
        'chroma_vmin': cv0, 'chroma_vmax': cv1,
        'cepst_t':         t_c, 'cepst_n_bins': nb,
        'cepst_n_time':    int(cepst_u8.shape[1]),
        'cepst_quefrency': quef_ms,
        'cepst_data_b64':  _b64.b64encode(cepst_u8.tobytes()).decode(),
        'cepst_vmin': pv0, 'cepst_vmax': pv1,
    })


@bp.route('/api/taps/save_file', methods=['POST'])
def api_taps_save_file():
    """Write per-food tap JSON to processed_outputs/<session>/ and update central file."""
    d    = request.get_json(force=True, silent=True)
    sname, food = _require(d, 'session', 'food')
    taps  = sorted(d.get('tap_times_s', []))
    m     = _re.search(r'P(\d+)', sname)
    n     = m.group(1) if m else '0'
    out_dir  = os.path.join(C.paths.outputs, sname)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'P{n}_{food}_taps.json')
    with open(out_path, 'w') as f:
        json.dump({'session': sname, 'food': food, 'tap_times_s': taps}, f, indent=2)
    key = f'{sname}/{food}'
    ann = _load_tap_ann()
    ann.setdefault(key, {}).update({'session': sname, 'food': food, 'tap_times_s': taps})
    _save_tap_ann(ann)
    return jsonify({'ok': True, 'path': out_path, 'n_taps': len(taps)})


@bp.route('/api/taps/xcorr/<session_name>/<food>')
def api_taps_xcorr(session_name, food):
    """Sliding-window normalised cross-correlation: audio RMS envelope vs. each sensor channel."""
    from scipy.io import wavfile as _wf2
    from scipy.signal import correlate as _xcfn, correlation_lags as _lagfn

    m = _re.search(r'P(\d+)', session_name)
    n = m.group(1) if m else ''
    wav_path = os.path.join(C.paths.data, session_name, f'P{n}_{food}.wav')
    if not os.path.isfile(wav_path):
        return jsonify({'error': 'no wav'}), 404

    fs, raw = _wf2.read(wav_path)
    sig = raw.mean(axis=1).astype(np.float64) if raw.ndim > 1 else raw.astype(np.float64)
    sig /= (np.abs(sig).max() or 1.0)

    # RMS envelope resampled to sensor rate (50 Hz)
    FS_S = 50
    hop  = max(1, int(fs / FS_S))
    n_fr = len(sig) // hop
    env  = np.array([np.sqrt(np.mean(sig[i*hop:(i+1)*hop]**2)) for i in range(n_fr)], dtype=np.float64)

    # Load sensor food window
    out_dir   = os.path.join(C.paths.outputs, session_name, 'stage_1')
    resampled = _find_resampled_in(out_dir, session_name)
    if not resampled:
        return jsonify({'error': 'no resampled'}), 404
    mn = _re.search(r'P(\d+)', session_name)
    log_path = (_resolve_clean_log(session_name, mn.group(1)) or '') if mn else ''
    if not os.path.isfile(log_path):
        return jsonify({'error': 'no log'}), 404
    intervals = _parse_clean_log_intervals(log_path)
    if food not in intervals:
        return jsonify({'error': 'food not in log'}), 404

    s_ms, e_ms = intervals[food]['start_ms'], intervals[food]['end_ms']
    cols = ['unix_ms', 'ppg_ir', 'ppg_green', 'acc_x', 'acc_y', 'acc_z']
    df = pd.read_csv(resampled, usecols=cols, dtype={c: np.float64 if c != 'unix_ms' else np.int64 for c in cols})
    df = df[(df.unix_ms >= s_ms) & (df.unix_ms <= e_ms)].reset_index(drop=True)
    df['acc_mag'] = np.sqrt(df.acc_x**2 + df.acc_y**2 + df.acc_z**2)

    # Optional LOCAL search. With no arguments this returns the global argmax,
    # which is the right answer when there is no prior. Once an approximate
    # offset exists, the global peak is the wrong thing to trust: the audio
    # envelope and a chewing accelerometer are both quasi-periodic, so the
    # correlation has many near-equal peaks and the tallest can sit seconds away
    # from the truth. Given center_s/search_s the peak is taken only within
    # center +- search, which is what the /get-tap-data refine button uses.
    center_s = request.args.get('center_s')
    search_s = float(request.args.get('search_s', 0) or 0)
    center_s = float(center_s) if center_s not in (None, '') else None

    results = {}
    a = env - env.mean(); a_std = a.std() + 1e-10
    for ch in ('acc_x', 'acc_y', 'acc_z', 'acc_mag', 'ppg_ir', 'ppg_green'):
        if ch not in df.columns:
            continue
        s = df[ch].to_numpy(np.float64).copy(); s -= s.mean(); s_std = s.std() + 1e-10
        xc   = _xcfn(s, a, mode='full') / (s_std * a_std * min(len(s), len(a)))
        lags = _lagfn(len(s), len(a), mode='full') / FS_S
        if center_s is not None and search_s > 0:
            win = np.where(np.abs(lags - center_s) <= search_s)[0]
            bi  = int(win[np.argmax(xc[win])]) if win.size else int(np.argmax(xc))
        else:
            bi = int(np.argmax(xc))
        ds   = max(1, len(xc) // 800)
        results[ch] = {
            'best_lag_s':  round(float(lags[bi]), 3),
            'best_corr':   round(float(xc[bi]),   4),
            'local':       bool(center_s is not None and search_s > 0),
            'curve_t':     lags[::ds].tolist(),
            'curve_y':     xc[::ds].tolist(),
        }
    return gz(results)


@bp.route('/api/taps/tap_align/<session_name>/<food>')
def api_taps_tap_align(session_name, food):
    """Tap-segment alignment: correlate audio windows around stored taps with sensor channels."""
    from scipy.io import wavfile as _wf3
    from scipy.signal import correlate as _xcfn2, correlation_lags as _lagfn2

    ann  = _load_tap_ann()
    key  = f'{session_name}/{food}'
    taps = ann.get(key, {}).get('tap_times_s', [])
    if not taps:
        return jsonify({'error': 'no taps annotated'}), 404

    m = _re.search(r'P(\d+)', session_name)
    n = m.group(1) if m else ''
    wav_path = os.path.join(C.paths.data, session_name, f'P{n}_{food}.wav')
    if not os.path.isfile(wav_path):
        return jsonify({'error': 'no wav'}), 404

    fs, raw = _wf3.read(wav_path)
    sig = raw.mean(axis=1).astype(np.float64) if raw.ndim > 1 else raw.astype(np.float64)
    sig /= (np.abs(sig).max() or 1.0)

    FS_S = 50
    hop  = max(1, int(fs / FS_S))
    n_fr = len(sig) // hop
    env  = np.array([np.sqrt(np.mean(sig[i*hop:(i+1)*hop]**2)) for i in range(n_fr)], dtype=np.float64)

    # Build tap-segment signal: only ±600 ms windows around each tap
    WIN = int(0.6 * FS_S)
    tap_sig = np.zeros(n_fr, dtype=np.float64)
    for t in taps:
        ci = int(t * FS_S)
        lo, hi = max(0, ci - WIN), min(n_fr, ci + WIN)
        tap_sig[lo:hi] = env[lo:hi]

    # Also build a rhythm signal: Gaussian pulses at each tap time (for inter-tap spacing)
    rhythm = np.zeros(n_fr, dtype=np.float64)
    g_std  = int(0.1 * FS_S)  # 100 ms Gaussian
    xs     = np.arange(-g_std*3, g_std*3+1)
    gauss  = np.exp(-0.5*(xs/g_std)**2)
    for t in taps:
        ci = int(t * FS_S)
        lo_g, hi_g = max(0, ci - g_std*3), min(n_fr, ci + g_std*3 + 1)
        g_off = max(0, g_std * 3 - ci)   # skip left-clipped Gaussian samples
        rhythm[lo_g:hi_g] += gauss[g_off:g_off + (hi_g - lo_g)]

    # Load sensor
    out_dir   = os.path.join(C.paths.outputs, session_name, 'stage_1')
    resampled = _find_resampled_in(out_dir, session_name)
    if not resampled:
        return jsonify({'error': 'no resampled'}), 404
    log_path = _resolve_clean_log(session_name, n) or ''
    if not os.path.isfile(log_path):
        return jsonify({'error': 'no log'}), 404
    intervals = _parse_clean_log_intervals(log_path)
    if food not in intervals:
        return jsonify({'error': 'food not in log'}), 404

    s_ms, e_ms = intervals[food]['start_ms'], intervals[food]['end_ms']
    cols = ['unix_ms', 'ppg_ir', 'ppg_green', 'acc_x', 'acc_y', 'acc_z']
    df = pd.read_csv(resampled, usecols=cols, dtype={c: np.float64 if c != 'unix_ms' else np.int64 for c in cols})
    df = df[(df.unix_ms >= s_ms) & (df.unix_ms <= e_ms)].reset_index(drop=True)
    df['acc_mag'] = np.sqrt(df.acc_x**2 + df.acc_y**2 + df.acc_z**2)

    results = {'tap_segment': {}, 'tap_rhythm': {}}
    for sig_name, a_raw in (('tap_segment', tap_sig), ('tap_rhythm', rhythm)):
        a = a_raw - a_raw.mean(); a_std = a.std() + 1e-10
        for ch in ('acc_x', 'acc_y', 'acc_z', 'acc_mag', 'ppg_ir', 'ppg_green'):
            if ch not in df.columns:
                continue
            s = df[ch].to_numpy(np.float64).copy(); s -= s.mean(); s_std = s.std() + 1e-10
            xc   = _xcfn2(s, a, mode='full') / (s_std * a_std * min(len(s), len(a)))
            lags = _lagfn2(len(s), len(a), mode='full') / FS_S
            bi   = int(np.argmax(xc))
            ds   = max(1, len(xc) // 800)
            results[sig_name][ch] = {
                'best_lag_s': round(float(lags[bi]), 3),
                'best_corr':  round(float(xc[bi]),   4),
                'curve_t':    lags[::ds].tolist(),
                'curve_y':    xc[::ds].tolist(),
            }
    return gz(results)



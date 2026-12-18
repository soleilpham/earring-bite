"""Shared state for the web app: project paths, the legacy config shim, and the
gzip JSON helper.

Everything here used to sit at the top of a 1,900-line app.py alongside all 55
routes. The routes now live in `routes/` as blueprints and import from here, so
there is exactly one definition of each of these and no import cycle back into
the app object.
"""
from __future__ import annotations
import glob
import gzip
import json
import os
import re
from types import SimpleNamespace

from flask import Response, request

# This app lives at <repo>/web_app/. REPO_ROOT holds pipeline/ and data/:
#   data/raw_data/Study_data_P#/        raw recordings (.wav, chew-tick .txt, sensor .txt)
#   data/processed_data/Study_data_P#/  pipeline stage_0/stage_1/stage_2 outputs
#   data/processed_data/<dataset>_v2/   session / windowed datasets
#   data/archived/                      superseded datasets (read only by /outside-dataset)
# Every tap tool (/get-taps, /get-tap-data and the /api/taps/* routes) and the
# live analysis pages resolve data through these roots.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DATA_ROOT = os.path.join(REPO_ROOT, "data", "raw_data")
PROCESSED_ROOT = os.path.join(REPO_ROOT, "data", "processed_data")
ARCHIVED_ROOT = os.path.join(REPO_ROOT, "data", "archived")


class LegacyConfig:
    """Stand-in for the old pipeline/config.py (removed along with the v1
    03_window_feature pipeline it served). Only the handful of values still
    used below — mainly by the inlined tap-sync DSP in api_auto_sync and the
    legacy /api/session/... routes — live here now."""

    def __init__(self) -> None:
        self.paths = SimpleNamespace(
            data    = RAW_DATA_ROOT,
            outputs = PROCESSED_ROOT,
        )
        self.sensor = SimpleNamespace(
            fs           = 50,
            activity_log = "activity_log.txt",
        )
        self.sync = SimpleNamespace(
            audio_search_s         = 30.0,
            n_taps                 = 3,
            audio_peak_height_frac = 0.20,
            audio_peak_min_sep_s   = 0.25,
            envelope_win_ms        = 20.0,
            tap_smooth_s           = 0.05,
            tap_cluster_max_s      = 5.0,
            tap_gap_max_s          = 2.5,
        )
        self.session = self._make_session(self.paths.data)

    def _make_session(self, session_dir: str, earring_stem: str | None = None) -> SimpleNamespace:
        _dir      = os.path.abspath(session_dir)
        _name     = os.path.basename(_dir)
        _base_out = os.path.join(self.paths.outputs, _name)
        _out      = os.path.join(_base_out, earring_stem) if earring_stem else _base_out
        return SimpleNamespace(
            dir            = _dir,
            resampled_dir  = os.path.join(_out, "resampled"),
            sync_anchors   = os.path.join(_out, "sync", "sync_anchors.json"),
            label_dir      = os.path.join(_out, "labels"),
            aligned_events = os.path.join(_out, "labels", "aligned_events.csv"),
        )

    def set_session(self, session_dir: str, earring_stem: str | None = None) -> None:
        self.session = self._make_session(session_dir, earring_stem)

    def get_all_sessions(self) -> list[str]:
        if not os.path.isdir(self.paths.data):
            return []
        return sorted(
            os.path.join(self.paths.data, d)
            for d in os.listdir(self.paths.data)
            if os.path.isdir(os.path.join(self.paths.data, d))
            and re.fullmatch(r"Study_data_P\d+", d)   # skips pilot_data/
        )

    def get_earring_stems(self, session_dir: str) -> list[str]:
        """Stems of combined earring files found in session_dir (empty if < 2)."""
        pattern = os.path.join(session_dir, "Earring*_data.txt")
        stems   = sorted(os.path.splitext(os.path.basename(p))[0]
                          for p in glob.glob(pattern))
        return stems if len(stems) > 1 else []


C = LegacyConfig()


def gz(data: dict) -> Response:
    """Return JSON response, gzip-compressed if the client accepts it."""
    body = json.dumps(data, separators=(',', ':')).encode()
    if 'gzip' in request.headers.get('Accept-Encoding', ''):
        return Response(gzip.compress(body, compresslevel=1),
                        mimetype='application/json',
                        headers={'Content-Encoding': 'gzip'})
    return Response(body, mimetype='application/json')


# ─────────────────────────────────────────────────────────────────────────────

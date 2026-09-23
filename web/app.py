"""
Flask app serving the eating-detection reports, the live analysis pages, and
the two tap-alignment tools.

Structure -- this file only creates the app and registers blueprints; every
route lives in routes/:

  routes/main.py          /                     index of every page
  routes/reports.py       /<report-name>        24 frozen report pages
  routes/analysis.py      /signals /chewing /evolution
  routes/viewer.py        /signal-viewer        + /api/viewer/*
  routes/outside.py       /outside-dataset      post-session tail + labels
  routes/tools.py         /image-lab /food-roster /get-taps /get-tap-data
  routes/api_analysis.py  /api/analysis/*
  routes/api_imagelab.py  /api/image-lab/*
  routes/api_taps.py      /api/taps/*
  routes/legacy.py        301s from every retired URL
  catalog.py              the page catalogue + the URL rename table
  core.py                 shared paths and the gzip helper

Reports used to be routed by the date they were written (/24-08, /16-08, ...),
which is unreadable anywhere the URL is seen without the index next to it. They
are now routed by subject; catalog.LEGACY_URLS keeps every old address alive as
a permanent redirect. Nothing in templates hard-codes a report URL any more --
the catalogue names endpoints and url_for resolves them.

Every report is frozen: its numbers can no longer change, so the *_data.py
readers and /api/* routes that used to compute them are gone. Most pages keep
their original fetch()-driven rendering and are served recorded responses by
static/frozen_api.js from static/report_data/frozen_apis.json; a few
(chew-window-sweep, combo-model, food-prediction-gcp) were server-rendered with
Jinja instead and are now static HTML baked with their final numbers, so those
templates take no context at all. (anvil-scripts is likewise static, but was
never live -- it was baked straight from Anvil job logs.) chew-spectrogram reads
static/report_data/chew_spectrogram_manifest.json, baked by
web/bake_chew_spectrogram_manifest.py.

The live pages (/signal-viewer, /signals, /chewing, /evolution,
/outside-dataset) and the tap tools DO read the dataset on each request -- see
core.py for the two roots they resolve it against. /signal-viewer has its own
data layer (viewer_data.py) rather than sharing analysis_data: it needs the
stage-1 samples gap-segmented and an STFT it can re-run per request under a
dozen settings, none of which the frozen-report readers were built for.

Run: python3 web/app.py     ->  http://localhost:5001
"""
from __future__ import annotations
import os
import sys

# Absolute imports (`import core`, `from catalog import ...`) resolve whether
# the app is started as `python3 app.py`, `python3 CURR/web/app.py` or via a
# WSGI server whose working directory is somewhere else entirely.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask                                     # noqa: E402

import routes                                               # noqa: E402


def create_app() -> Flask:
    app = Flask(__name__)
    routes.register(app)
    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, port=5001)

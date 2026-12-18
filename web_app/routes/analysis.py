"""Live chewing-analysis pages: /signals, /ppg-lab, /chewing, /evolution.

Pages only -- their JSON lives in routes/api_analysis.py. These read the
dataset on every request, which is why they are not in reports.py.
"""
from __future__ import annotations

from flask import Blueprint, render_template

import analysis_data as analysis_data

bp = Blueprint("analysis", __name__)



@bp.route("/signals")
def signals_page():
    """Scrub/play a session's signals with chew ticks and food bands overlaid."""
    return render_template("signals.html",
                           groups=analysis_data.CHANNEL_GROUPS,
                           spec_groups=analysis_data.SPEC_GROUPS,
                           drift=sorted(analysis_data.DRIFT_SUSPECT))


@bp.route("/ppg-lab")
def ppg_lab_page():
    """Cross-participant PPG spectrogram comparison under shared STFT settings."""
    return render_template("ppg_lab.html",
                           spec_channels=list(analysis_data.SPEC_CHANNELS))


@bp.route("/chewing")
def chewing_page():
    """Per-participant chewing behaviour: bursts, durations, rates, by food."""
    return render_template("chewing.html", foods=analysis_data.FOODS)


@bp.route("/evolution")
def evolution_page():
    """How chewing of one food changes across the block, plus spectrogram and
    chew-triggered-average views of the same data."""
    return render_template("evolution.html",
                           groups=analysis_data.CHANNEL_GROUPS,
                           foods=analysis_data.FOODS)



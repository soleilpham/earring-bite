"""The interactive tools: image lab, food roster, and the two tap pages.

Working tools rather than reports -- they read the dataset live and are meant
to be used, not cited. Their JSON lives in routes/api_imagelab.py and
routes/api_taps.py.
"""
from __future__ import annotations

from flask import Blueprint, render_template

bp = Blueprint("tools", __name__)


@bp.route("/image-lab")
def image_lab_page():
    """Chew spectrograms as images, plus the computer-vision op bench."""
    return render_template("image_lab.html")


@bp.route("/food-roster")
def food_roster_page():
    """All participants x both ears for one food, with the ops applied to every
    cell. Shares /api/image-lab/* -- the data contract is identical, only the
    layout and the pre-STFT stages differ."""
    return render_template("food_roster.html")



@bp.route('/get-taps')
def page_get_taps():
    return render_template('get_taps.html')


@bp.route('/get-tap-data')
def page_get_tap_data():
    return render_template('get_tap_data.html')



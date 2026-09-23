"""/outside-dataset -- the post-session tail and its binary eating labels."""
from __future__ import annotations

from flask import Blueprint, render_template

import outside_data

bp = Blueprint("outside", __name__)


@bp.route("/outside-dataset")
def outside_dataset():
    """Per-participant view of processed_outputs/outside_dataset_v2/.

    Live, not frozen: it reads the manifest on each request, so rebuilding the
    dataset is reflected without touching this app. Renders an explanation
    instead of an empty table when the dataset has not been built yet.
    """
    return render_template("outside_dataset.html", **outside_data.page_data())

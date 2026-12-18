"""JSON behind /image-lab and /food-roster."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

import imagelab_data as imagelab_data

bp = Blueprint("api_imagelab", __name__)


@bp.route("/api/image-lab/catalog")
def api_image_lab_catalog():
    """Who/which ear/which food/which channel is available, plus defaults."""
    try:
        return jsonify(imagelab_data.catalog())
    except (FileNotFoundError, OSError) as e:
        return jsonify({"error": str(e)}), 503


@bp.route("/api/image-lab/frames", methods=["POST"])
def api_image_lab_frames():
    """One spectrogram per (participant, ear, food, feature, chew) selected.

    POST rather than GET: a full cross-product selection plus 34 feature names
    runs past what belongs in a query string, and nothing here is cacheable by
    URL anyway.
    """
    try:
        out = imagelab_data.frames(request.get_json(force=True, silent=True) or {})
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(out), (400 if "error" in out else 200)



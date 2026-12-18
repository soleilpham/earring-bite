"""Link A: audio -> RIGHT earring, from the three calibration taps.

The chew ground truth lives in the contact-mic AUDIO clock: `data/raw_data/Study_data_P#/
P#_<food>.txt` gives one chew per line as a time in seconds within that food's
own recording. The sensor data lives in each earring's clock. Something has to
join them, and that something is the calibration taps.

    audio --[3 taps]--> RIGHT earring --[heartbeat]--> LEFT earring
                                        (see heartbeat.py)

WHY THE RIGHT EARRING, ALWAYS
-----------------------------
The participant struck the right earring and the contact mic at the same
instant, so each tap is both an audio event and a large right-accelerometer
transient. The left earring is never struck. `web_app/tap_annotations.json` reflects
that: all 60 entries are keyed `<session>/<food>` and carry
`{tap_times_s, audio_offset_s}` with NO device field — one offset per food,
measured against the right earring in the /get-tap-data web UI. There is no
left-earring offset to be had, which is exactly why heartbeat.py exists.

Once a chew has an absolute `unix_ms`, it applies to BOTH earrings: stage 1 gave
each device an independent wall-clock estimate from its own clock fit, so the
same instant locates the same chew in either device's record.

WHAT THIS MODULE ADDS OVER THE ANNOTATION
-----------------------------------------
`audio_offset_s` was set by dragging a slider until the traces looked lined up.
`tap_times_s` was stored but never used numerically. Solving for the offset that
best maps the recorded tap times onto the real accelerometer transients beats
eyeballing it: measured on this data the eyeballed value is off by a median of
61-77 ms (max 158 ms), and that error is CONSTANT within a food, so every chew
in it inherits the same bias — ~15% of a 500 ms per-chew segment.

See tap_refine.py for the matched-filter search and why tap SNR, not the fit
residual, is the quality gate.

RESOLUTION OF THE GROUND TRUTH. Every one of the 23,422 chew annotations lies on
an 85.333 ms lattice (4096 samples at 48 kHz, the annotation tool's audio hop) to
within 0.001 ms, and each is a point label whose start and end times are equal.
So a chew's time is known to +-42.7 ms -- coarser than the 20 ms grid it is
placed on, and the same order as the median 44 ms correction this module
applies. No downstream claim about per-chew timing can be finer than that.
"""
from __future__ import annotations
import json
import os

import numpy as np

from ... import config as C
from . import tap_refine


def load_annotations(path: str | None = None) -> dict:
    """web_app/tap_annotations.json, or {} when it hasn't been created yet."""
    path = path or C.stage2.tap_annotations
    if not os.path.isfile(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def offset_for_food(session: str, food: str, annotations: dict,
                    right_unix_ms: np.ndarray, right_acc: tuple,
                    food_start_ms: int) -> dict | None:
    """The audio->sensor offset for one food, refined against the right earring.

    `right_acc` is (acc_x, acc_y, acc_z) from the RIGHT earring's resampled file.
    Returns a dict of the offset and its provenance, or None when the food has
    no annotation at all (nothing to seed the search with).
    """
    ann = annotations.get(f"{session}/{food}") or {}
    seed = ann.get("audio_offset_s")
    if seed is None:
        return None

    refined, resid, n_taps, snr = tap_refine.refine_offset_s(
        right_unix_ms, *right_acc, food_start_ms,
        ann.get("tap_times_s", []), float(seed))

    # The annotation wins unless config explicitly allows the tap solution to
    # override it. The solution is still computed and reported, so the two can
    # be compared after the fact, but with refine_tap_offset False it does not
    # move a single sample -- the offset the operator marked is the offset the
    # chews are placed with.
    if C.stage2.refine_tap_offset:
        offset_s, source, resid = tap_refine.choose_offset_s(
            float(seed), refined, resid, snr)
    else:
        offset_s, source = float(seed), "annotated"

    return dict(audio_offset_s=round(offset_s, 4),
                audio_offset_seed_s=round(float(seed), 4),
                audio_offset_refined_s=(None if refined is None
                                        else round(float(refined), 4)),
                audio_offset_source=source,
                tap_residual_ms=None if resid is None else round(resid, 1),
                tap_snr=None if snr is None else round(snr, 1),
                n_taps=n_taps,
                needs_review=bool(ann.get("needs_review", False)))


def chew_events_ms(ticks_s: np.ndarray, food_start_ms: int, offset_s: float,
                   lo_ms: float | None = None, hi_ms: float | None = None) -> np.ndarray:
    """Audio-relative chew ticks -> absolute unix_ms, clipped to [lo, hi]."""
    events = food_start_ms + (np.asarray(ticks_s, float) + offset_s) * 1000.0
    if lo_ms is not None:
        events = events[events >= lo_ms]
    if hi_ms is not None:
        events = events[events <= hi_ms]
    return events

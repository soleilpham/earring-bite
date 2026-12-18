"""Sampling rate, food list and the feature-channel definitions the image lab
reads (vendored from chewgram_2dcnn/fp/config.py)."""
from __future__ import annotations


FS = 50  # Hz, the rate every window file was built at


# ---------------------------------------------------------------------------
# Label taxonomies
# ---------------------------------------------------------------------------

FOODS = ["beef", "broccoli", "cabbage", "chicken", "noodle", "rice"]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

# The 9 per-sample arrays read straight off disk. Everything else is derived.
RAW_CHANNELS = [
    "ppg_green", "ppg_ir", "acc_x", "acc_y", "acc_z",
    "ppg_ir_no_wander", "ppg_green_no_wander",
    "ppg_ir_no_heartbeat_and_wander", "ppg_green_no_heartbeat_and_wander",
]

# The candidate feature channels the search selects over (see features.py for
# how each is computed). Order is fixed and load-bearing -- cached feature
# tensors are indexed by position in this list, so NEW CHANNELS MUST BE
# APPENDED, never inserted.
#
# The first 20 are the original set. The 10 after them are the residual /
# distance channels: what add_filter.py SUBTRACTED rather than what it kept.
# The filtered columns on disk are (raw - wander) and (raw - wander -
# heartbeat); the differences between those three give back the wander
# component and the heartbeat component separately, and raw minus the fully
# filtered signal is what is left when both physiological rhythms are gone --
# i.e. motion artifact plus whatever localized vascular compression the jaw
# muscles cause. That last one is the direct proxy for mechanical jaw force,
# which is exactly the quantity that separates crunchy from soft.
FEATURES = [
    "ppg_ir",
    "ppg_green",
    "acc_x", "acc_y", "acc_z",
    "pos_x", "pos_y", "pos_z",
    "jerk_x", "jerk_y", "jerk_z",
    "ppg_ir_no_wander",
    "ppg_ir_no_heartbeat_and_wander",
    "ppg_green_no_wander",
    "ppg_green_no_heartbeat_and_wander",
    "ppg_mag_no_wander",
    "ppg_mag_no_heartbeat_and_wander",
    "pos_mag",
    "acc_mag",
    "jerk_mag",
    # --- residual / distance channels (appended; see note above) ------------
    "ppg_ir_wander",            # raw - no_wander: the baseline drift removed
    "ppg_green_wander",
    "ppg_ir_heartbeat",         # no_wander - no_heartbeat_and_wander: the
    "ppg_green_heartbeat",      #   heartbeat graph add_filter extracted
    "ppg_ir_residual",          # raw - no_heartbeat_and_wander: everything the
    "ppg_green_residual",       #   filter removed = jaw-force proxy
    "ppg_residual_mag",         # hypot of the two residuals
    "ppg_irgreen_dist_nhw",     # ir - green, both fully filtered
    "ppg_irgreen_dist_hb",      # ir - green, on the heartbeat components
    "ppg_irgreen_dist_env",     # smoothed |ir - green| envelope (fully filtered)
    # --- delay-coordinate / phase-space geometry (APPENDED 2026-08-14) -------
    # Takens embedding of jerk_mag / pos_mag at lag 60 ms, then the local
    # shape of the trajectory in a rolling 500 ms window: `_vol` is the
    # attractor volume sqrt(det(cov)), `_spread` its radius sqrt(trace(cov)).
    # Amplitude-scaling a signal changes jerk_mag but not the SHAPE of its
    # phase-space orbit, which is the point of adding them.
    "jerk_delay_vol", "jerk_delay_spread",
    "pos_delay_vol", "pos_delay_spread",
]

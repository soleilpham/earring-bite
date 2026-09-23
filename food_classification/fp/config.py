"""Shared constants for the food_prediction search.

Everything downstream (data caching, splits, the model zoo, every run_stage*
script) reads its paths, label taxonomies, feature list and window sizes from
here -- no magic numbers anywhere else.
"""
from __future__ import annotations

import os

_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))

# VENDORED: this package keeps its own data/cache/results inside itself.
# _THIS_DIR is <package>/fp, so _PKG is the package root.
_PKG = os.path.dirname(_THIS_DIR)
DATA_DIR = os.environ.get("CHEWGRAM2D_DATA_DIR") or _PKG

CACHE_DIR = os.path.join(_PKG, "cache")

# RESULTS_DIR is overridable so a self-contained EXPERIMENT can own its ledger.
# Every stage before 10 wrote into the one `results/` and was then renamed by
# hand after the pull (`results_s4`, `results_s8`, `results_s9`), which works
# only because nobody re-ran an old configuration afterwards: `S4.load_rows`
# globs `result*/` and `_dedup` keeps whichever shard file sorts LAST, so a
# stale record can silently outrank a fresh one with the same unit_key. Setting
# CG2D_RESULTS_DIR lets a stage write, and read, its own directory from the
# start instead of relying on that rename.
RESULTS_DIR = os.environ.get("CG2D_RESULTS_DIR") or os.path.join(_PKG, "results")

FS = 50  # Hz, the rate every window file was built at


# ---------------------------------------------------------------------------
# Label taxonomies
# ---------------------------------------------------------------------------

FOODS = ["beef", "broccoli", "cabbage", "chicken", "noodle", "rice"]

FOOD_TO_GROUP = {
    "beef": "protein", "chicken": "protein",
    "broccoli": "vegetable", "cabbage": "vegetable",
    "noodle": "carbohydrate", "rice": "carbohydrate",
}
GROUPS = ["protein", "vegetable", "carbohydrate"]

# Two targets, not three. A `texture` target was defined here and dropped on
# request. Two things worth keeping on record before anyone re-adds it:
#
#   * A 3-WAY texture target is not a separate task at all. Mapping the six
#     foods onto (chewy / crunchy-hard / smooth-soft) puts {beef,chicken}=chewy,
#     {broccoli,cabbage}=crunchy, {noodle,rice}=soft -- the exact same partition
#     as FOOD_TO_GROUP under different names. It would re-run `group` and
#     report identical numbers.
#   * The BINARY crunchy-vs-soft contrast (proteins excluded) was a genuinely
#     different task, and it is the one target in experiment/food_classification/
#     results/REPORT.md that scored best. If texture comes back, it should
#     come back as that binary contrast:
#         FOOD_TO_TEXTURE = {"broccoli": "crunchy", "cabbage": "crunchy",
#                            "noodle": "soft", "rice": "soft"}
#         TEXTURES = ["crunchy", "soft"]
#     and an entry here mapping "texture" onto them. Nothing else needs
#     changing -- every stage reads its target list from this dict.
TARGETS = {
    "food": {"classes": FOODS, "mapping": None},
    "group": {"classes": GROUPS, "mapping": FOOD_TO_GROUP},
}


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


# Stage 1 fixes the feature set to this "simple raw" subset so the model
# comparison isn't confounded by feature choice; stage 2 then searches
# features with the stage-1 winners held fixed.
STAGE1_FEATURES = ["acc_x", "acc_y", "acc_z", "ppg_ir", "ppg_green"]

# Named feature sets, for stages that VARY features without searching them.
# Stage 2 does the greedy search; stage 3 instead crosses each pretraining
# method with a handful of these, so it can run concurrently with stage 2
# rather than waiting for its answer.
#
# `motion` and `residual` are deliberately disjoint in modality: if pretraining
# helps on one and not the other, that says something about what the
# self-supervised objective is actually learning, which a single mixed set
# cannot show.
FEATURE_SETS = {
    "stage1": STAGE1_FEATURES,
    "motion": ["acc_x", "acc_y", "acc_z", "acc_mag", "jerk_mag"],
    "residual": ["ppg_ir_residual", "ppg_green_residual", "ppg_residual_mag",
                 "ppg_irgreen_dist_nhw", "ppg_irgreen_dist_env"],
    "raw_plus_residual": STAGE1_FEATURES + ["ppg_ir_residual", "ppg_irgreen_dist_nhw"],
    "all": None,   # resolved to every channel in FEATURES at use time
}


def feature_set(name: str) -> list[str]:
    if name not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {name!r}; have {sorted(FEATURE_SETS)}")
    return list(FEATURE_SETS[name] or FEATURES)


# ---------------------------------------------------------------------------
# Split / evaluation protocol
# ---------------------------------------------------------------------------

SEED = 0


def target_classes(target: str) -> list[str]:
    return TARGETS[target]["classes"]


def map_food_to_target(food: str, target: str) -> str | None:
    """Target label for a food, or None if this food isn't part of the target
    (e.g. beef/chicken under the binary crunchy-vs-soft texture target)."""
    mapping = TARGETS[target]["mapping"]
    if mapping is None:
        return food if food in FOODS else None
    return mapping.get(food)

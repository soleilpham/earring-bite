"""Shared configuration for all three pipeline stages.

Every stage imports this one module. That is only possible because the stage
packages are named `stage0_clean` / `stage1_resample` / `stage2_dataset`: the
older `00_activity_log` / `01_clean_align` / `02_label_projection` names begin
with a digit, which cannot appear in an `import` statement, so each stage was
forced to carry its own near-duplicate copy of the paths, the food list and the
log suffixes. Those copies drifted; this file replaces them.

Grouped by the stage that owns each value, but nothing is private to a stage —
stage 2 reads `files.foods`, stage 1 reads `stage0.outside_label`, and so on.
"""
from __future__ import annotations
import os
from types import SimpleNamespace


_PIPELINE_DIR = os.path.abspath(os.path.dirname(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_PIPELINE_DIR, ".."))

paths = SimpleNamespace(
    project = _PROJECT_ROOT,
    # data/raw_data/Study_data_P#/ -- the study recordings (read-only input).
    data    = os.path.join(_PROJECT_ROOT, "data", "raw_data"),
    # data/processed_data/ -- every pipeline output: Study_data_P#/stage_N/ and
    # the session / windowed datasets.
    outputs = os.path.join(_PROJECT_ROOT, "data", "processed_data"),
    # Per-session output subdirectories, one per stage.
    stage_0 = "stage_0",
    stage_1 = "stage_1",
    stage_2 = "stage_2",
)

# Two naming conventions in the raw study data: Earring2_* (most participants)
# and Earring_* (P4, P7).
_SENSOR_STEMS = [
    ("Earring2_L_data", "L"),
    ("Earring_L_data",  "L"),
    ("Earring2_R_data", "R"),
    ("Earring_R_data",  "R"),
]

files = SimpleNamespace(
    prefix               = "Study_data_P",
    activity_log         = "activity_log.txt",
    foods                = ["broccoli", "cabbage", "chicken", "beef", "rice", "noodle"],
    food_exts            = [".wav", ".txt"],
    sensor_stem_patterns = _SENSOR_STEMS,
    sensor_files         = [s + ".txt" for s, _ in _SENSOR_STEMS],
    sensor_devices       = [(s.replace("_data", ""), side) for s, side in _SENSOR_STEMS],

    # stage 0 output
    clean_log_suffix         = "_clean_activity_log.txt",
    edit_log_suffix          = "_clean_activity_log_edit.txt",
    # stage 1 output — the study itself, and the post-session tail
    data_and_log_suffix      = "_data_and_log.txt",
    resampled_suffix         = "_resampled.txt",
    filtered_suffix          = "_resampled_with_filter.txt",
    outside_data_suffix      = "_outside_data.txt",
    outside_resampled_suffix = "_outside_resampled.txt",
    outside_filtered_suffix  = "_outside_resampled_with_filter.txt",
)

log_markers = SimpleNamespace(
    start_markers = {"start", "begin"},
    end_markers   = {"end", "stop", "finish"},
)


# ── stage 0: clean the activity log ──────────────────────────────────────────
stage0 = SimpleNamespace(
    # Each food must appear exactly this many times in a row: (start, end).
    max_consecutive = 2,
    # The marker naming the post-session window in the _edit log.
    outside_label = "outside",
    # `start outside` is seeded this far after the last food's `end`. 0 = the
    # tail opens the instant the study closes, which is what the hand-written
    # logs in this dataset do.
    outside_start_gap_ms = 0,
    # Cap on the seeded window; None = run to the last raw sensor sample.
    # --outside-max-min sets it. The automatic end cannot tell when the earrings
    # came off — on this dataset the tails run 0.04 h (P9) to 41.9 h (P12), and
    # most of an uncapped tail is "no person" rather than "a person not eating".
    outside_max_ms = None,
)


# ── stage 1: label + resample ────────────────────────────────────────────────
stage1 = SimpleNamespace(
    # Data kept BEFORE the first food's start. The three calibration taps live
    # in here; stage 2's tap alignment cannot run without them.
    search_before_ms = 30_000,
    # A unix_ms below this is corrupt, not early: P2's right earring carries one
    # row stamped 202129 (1970). Under the old meal window, bounded below by the
    # first food, such a row was simply outside the window and silently dropped.
    # The window now opens at the recording's own start, so one bad row would
    # drag it back to 1970 and generate a 56-year analysis grid.
    min_plausible_unix_ms = 1_500_000_000_000,   # 2017-07-14

    # A `start x` the participant never closed with an `end x` covers this much
    # of the tail. People logged the beginning of a meal far more reliably than
    # the end, so an unclosed marker means "a meal started here" — an hour is a
    # generous but bounded stand-in.
    open_end_ms = 60 * 60 * 1000,

    # ── clock fit ────────────────────────────────────────────────────────────
    fs = 50,
    # A backward jump in earring_ms past this is a device reboot (the on-device
    # clock resets near zero), not ordinary BLE-reconnect reordering — observed
    # reordering in this dataset tops out around 1 s.
    reset_threshold_ms = 5_000,
    # A FORWARD gap this large ends a fit segment. One straight line cannot
    # describe a span containing multi-hour BLE dropouts: measured on P10, the
    # raw phone clock drifts from +15 ms to -105 ms across an 8 h file.
    fit_gap_ms = 5_000,
    # A segment must be at least this long, and hold at least this many samples,
    # before its SLOPE is believed. A 12 s burst of packets cannot identify a
    # rate; least squares over one returns whatever the arrival jitter suggests.
    min_fit_span_ms = 60_000,
    min_fit_samples = 500,
    # ...and the slope must still land near 1.0, since both clocks count real
    # seconds. Good fits sit within +-1100 ppm; bad ones (short bursts flushed
    # after a dropout) came back at 0.0009, 7.57 and -175.99.
    max_slope_dev = 0.05,

    # add_filter.py: the 4 PPG columns it appends.
    filter_columns = [
        "ppg_ir_no_wander",
        "ppg_green_no_wander",
        "ppg_ir_no_heartbeat_and_wander",
        "ppg_green_no_heartbeat_and_wander",
    ],
)


# ── stage 2: align + build datasets ──────────────────────────────────────────
# tap_annotations.json holds the manually-verified audio<->sensor offsets. The
# web app writes it at web_app/tap_annotations.json (web_app/routes/api_taps.py).
stage2 = SimpleNamespace(
    tap_annotations = os.path.join(_PROJECT_ROOT, "web_app", "tap_annotations.json"),

    # The 50 Hz analysis grid every builder places both earrings on.
    fs = 50,
    # Nearest-real-sample tolerance when placing a device on that grid. NOTHING
    # IS INTERPOLATED anywhere in this pipeline: a grid point takes the value of
    # the nearest real sample if one lies within this distance, and is NaN
    # otherwise (grid.py). One 50 Hz period, because the earrings' oscillators
    # run +-140 ppm off nominal, so the phase between a sample train and the
    # fixed grid slides continuously through +-10 ms; a shorter tolerance would
    # report periodic phantom dropouts, a longer one would let a stale sample
    # stand in for a real gap.
    sample_tol_ms = 20.0,

    # Windows containing ANY missing sample are dropped rather than kept with a
    # coverage count. A window is complete when every one of its grid points was
    # reached by a real sample from the earring the window belongs to.
    require_full_coverage = True,

    # ...and the two earrings are judged SEPARATELY, because they do not fail
    # together. The left earring is the one that dies: in the post-session
    # recordings P3's stops for good 1 h 43 min in, 16 hours before that
    # participant's only in-the-wild meal, and P7's and P13's each go silent for
    # 10-12 hours overnight. Requiring both would delete P3's entire positive
    # class; padding the dead earring would fabricate 16 hours of signal.
    #
    # So each earring is windowed on its own coverage and each family is written
    # three times, with nothing padded anywhere:
    #
    #   w<L>s<step>_right/  right earring complete  -- 10 channels, no NaN
    #   w<L>s<step>_left/   left  earring complete  -- 10 channels, no NaN
    #   w<L>s<step>/        BOTH complete           -- 20 channels, no NaN
    #
    # A moment therefore appears under the right, the left, or both. The third
    # set is exactly the intersection of the first two and is materialised for
    # convenience; set False to leave it to the consumer to intersect.
    write_fusion_variant = True,

    # L->R earring alignment from the PPG heartbeat.
    cardiac_band     = (0.8, 3.0),
    # Below this median cardiac correlation the L->R lag is refused, not applied
    # (record.align_lr flags it and applies 0). THE SINGLE SOURCE OF THIS GATE —
    # export_sync_calibration.py imports it rather than restating it, which is
    # how the two came to disagree (code 0.30, report 0.40) before this comment.
    #
    # 0.40 sits in an empty gap in the measured data: nine of the ten
    # participants score 0.504-0.882 with all six food bouts measurable, and P4
    # scores 0.318 from only 2 of 6 bouts. P4 is not a marginal case — its RIGHT
    # earring's PPG carries no cardiac peak at all for the whole session
    # (cardiac prominence 3.7e6-3.9e7 against 3.6e8-5.8e8 on the left), so its
    # 0.318 is a correlation between a pulse and broadband noise, and the -116 ms
    # it implies is not a measurement of anything.
    min_cardiac_corr = 0.40,
    max_lr_lag_ms    = 500.0,
    # An outside eating span shorter than this cannot support a lag estimate.
    min_lag_segment_s = 120,

    # Whether Link A may OVERRIDE the annotated audio offset with one solved
    # from the calibration taps (align/tap_refine.py).
    #
    # False: the operator's `audio_offset_s` is used exactly as annotated. The
    # tap solution is still computed and recorded in the manifest as
    # `audio_offset_refined_s` (with its SNR and residual) so the two can be
    # compared, but it does not move the data.
    #
    # This is False because the refinement is not reliably an improvement. It
    # is a matched filter on accelerometer jerk, and chewing has a median
    # inter-chew interval of 683 ms against a median tap spacing of 544 ms --
    # so three chews mimic three taps. On P14/chicken it moved a hand offset of
    # +2.240 s to -25.522 s, 28 s away from that participant's other five
    # foods, at a tap SNR of 107.7 that the quality gate cannot fault.
    refine_tap_offset = False,

    # Windowing. One size per run — see stage2_dataset/window.py.
    window_sizes_s = (2, 4, 6, 8, 10, 12, 14, 16, 18),
    default_window_s = 4,
    step_s = 1,

    # label.py: a window is "eating" when chews land in at least this fraction
    # of its 1-second bins; "partial" when chews are present but concentrated.
    eating_seg_s         = 1.0,
    eating_coverage_frac = 0.75,

    label_not_eating     = 0,
    label_eating         = 1,
    label_partial_eating = 2,

    # Output dataset roots, under paths.outputs.
    session_dir       = "session_dataset_v2",
    eating_or_not_dir = "eating_or_not_windows_v2",
    outside_dir       = "outside_windows_v2",
)

# The label stage 1 writes for a sample inside no interval at all. Shared: the
# in-meal family and the outside family now use the same convention (a name, or
# "idle"), so one constant serves both.
IDLE_LABEL = "idle"

# The 6 sensor channels every earring records. add_filter.py adds 4 more.
CHANNELS = ("ppg_ir", "ppg_green", "acc_x", "acc_y", "acc_z", "temperature")


# ── shared helpers ───────────────────────────────────────────────────────────

def log(stage: str, step: str, msg: str) -> None:
    print(f"[{stage}] ({step}) {msg}", flush=True)


def session_name(number: int) -> str:
    return f"{files.prefix}{number}"


def session_data_dir(number: int) -> str:
    """The raw study recordings for one participant, under data/raw_data/."""
    return os.path.join(paths.data, session_name(number))


def session_out_dir(number: int, stage: str) -> str:
    """data/processed_data/Study_data_P#/stage_N/ for `stage` in stage_0/1/2."""
    return os.path.join(paths.outputs, session_name(number), stage)


def session_number(session_dir: str) -> int:
    name = os.path.basename(os.path.abspath(session_dir))
    return int(name[len(files.prefix):])


def get_sessions(filters: list[str] | None = None) -> list[tuple[str, int]]:
    """[(raw session_dir, number), ...] sorted by number; None = every session."""
    if filters:
        out = []
        for f in filters:
            f = str(f).strip().lstrip("pP").removeprefix(files.prefix)
            out.append((session_data_dir(int(f)), int(f)))
        return sorted(out, key=lambda x: x[1])

    if not os.path.isdir(paths.data):
        return []
    return sorted(
        [(os.path.join(paths.data, d), int(d[len(files.prefix):]))
         for d in os.listdir(paths.data)
         if (d.startswith(files.prefix) and d[len(files.prefix):].isdigit()
             and os.path.isdir(os.path.join(paths.data, d)))],
        key=lambda x: x[1],
    )


def get_processed_sessions(root: str | None = None) -> list[int]:
    """Participant numbers that have a data/processed_data/Study_data_P#/ directory."""
    root = root or paths.outputs
    if not os.path.isdir(root):
        return []
    return sorted(int(d[len(files.prefix):]) for d in os.listdir(root)
                  if d.startswith(files.prefix) and d[len(files.prefix):].isdigit()
                  and os.path.isdir(os.path.join(root, d)))

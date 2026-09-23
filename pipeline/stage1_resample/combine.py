"""In-meal family: label every raw sensor row with its food, trim to the study.

Covers the study itself — the six food bouts on a controlled protocol — and
stops where the study stops. Output is one `P#_<device>_data_and_log.txt` per
earring, 11 columns, with the raw row passed through untouched and a `label`
appended:

    <food name>   the sample falls inside that food's [start, end]
    idle          it does not

The window is `[first food's start - stage1.search_before_ms, last food's end]`.
The 30 s head is not decoration: the three calibration taps live in it, and
stage 2 cannot align audio to the right earring without them. The tail is the
last food's `end` exactly — everything past that belongs to the outside family
(see outside.py), which begins at the first sample AFTER `start outside`, so the
two families are disjoint and together cover the whole recording.

Only the six study foods make an interval here. A hand-labelled post-session
bout in the `_edit` log is not a study food and is not one of these rows; it is
the outside family's business.
"""
from __future__ import annotations
import os

from .. import config as C
from ..stage0_clean.activity_log import read_intervals, read_outside_window

# A raw sensor row: earring_ms, unix_ms, datetime, device, ppg_ir, ppg_green,
# acc_x, acc_y, acc_z, temperature. Rows are cut to exactly this many fields
# before the label is appended — P10's left earring ends mid-write, leaving a
# trailing comma that would otherwise append an 11th empty field and push the
# label into column 11, where stage 2 reads an empty string instead of a name.
_RAW_FIELDS = 10


def _active_food(ts: int, intervals: list[tuple[str, int, int]]) -> str:
    """The food whose interval contains ts, else `idle`."""
    return next((name for name, s, e in intervals if s <= ts <= e), C.IDLE_LABEL)


def _recording_bounds(session_dir: str) -> tuple[int | None, int | None]:
    """Earliest and latest PLAUSIBLE unix_ms across this session's raw files.

    Scanned in full, not read off the first and last lines: the files are not
    ordered, so line 1 is not the minimum. Timestamps below
    `stage1.min_plausible_unix_ms` are corrupt rather than early -- P2's right
    earring carries one row stamped 202129 (1970) -- and one of those would drag
    the window back half a century now that it opens at the recording's start.
    """
    lo = hi = None
    for sensor_file in C.files.sensor_files:
        path = os.path.join(session_dir, sensor_file)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split(",", 3)
                if len(parts) < 2:
                    continue
                try:
                    ts = int(parts[1].strip())
                except ValueError:
                    continue
                if ts < C.stage1.min_plausible_unix_ms:
                    continue
                lo = ts if lo is None or ts < lo else lo
                hi = ts if hi is None or ts > hi else hi
    return lo, hi


def build_data_log(session_dir: str, out_dir: str, log_path: str) -> list[str]:
    """Write `P#_<device>_data_and_log.txt` for every earring; return the paths."""
    number = C.session_number(session_dir)
    if not os.path.exists(log_path):
        C.log("stage1", "combine", f"P{number} SKIP — no activity log")
        return []

    intervals = [iv for iv in read_intervals(log_path) if iv[0] in C.files.foods]
    if not intervals:
        C.log("stage1", "combine", f"P{number} SKIP — no food intervals in the log")
        return []

    # The window is the whole recording up to where the post-session window
    # opens: first raw sample -> `start outside`. It used to be
    # [first food - 30 s, last food end], which dropped the pre-session wear and,
    # where `start outside` had been hand-moved later than the last food, a few
    # minutes belonging to neither family (P8, P10: ~4 min each). With no
    # `start outside` in the log there is no upper marker, so the recording runs
    # to its own last sample.
    lo, hi = _recording_bounds(session_dir)
    if lo is None:
        lo = min(s for _, s, _ in intervals) - C.stage1.search_before_ms
        hi = max(e for _, _, e in intervals)
    outside  = read_outside_window(log_path)
    first_ts = lo
    last_ts  = outside[0] if outside else hi
    C.log("stage1", "combine",
          f"P{number} {len(intervals)} food bout(s); window {first_ts} -> {last_ts} "
          f"({(last_ts - first_ts) / 3_600_000:.2f} h; "
          f"{(min(s for _, s, _ in intervals) - first_ts) / 60_000:.1f} min before the "
          f"first food, ends at {'start outside' if outside else 'the last sample'})")

    written: list[str] = []
    for sensor_file in C.files.sensor_files:
        data_path = os.path.join(session_dir, sensor_file)
        if not os.path.exists(data_path):
            continue
        device   = sensor_file.removesuffix("_data.txt")
        out_path = os.path.join(out_dir, f"P{number}_{device}{C.files.data_and_log_suffix}")
        n_rows = n_food = n_malformed = n_implausible = 0
        with open(data_path, encoding="utf-8", errors="replace") as in_fh, \
             open(out_path, "w", encoding="utf-8") as out_fh:
            out_fh.write("earring_ms, unix_ms, datetime, device, ppg_ir, ppg_green, "
                         "acc_x, acc_y, acc_z, temperature, label\n")
            for line in in_fh:
                parts = line.rstrip("\n").split(",")
                if len(parts) < _RAW_FIELDS:
                    n_malformed += 1
                    continue
                try:
                    ts = int(parts[1].strip())
                except ValueError:
                    n_malformed += 1
                    continue
                if ts < C.stage1.min_plausible_unix_ms:
                    n_implausible += 1
                    continue
                if not (first_ts <= ts <= last_ts):
                    continue
                label = _active_food(ts, intervals)
                n_rows += 1
                n_food += label != C.IDLE_LABEL
                out_fh.write(",".join(parts[:_RAW_FIELDS]) + f", {label}\n")
        C.log("stage1", "combine", f"P{number}/{device} -> {os.path.basename(out_path)} "
                                   f"({n_rows:,} rows, {n_food:,} in a food bout"
                                   + (f", {n_malformed} malformed row(s) skipped"
                                      if n_malformed else "")
                                   + (f", {n_implausible} corrupt timestamp(s)"
                                      if n_implausible else "") + ")")
        written.append(out_path)
    return written

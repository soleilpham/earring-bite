"""
Stage 1, optional step: baseline-wander / heartbeat-removed PPG columns.

Reads  stage_1/P#_<device>_resampled.txt          (and *_outside_resampled.txt)
Writes stage_1/P#_<device>_resampled_with_filter.txt
       stage_1/P#_<device>_outside_resampled_with_filter.txt

A new sibling file each time — the source is never modified. Four columns are
appended, one row per input row, in the same units as ppg_ir/ppg_green:

  ppg_ir_no_wander                    baseline wander removed
  ppg_green_no_wander
  ppg_ir_no_heartbeat_and_wander      baseline wander AND heartbeat removed
  ppg_green_no_heartbeat_and_wander

Filtering runs over each session's ENTIRE continuous signal, not per window: the
0.2 Hz high-pass has a 5 s period, so a 4 s analysis window barely contains one
cycle of it while a whole session gives the cutoff something to mean.

The one thing a whole-session filter must not do is bridge a REAL time
discontinuity. Stage 1 never interpolates, so a gap in `unix_ms` between two
adjacent rows is lost time, not a storage artifact, and filtering across it
would smear signal from one side into the other. Samples are therefore split
into contiguous segments at any gap larger than `stage1.fit_gap_ms` — the same
threshold the clock fit uses to end a segment, rather than a second, potentially
inconsistent one — and each segment is filtered independently and reassembled in
order.

Usage:
  python -m pipeline.stage1_resample.add_filter          # all sessions
  python -m pipeline.stage1_resample.add_filter 3 5      # P3, P5
  python -m pipeline.stage1_resample.main --filter       # as part of stage 1
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np
import pandas as pd

from .. import config as C
from .ppg_filters import remove_baseline_wander, remove_heartbeat

# (source suffix, output suffix) for each family.
_FAMILIES = {
    "meal":    (C.files.resampled_suffix,         C.files.filtered_suffix),
    "outside": (C.files.outside_resampled_suffix, C.files.outside_filtered_suffix),
}


def _segment_bounds(unix_ms: np.ndarray, gap_ms: int) -> list[tuple[int, int]]:
    """Contiguous [start, end) index ranges, split at any real gap > gap_ms.

    `unix_ms` is ascending within a fit segment but NOT globally: each segment
    of resample.py's clock fit gets its own intercept, and nothing constrains
    two neighbouring segments to join up, so a boundary can step backwards by a
    few seconds (measured: 4 such steps in 3.8M outside-family rows, worst
    -4.3 s). A negative diff is never `> gap_ms`, so such a boundary simply
    fails to cut — the two sides are filtered together instead of separately.
    Harmless here (the filters index samples, not time) and left uncut rather
    than papered over, so the discontinuity stays visible in the data.
    """
    n = len(unix_ms)
    if n == 0:
        return []
    cuts = np.where(np.diff(unix_ms) > gap_ms)[0]
    bounds, start = [], 0
    for i in cuts:
        bounds.append((start, int(i) + 1))
        start = int(i) + 1
    bounds.append((start, n))
    return bounds


def _filter_segmented(x: np.ndarray, segments, fs: float):
    """remove_baseline_wander then remove_heartbeat, per segment, reassembled.

    Segments under 3 samples cannot be filtered at all (that is
    remove_baseline_wander's minimum) and pass through raw — under 60 ms of
    data carries no resolvable wander or heartbeat to remove anyway.
    """
    no_wander    = np.empty_like(x, dtype=np.float64)
    no_hb_wander = np.empty_like(x, dtype=np.float64)
    for lo, hi in segments:
        seg = x[lo:hi]
        if seg.size < 3:
            no_wander[lo:hi] = no_hb_wander[lo:hi] = seg
            continue
        nw = remove_baseline_wander(seg, fs=fs)
        no_wander[lo:hi]    = nw
        no_hb_wander[lo:hi] = remove_heartbeat(nw, fs=fs)
    return no_wander, no_hb_wander


def add_filter_columns(src_path: str, out_path: str, fs: float | None = None) -> int:
    """Add the 4 filter columns to one resampled file. Returns rows written."""
    fs = fs or float(C.stage1.fs)
    name = os.path.basename(src_path)
    try:
        df = pd.read_csv(src_path)
    except Exception as exc:
        C.log("stage1", "filter", f"  failed to read {name}: {exc}")
        return 0
    if df.empty:
        C.log("stage1", "filter", f"  {name}: empty file — skipping")
        return 0
    if "ppg_ir" not in df.columns or "ppg_green" not in df.columns:
        C.log("stage1", "filter", f"  {name}: no ppg_ir/ppg_green — skipping")
        return 0

    segments = _segment_bounds(df["unix_ms"].to_numpy(np.int64), C.stage1.fit_gap_ms)
    if len(segments) > 1:
        C.log("stage1", "filter", f"  {name}: {len(segments)} contiguous segment(s) "
                                  f"(gap > {C.stage1.fit_gap_ms} ms) — filtered separately")

    ir_nw, ir_nhw = _filter_segmented(df["ppg_ir"].to_numpy(np.float64), segments, fs)
    gr_nw, gr_nhw = _filter_segmented(df["ppg_green"].to_numpy(np.float64), segments, fs)
    for col, values in zip(C.stage1.filter_columns, (ir_nw, gr_nw, ir_nhw, gr_nhw)):
        df[col] = values

    df.to_csv(out_path, index=False)
    return len(df)


def filter_session(number: int, families=("meal", "outside")) -> None:
    """Add filter columns to every device/family found for one participant."""
    stage1_dir = C.session_out_dir(number, C.paths.stage_1)
    if not os.path.isdir(stage1_dir):
        C.log("stage1", "filter", f"SKIP P{number} — no {C.paths.stage_1}/ (run stage 1 first)")
        return
    for family in families:
        src_suffix, out_suffix = _FAMILIES[family]
        for stem, _ in C.files.sensor_stem_patterns:
            device   = stem.replace("_data", "")
            src_path = os.path.join(stage1_dir, f"P{number}_{device}{src_suffix}")
            if not os.path.exists(src_path):
                continue
            out_path = os.path.join(stage1_dir, f"P{number}_{device}{out_suffix}")
            n = add_filter_columns(src_path, out_path)
            if n:
                C.log("stage1", "filter",
                      f"P{number}/{device} [{family}] -> {os.path.basename(out_path)} ({n:,} rows)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Append baseline-wander/heartbeat-removed PPG columns to "
                    "stage-1 resampled files.")
    ap.add_argument("sessions", nargs="*", help="Participant numbers (default: all)")
    ap.add_argument("--family", nargs="+", choices=["meal", "outside"],
                    default=["meal", "outside"], help="Which family to filter.")
    args = ap.parse_args(argv)

    numbers = ([n for _, n in C.get_sessions(args.sessions)] if args.sessions
               else C.get_processed_sessions())
    if not numbers:
        print("[stage1] ERROR: no sessions found.", file=sys.stderr)
        return 1

    failed: list[int] = []
    for number in numbers:
        print(f"\n{'='*60}", flush=True)
        try:
            filter_session(number, args.family)
        except Exception as exc:
            C.log("stage1", "ERROR", f"P{number}: {exc}")
            failed.append(number)

    if failed:
        C.log("stage1", "ERROR", f"failed: {['P' + str(n) for n in failed]}")
        return 1
    C.log("stage1", "done", "Filter columns written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

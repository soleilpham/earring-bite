"""
Stage 1 — combine sensor data with the log, then resample onto the earring clock.

Two families, built side by side from the same raw sensor files and the same
stage-0 activity log:

  in-meal   `[first food start - 30 s, last food end]`
            -> P#_<device>_data_and_log.txt  -> P#_<device>_resampled.txt
  outside   `(start outside, end outside]`, i.e. from the first sample strictly
            after `start outside`
            -> P#_<device>_outside_data.txt  -> P#_<device>_outside_resampled.txt

Both label the same way: the name of the interval a sample falls in (a food for
the study, the participant's own bout name for the tail), or `idle`. The two
windows are disjoint and together cover the whole recording.

Steps:
  1. combine  — label each raw row against the log and trim to the family's
                window (combine.py / outside.py).
  2. resample — recompute unix_ms/datetime from earring_ms via a per-segment
                linear fit. No grid, no interpolation (resample.py).
  3. filter   — optional: append 4 baseline-wander/heartbeat-removed PPG columns
                to both families (add_filter.py). Off unless --filter is given.

Stage 1 writes no statistics and no README.

Usage:
  python -m pipeline.stage1_resample.main                  # all sessions
  python -m pipeline.stage1_resample.main 2 3              # participants 2 and 3
  python -m pipeline.stage1_resample.main 3 --steps combine
  python -m pipeline.stage1_resample.main --family meal    # skip the outside family
  python -m pipeline.stage1_resample.main --filter         # also run step 3
  python -m pipeline.stage1_resample.main 3 --clean-log    # ignore hand edits
"""
from __future__ import annotations
import argparse
import os
import sys

from .. import config as C
from ..stage0_clean.activity_log import describe, resolve_log
from .combine    import build_data_log
from .outside    import build_outside_data
from .resample   import resample_session
from .add_filter import filter_session


def _run_session(session_dir: str, number: int, steps: set[str],
                 families: set[str], prefer: str) -> None:
    out_dir = C.session_out_dir(number, C.paths.stage_1)
    os.makedirs(out_dir, exist_ok=True)
    C.log("stage1", "session", f"P{number}  ->  {out_dir}")

    if "combine" in steps:
        log_path = resolve_log(number, prefer)
        if log_path is None:
            raise RuntimeError("No activity log — run pipeline.stage0_clean.main first")
        C.log("stage1", "combine", f"P{number} log: {describe(log_path)}")
        if "meal" in families:
            build_data_log(session_dir, out_dir, log_path)
        if "outside" in families:
            build_outside_data(session_dir, out_dir, log_path)

    if "resample" in steps:
        if "meal" in families:
            resample_session(out_dir, number)
        if "outside" in families:
            resample_session(out_dir, number,
                             C.files.outside_data_suffix,
                             C.files.outside_resampled_suffix,
                             tag="resample-outside")

    if "filter" in steps:
        filter_session(number, families)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 1: label sensor rows against the log and resample "
                    "onto the earring clock.")
    ap.add_argument("sessions", nargs="*",
                    help="Participant numbers or Study_data_P# names (default: all).")
    ap.add_argument("--steps", nargs="+", choices=["combine", "resample", "filter"],
                    default=["combine", "resample"],
                    help="Steps to run (default: combine resample).")
    ap.add_argument("--family", nargs="+", choices=["meal", "outside"],
                    default=["meal", "outside"],
                    help="Which family to build (default: both).")
    ap.add_argument("--filter", action="store_true",
                    help="Also run the optional filter step, appending the 4 PPG "
                         "filter columns. Same as adding `filter` to --steps.")
    ap.add_argument("--clean-log", action="store_true",
                    help="Read stage 0's generated P#_clean_activity_log.txt "
                         "instead of the hand-edited _edit copy.")
    args  = ap.parse_args(argv)
    steps = set(args.steps) | ({"filter"} if args.filter else set())

    sessions = C.get_sessions(args.sessions or None)
    if not sessions:
        print("[stage1] ERROR: no sessions found.", file=sys.stderr)
        return 1

    failed: list[int] = []
    for session_dir, number in sessions:
        print(f"\n{'='*60}", flush=True)
        try:
            _run_session(session_dir, number, steps, set(args.family),
                         prefer="clean" if args.clean_log else "edit")
        except Exception as exc:
            C.log("stage1", "ERROR", f"P{number}: {exc}")
            failed.append(number)

    print(f"\n{'='*60}", flush=True)
    if failed:
        C.log("stage1", "ERROR", f"{len(failed)} failed: {['P' + str(n) for n in failed]}")
        return 1
    C.log("stage1", "done", f"All {len(sessions)} session(s) completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

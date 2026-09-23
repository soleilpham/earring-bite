"""Dataset: the six food bouts, CONTINUOUS.

One npz per (participant, food): the whole eating interval as one continuous
50 Hz record, both earrings on a shared axis, with the chew events on that same
axis. Nothing is windowed — this is the input for bout-level analysis, where an
arbitrary window boundary would cut a natural chewing bout in half.

Path through stage 2:  resampled -> align -> chew -> npz
(no window step, and no label step: the labels a consumer wants are derived from
`chew_times_ms` on whatever segmentation that consumer chooses.)

Output per entry:

    time_ms        (n,)  float64   unix ms, one per 50 Hz grid point
    R_<channel>    (n,)  float32   right earring
    L_<channel>    (n,)  float32   left earring (all-NaN if it never recorded)
    chew_times_ms  (k,)  float64   absolute unix ms of every chew in the bout
    meta           ()    json      offsets, provenance, coverage

Usage:
    python -m pipeline.stage2_dataset.session_data          # all participants
    python -m pipeline.stage2_dataset.session_data 2 7      # P2, P7
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

from .. import config as C
from ..stage0_clean.activity_log import read_intervals, resolve_log
from .align import taps
from .io import read_chew_ticks_s
from .manifest import merge as merge_manifest
from .record import align_lr, coverage, load_earrings, make_grid, place_on_grid


def build_session(number: int, out_root: str, annotations: dict,
                  stage1_root: str, ticks_root: str,
                  filtered: str = "auto") -> list[dict]:
    """Every food entry for one participant. Returns the manifest rows."""
    sess       = C.session_name(number)
    sdir       = os.path.join(stage1_root, sess)
    stage1_dir = os.path.join(sdir, C.paths.stage_1)
    tick_dir   = os.path.join(ticks_root, sess)

    log = resolve_log(number, session_dir=sdir)
    if not log:
        print(f"  {sess}: no activity log — run stage 0")
        return []
    intervals = [iv for iv in read_intervals(log) if iv[0] in C.files.foods]
    if not intervals:
        print(f"  {sess}: no food intervals — skipped")
        return []

    right, left, channels, labels, suffix = load_earrings(number, "meal",
                                                          stage1_dir, filtered)
    if right is None:
        print(f"  {sess}: no right-earring *{suffix} — run stage 1")
        return []

    spans = [(a, b) for _, a, b in intervals]
    applied, lr_meta = align_lr(right, left, spans)
    print(f"  {sess}: {len(channels)} ch/side  L->R "
          f"{lr_meta['lr_lag_applied_ms']:+.0f}ms [{lr_meta['lr_lag_source']}]")

    os.makedirs(out_root, exist_ok=True)
    rows = []
    for food, a, b in intervals:
        offset = taps.offset_for_food(
            sess, food, annotations, right["unix_ms"],
            (right["acc_x"], right["acc_y"], right["acc_z"]), a)
        tick_path = os.path.join(tick_dir, f"P{number}_{food}.txt")
        if offset is None or not os.path.isfile(tick_path):
            print(f"    {food:9s} no tap annotation or chew ticks — skipped")
            continue

        grid = make_grid(a, b)
        data, _ = place_on_grid(grid, right, left, channels, labels, applied)
        cov_r, cov_l = coverage(grid, right, left, applied)

        chews = taps.chew_events_ms(read_chew_ticks_s(tick_path), a,
                                    offset["audio_offset_s"], a, b)

        meta = dict(session=sess, participant=f"P{number}", food=food,
                    source=suffix, channels=list(channels),
                    start_ms=int(a), end_ms=int(b),
                    duration_s=round((b - a) / 1000.0, 1),
                    n_samples=len(grid), fs=C.stage2.fs,
                    n_chews=int(len(chews)),
                    coverage_R=round(float(cov_r.mean()), 4),
                    coverage_L=round(float(cov_l.mean()), 4),
                    **offset, **lr_meta)

        np.savez_compressed(os.path.join(out_root, f"{sess}__{food}.npz"),
                            time_ms=grid,
                            chew_times_ms=chews.astype(np.float64),
                            **data, meta=json.dumps(meta))
        rows.append(meta)
        flag = "  [NEEDS_REVIEW]" if meta["needs_review"] else ""
        print(f"    {food:9s} {meta['duration_s']:6.1f}s  {meta['n_chews']:4d} chews  "
              f"offset {meta['audio_offset_s']:+8.3f}s "
              f"({meta['audio_offset_source']}){flag}")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="participant numbers, e.g. 2 7")
    ap.add_argument("--stage1-root", default=C.paths.outputs,
                    help="root holding Study_data_P#/stage_0 and /stage_1")
    ap.add_argument("--ticks-root", default=C.paths.data,
                    help="root holding Study_data_P#/P#_<food>.txt chew ticks")
    ap.add_argument("--raw-root", default=None,
                    help="one directory holding BOTH of the above (bundled layout)")
    ap.add_argument("--taps", default=None, help="tap_annotations.json")
    ap.add_argument("--filtered", choices=["auto", "yes", "no"], default="auto",
                    help="use stage 1's *_with_filter files (default: auto)")
    ap.add_argument("--out", default=None, help="output directory")
    args = ap.parse_args(argv)

    stage1_root = args.raw_root or args.stage1_root
    ticks_root  = args.raw_root or args.ticks_root
    out_root    = args.out or os.path.join(C.paths.outputs, C.stage2.session_dir)

    tap_path = args.taps
    if tap_path is None and args.raw_root:
        bundled = os.path.join(args.raw_root, "tap_annotations.json")
        tap_path = bundled if os.path.isfile(bundled) else None
    annotations = taps.load_annotations(tap_path)
    print(f"tap annotations: {tap_path or C.stage2.tap_annotations} "
          f"({len(annotations)} entries)" if annotations
          else "WARNING: no tap_annotations.json found")

    numbers = ([n for _, n in C.get_sessions(args.sessions)] if args.sessions
               else C.get_processed_sessions(stage1_root))

    rows = []
    for n in numbers:
        rows += build_session(n, out_root, annotations, stage1_root, ticks_root,
                              args.filtered)
    if rows:
        allrows = merge_manifest(out_root, rows)
        print(f"\n{len(rows)} entries this run | manifest now {len(allrows)} entries | "
              f"{sum(r['duration_s'] for r in allrows)/60:.0f} min | "
              f"{sum(r['n_chews'] for r in allrows):,} chews\n-> {out_root}")
    else:
        print("\nNothing written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

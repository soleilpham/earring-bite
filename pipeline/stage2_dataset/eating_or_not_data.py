"""Dataset: the meal session, WINDOWED — eating vs not eating.

Covers the WHOLE recording up to the post-session tail: from the first raw
sensor sample the participant's earrings produced to the last one before
`start outside`, INCLUDING every idle stretch between food bouts and the whole
lead-in before the first bout. That inclusion is the point: `session_data`
writes only the bouts, so a model trained on it has never seen a person sitting
at the table not eating — its only negatives are within-meal pauses, and it
inherits both a false class prior and a false idea of what "not eating" looks
like.

Stage 1 already carved exactly this span (see stage1_resample/combine.py), so
the span is taken from the resampled file's own extent rather than recomputed
from the activity log. The grid is trimmed to the RIGHT earring's extent, which
changes nothing: the right earring is the reference device, so a window outside
its coverage is dropped by the completeness rule anyway, and on the sessions
whose left earring holds days of unrelated pre-study recording (P4) the trim is
the difference between a grid of hours and a grid of days.

Path through stage 2:  resampled -> align -> window -> chew -> label -> npz

The eating label comes from the chews (label.py's bin-coverage rule): no chews
is not-eating, chews spread through the window is eating, chews bunched into a
burst is partial. Idle stretches simply have no chews and fall out as 0.

One caveat comes with the lead-in: the three calibration taps live in it, and a
deliberate finger-tap on the earring is a distinctive transient. Windows over
the taps are labelled not-eating and are genuinely not eating, but they are not
representative of idle time.

Usage:
    python -m pipeline.stage2_dataset.eating_or_not_data --window-s 4
    python -m pipeline.stage2_dataset.eating_or_not_data 2 7 --window-s 8
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np

from .. import config as C
from ..stage0_clean.activity_log import read_intervals, resolve_log
from .align import taps
from .io import read_chew_ticks_s
from .manifest import merge as merge_manifest
from .record import (DT_MS, align_lr, coverage, load_earrings, make_grid,
                     place_on_grid)
from .windowed import estimate_gb, size_dir, write_entry


def build_session(number: int, out_root: str, window_s: int, annotations: dict,
                  stage1_root: str, ticks_root: str, filtered: str = "auto"):
    sess       = C.session_name(number)
    sdir       = os.path.join(stage1_root, sess)
    stage1_dir = os.path.join(sdir, C.paths.stage_1)
    tick_dir   = os.path.join(ticks_root, sess)

    log = resolve_log(number, session_dir=sdir)
    if not log:
        print(f"  {sess}: no activity log — run stage 0")
        return None
    intervals = [iv for iv in read_intervals(log) if iv[0] in C.files.foods]
    if not intervals:
        print(f"  {sess}: no food intervals — skipped")
        return None

    right, left, channels, labels, suffix = load_earrings(number, "meal",
                                                          stage1_dir, filtered)
    if right is None:
        print(f"  {sess}: no right-earring *{suffix} — run stage 1")
        return None

    spans = [(a, b) for _, a, b in intervals]
    applied, lr_meta = align_lr(right, left, spans)

    # One grid over the whole recording stage 1 kept for this participant:
    # its first sample through its last, the span from the first raw sample to
    # `start outside`. Bounded by the right earring — see the module docstring.
    a0 = float(np.min(right["unix_ms"]))
    b1 = float(np.max(right["unix_ms"])) + DT_MS
    grid = make_grid(a0, b1)
    data, grid_labels = place_on_grid(grid, right, left, channels, labels, applied)
    cov_r, cov_l = coverage(grid, right, left, applied)

    # Every food's chews on the one shared axis, each with its own offset.
    chews, per_food = [], []
    for food, a, b in intervals:
        offset = taps.offset_for_food(
            sess, food, annotations, right["unix_ms"],
            (right["acc_x"], right["acc_y"], right["acc_z"]), a)
        tick_path = os.path.join(tick_dir, f"P{number}_{food}.txt")
        if offset is None or not os.path.isfile(tick_path):
            per_food.append(dict(food=food, n_chews=0, audio_offset_source="missing"))
            continue
        cm = taps.chew_events_ms(read_chew_ticks_s(tick_path), a,
                                 offset["audio_offset_s"], a, b)
        chews.append(cm)
        per_food.append(dict(food=food, n_chews=int(len(cm)), **offset))
    chew_events = np.concatenate(chews) if chews else np.zeros(0)

    # A meal session with no chew events at all means the GROUND TRUTH IS
    # MISSING, not that the participant never chewed -- in practice, that
    # tap_annotations.json has no entry for this session yet. Building it anyway
    # is silent corruption of the worst kind: label.from_chews scores every
    # window 0, so the participant enters the dataset as 100% "not eating" and
    # shifts the class balance, with nothing in the output to say so. Refuse it,
    # the same way stage 1 refuses a clock slope it cannot identify.
    if len(chew_events) == 0:
        missing = [f["food"] for f in per_food
                   if f.get("audio_offset_source") == "missing"]
        print(f"  {sess}: REFUSED -- 0 chew events over {len(intervals)} food "
              f"bout(s); every window would be labelled not-eating.\n"
              f"    no tap annotation for: {', '.join(missing) or 'all foods'}\n"
              f"    annotate at /get-tap-data, then re-run this participant.")
        return None

    idle = int((grid_labels == C.IDLE_LABEL).sum())
    print(f"  {sess}: {(b1-a0)/60_000:.1f} min span  {len(channels)} ch/side  "
          f"idle {idle/len(grid)*100:.1f}%  {len(chew_events):,} chews  "
          f"L->R {lr_meta['lr_lag_applied_ms']:+.0f}ms [{lr_meta['lr_lag_source']}]  "
          f"~{estimate_gb(len(grid), len(channels), window_s):.2f} GB")

    meta = dict(session=sess, participant=f"P{number}", source=suffix,
                channels=list(channels), start_ms=int(a0), end_ms=int(b1),
                duration_s=round((b1 - a0) / 1000.0, 1), fs=C.stage2.fs,
                n_grid=len(grid), n_idle_grid=idle,
                frac_idle=round(idle / len(grid), 4),
                foods=[f for f, _, _ in intervals], per_food=per_food,
                coverage_R=round(float(cov_r.mean()), 4),
                coverage_L=round(float(cov_l.mean()), 4), **lr_meta)

    return write_entry(out_root, sess, window_s, grid, data, grid_labels,
                       cov_r, chew_events, "chews", meta,
                       cov_l=cov_l if left is not None else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="participant numbers, e.g. 2 7")
    ap.add_argument("--window-s", type=int, default=C.stage2.default_window_s,
                    choices=C.stage2.window_sizes_s,
                    help="window length in seconds (step is always 1 s)")
    ap.add_argument("--stage1-root", default=C.paths.outputs)
    ap.add_argument("--ticks-root", default=C.paths.data)
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--taps", default=None)
    ap.add_argument("--filtered", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    stage1_root = args.raw_root or args.stage1_root
    ticks_root  = args.raw_root or args.ticks_root
    out_root    = args.out or os.path.join(C.paths.outputs, C.stage2.eating_or_not_dir)
    annotations = taps.load_annotations(args.taps)

    numbers = ([n for _, n in C.get_sessions(args.sessions)] if args.sessions
               else C.get_processed_sessions(stage1_root))

    rows = [r for r in (build_session(n, out_root, args.window_s, annotations,
                                      stage1_root, ticks_root, args.filtered)
                        for n in numbers) if r]
    if rows:
        d = size_dir(out_root, args.window_s)
        allrows = merge_manifest(d, rows)
        print(f"\n{len(rows)} participant(s) this run | manifest now {len(allrows)} | "
              f"{sum(r['n_windows'] for r in allrows):,} windows\n-> {d}")
    else:
        print("\nNothing written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

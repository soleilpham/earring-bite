"""Dataset: the post-session tail, WINDOWED — eating vs not eating in the wild.

Where `eating_or_not_data` covers the controlled meal session, this covers the
hours afterwards: the participant wearing the earrings through an ordinary day,
which is where a real eating detector actually has to work. This is the
evaluation set the whole outside family exists for.

Path through stage 2:  outside_resampled -> align -> window -> chew -> label -> npz

WHY THE LABEL COMES FROM THE LOG, NOT THE CHEWS
-----------------------------------------------
There is no audio recording of these hours, so no chew ticks exist for them and
the chew step legitimately attaches nothing. Running label.py's chew rule here
would score every window 0 and silently erase the hand-marked bouts — so this
family labels from the activity log instead: a window whose modal label is a
bout name is eating (1), `idle` is not (0). There is no partial class, because
the log records that a meal was happening, not how continuously.

That also means "eating" here is the participant's own word for it. An unclosed
`start x` in the log covers one hour by stage 1's rule — "potentially eating" is
the honest reading of a 1.

The LEFT<->RIGHT alignment is estimated over the labelled bouts only: those are
the stretches where the earrings are demonstrably on-body and there is a pulse
to correlate at all. Off-body PPG has none.

Usage:
    python -m pipeline.stage2_dataset.outside_data --window-s 4
    python -m pipeline.stage2_dataset.outside_data 2 7 --window-s 8
    python -m pipeline.stage2_dataset.outside_data 7 --lr-lag-ms -366
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np

from .. import config as C
from ..stage0_clean.activity_log import resolve_log
from ..stage1_resample.outside import parse_bouts
from ..stage0_clean.activity_log import read_outside_window
from .manifest import merge as merge_manifest
from .record import align_lr, coverage, load_earrings, make_grid, place_on_grid
from .windowed import estimate_gb, size_dir, write_entry


def build_session(number: int, out_root: str, window_s: int, stage1_root: str,
                  filtered: str = "auto", lr_lag_override=None,
                  max_gb: float | None = None):
    sess       = C.session_name(number)
    sdir       = os.path.join(stage1_root, sess)
    stage1_dir = os.path.join(sdir, C.paths.stage_1)

    log = resolve_log(number, session_dir=sdir)
    if not log:
        print(f"  {sess}: no activity log — run stage 0")
        return None
    window = read_outside_window(log)
    if window is None:
        print(f"  {sess}: no '{C.stage0.outside_label}' interval in the log — skipped")
        return None
    win_start, win_end = window
    bouts = parse_bouts(log, win_start, win_end)

    right, left, channels, labels, suffix = load_earrings(number, "outside",
                                                          stage1_dir, filtered)
    if right is None:
        print(f"  {sess}: no right-earring *{suffix} — run stage 1")
        return None

    a = win_start
    b = win_end if win_end is not None else float(max(
        right["unix_ms"][-1], left["unix_ms"][-1] if left is not None else 0))

    # Lag is measured over the labelled bouts only — see the module docstring.
    spans = [(s, e) for _, s, e, _ in bouts]
    applied, lr_meta = align_lr(right, left, spans, lr_lag_override,
                                min_span_s=C.stage2.min_lag_segment_s)

    grid = make_grid(a, b)
    if len(grid) == 0:
        print(f"  {sess}: empty outside window — skipped")
        return None

    gb = estimate_gb(len(grid), len(channels), window_s)
    if max_gb is not None and gb > max_gb:
        print(f"  {sess}: projected ~{gb:.1f} GB > --max-gb {max_gb} — skipped")
        return None

    data, grid_labels = place_on_grid(grid, right, left, channels, labels, applied)
    cov_r, cov_l = coverage(grid, right, left, applied)

    n_bout = int((grid_labels != C.IDLE_LABEL).sum())
    print(f"  {sess}: {(b-a)/3.6e6:.1f} h  {len(channels)} ch/side  "
          f"{len(bouts)} bout(s)  coverage R {cov_r.mean():.0%}  "
          f"L->R {lr_meta['lr_lag_applied_ms']:+.0f}ms [{lr_meta['lr_lag_source']}]  "
          f"~{gb:.2f} GB")

    meta = dict(session=sess, participant=f"P{number}", source=suffix,
                channels=list(channels), start_ms=int(a), end_ms=int(b),
                duration_h=round((b - a) / 3.6e6, 2),
                outside_closed=win_end is not None,
                fs=C.stage2.fs, n_grid=len(grid),
                n_bout_grid=n_bout, frac_bout=round(n_bout / len(grid), 4),
                n_bouts=len(bouts),
                n_bouts_unclosed=sum(1 for x in bouts if not x[3]),
                open_end_ms=C.stage1.open_end_ms,
                bouts=[dict(name=n, start_ms=int(s), end_ms=int(e), closed=bool(cl),
                            duration_min=round((e - s) / 60_000, 1))
                       for n, s, e, cl in bouts],
                coverage_R=round(float(cov_r.mean()), 4),
                coverage_L=round(float(cov_l.mean()), 4), **lr_meta)

    # No chew ground truth exists for the tail — see the module docstring.
    return write_entry(out_root, f"{sess}__{C.stage0.outside_label}", window_s,
                       grid, data, grid_labels, cov_r, np.zeros(0), "log", meta,
                       cov_l=cov_l if left is not None else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="participant numbers, e.g. 2 7")
    ap.add_argument("--window-s", type=int, default=C.stage2.default_window_s,
                    choices=C.stage2.window_sizes_s,
                    help="window length in seconds (step is always 1 s)")
    ap.add_argument("--stage1-root", default=C.paths.outputs)
    ap.add_argument("--filtered", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--lr-lag-ms", type=float, default=None,
                    help="apply this LEFT->RIGHT offset instead of estimating it "
                         "(per-participant; name exactly one session)")
    ap.add_argument("--max-gb", type=float, default=None,
                    help="skip a participant whose window arrays would exceed this")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    out_root = args.out or os.path.join(C.paths.outputs, C.stage2.outside_dir)
    numbers  = ([n for _, n in C.get_sessions(args.sessions)] if args.sessions
                else C.get_processed_sessions(args.stage1_root))
    if args.lr_lag_ms is not None and len(numbers) > 1:
        print("ERROR: --lr-lag-ms is per-participant; name exactly one session.",
              file=sys.stderr)
        return 1

    rows = [r for r in (build_session(n, out_root, args.window_s, args.stage1_root,
                                      args.filtered, args.lr_lag_ms, args.max_gb)
                        for n in numbers) if r]
    if rows:
        d = size_dir(out_root, args.window_s)
        allrows = merge_manifest(d, rows)
        n_win = sum(r["n_windows"] for r in allrows)
        n_eat = sum(r["label_counts"].get(str(C.stage2.label_eating),
                                          r["label_counts"].get(C.stage2.label_eating, 0))
                    for r in allrows)
        print(f"\n{len(rows)} participant(s) this run | manifest now {len(allrows)} | "
              f"{n_win:,} windows | {n_eat:,} labelled eating ({n_eat/n_win:.1%})\n-> {d}")
    else:
        print("\nNothing written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

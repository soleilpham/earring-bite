"""
Stage 2 — align the chew ground truth to the sensors, then build a dataset.

Alignment runs first and is shared by every dataset (see align/):

    audio --[3 calibration taps]--> RIGHT earring --[PPG heartbeat]--> LEFT earring

The chew ticks live in the contact-mic audio clock. `web_app/tap_annotations.json`
carries one offset per (session, food), measured against the RIGHT earring — the
taps are struck on that earring and there is no left-ear offset in the file at
all. Once a chew has an absolute unix_ms it applies to both earrings, and the
left is brought onto the right's axis by cross-correlating the two PPG
heartbeats. So the left earring ends up with the chew ground truth too, by way
of the right.

    tap_annotations.json is produced by the /get-tap-data web UI, which reads
    stage 1's resampled data and the audio. That is a MANUAL step between stage
    1 and stage 2, not something this stage runs.

Three datasets come out of that aligned record:

  session        the six food bouts, CONTINUOUS         -> session_dataset_v2/
                 resampled -> align -> chew -> npz
  eating_or_not  the whole meal session, WINDOWED       -> eating_or_not_windows_v2/
                 resampled -> align -> window -> chew -> label -> npz
  outside        the post-session tail, WINDOWED        -> outside_windows_v2/
                 outside_resampled -> align -> window -> chew -> label -> npz

The two windowed datasets take `--window-s` from 3, 4, 5, 8, 12 or 16 with a
1 s step. ONE SIZE PER RUN: at step 1 s a 16 s window stores every sample
sixteen times, so building all six at once costs 48x the data for no new
information.

Usage:
  python -m pipeline.stage2_dataset.main                        # all 3, window 4 s
  python -m pipeline.stage2_dataset.main --datasets session
  python -m pipeline.stage2_dataset.main --datasets eating_or_not --window-s 8
  python -m pipeline.stage2_dataset.main 2 7 --window-s 12
  python -m pipeline.stage2_dataset.main --datasets outside --window-s 16 --max-gb 4

Each dataset is also runnable on its own, with more options:
  python -m pipeline.stage2_dataset.session_data 2
  python -m pipeline.stage2_dataset.eating_or_not_data --window-s 5
  python -m pipeline.stage2_dataset.outside_data 7 --lr-lag-ms -366
"""
from __future__ import annotations
import argparse
import sys

from .. import config as C
from . import eating_or_not_data, outside_data, session_data

_DATASETS = ("session", "eating_or_not", "outside")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="participant numbers (default: all)")
    ap.add_argument("--datasets", nargs="+", choices=_DATASETS, default=list(_DATASETS),
                    help="which datasets to build (default: all three)")
    ap.add_argument("--window-s", type=int, default=C.stage2.default_window_s,
                    choices=C.stage2.window_sizes_s,
                    help="window length for the two windowed datasets (step 1 s)")
    ap.add_argument("--filtered", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--max-gb", type=float, default=None,
                    help="skip a participant whose window arrays would exceed this")
    args = ap.parse_args(argv)

    common = list(args.sessions) + ["--filtered", args.filtered]
    win    = ["--window-s", str(args.window_s)]
    maxgb  = ["--max-gb", str(args.max_gb)] if args.max_gb is not None else []

    rc = 0
    for name in args.datasets:
        print(f"\n{'='*60}\n[stage2] {name}\n{'='*60}", flush=True)
        if name == "session":
            rc |= session_data.main(common)
        elif name == "eating_or_not":
            rc |= eating_or_not_data.main(common + win)
        else:
            rc |= outside_data.main(common + win + maxgb)
    return rc


if __name__ == "__main__":
    sys.exit(main())

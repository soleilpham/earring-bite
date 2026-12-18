"""
Stage 0 — clean the activity log.

Reads the raw study recordings under `data/raw_data/Study_data_P#/` and produces, in
`data/processed_data/Study_data_P#/stage_0/`:

  P#_clean_activity_log.txt       The session itself: every food normalised to
                                  "<action> <food>" and validated as exactly one
                                  consecutive (start, end) pair per food.
                                  Regenerated from raw on every run.

  P#_clean_activity_log_edit.txt  The same lines, plus a seeded
                                  `start outside` / `end outside` pair spanning
                                  the last food's end to the last raw sensor
                                  sample, plus every raw activity_log.txt line
                                  recorded after the last food bout, verbatim,
                                  in timestamp order. THIS is the file stages 1
                                  and 2 read, and the file you edit by hand — so
                                  it is written once and never overwritten.
                                  `--regenerate-edit` rebuilds it.

The seeded `outside` interval is what makes the post-session tail reachable:
stage 1 builds its entire outside family from it, and that family is the
evaluation set for eating-or-not. The automatic `end outside` runs to the last
sample and cannot tell when the earrings came off, so pull it back by hand or
cap it with `--outside-max-min`.

The post-session lines arrive as the participant typed them. Turning the ones
that matter into `start <label>` / `end <label>` pairs is the manual step;
stage 1 then labels those rows with the bout's own name, and anything left as
free text stays inert.

Usage:
  python -m pipeline.stage0_clean.main                    # all sessions
  python -m pipeline.stage0_clean.main 2 3                # participants 2 and 3
  python -m pipeline.stage0_clean.main 2 --regenerate-edit
  python -m pipeline.stage0_clean.main --outside-max-min 45
"""
from __future__ import annotations
import argparse
import os
import sys

from .. import config as C
from .check_and_clean import validate_log
from .edit_log        import write_edit_log


def _run_session(session_dir: str, number: int, regenerate: bool,
                 outside_max_ms: int | None = None) -> None:
    out_dir = C.session_out_dir(number, C.paths.stage_0)
    os.makedirs(out_dir, exist_ok=True)
    C.log("stage0", "session", f"P{number}  ->  {out_dir}")

    if not validate_log(session_dir, out_dir):
        raise RuntimeError("Activity log validation failed")
    write_edit_log(session_dir, out_dir, regenerate=regenerate,
                   outside_max_ms=outside_max_ms)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 0: normalise, validate and extend the activity log.")
    ap.add_argument("sessions", nargs="*",
                    help="Participant numbers or Study_data_P# names (default: all).")
    ap.add_argument("--regenerate-edit", action="store_true",
                    help="Rebuild P#_clean_activity_log_edit.txt from scratch, "
                         "DISCARDING any hand edits in it.")
    ap.add_argument("--outside-max-min", type=float, default=None,
                    help="Cap the seeded `outside` window at this many minutes "
                         "instead of running it to the last sensor sample. Only "
                         "applies when the _edit log is (re)generated.")
    args = ap.parse_args(argv)
    outside_max_ms = (None if args.outside_max_min is None
                      else int(args.outside_max_min * 60_000))

    sessions = C.get_sessions(args.sessions or None)
    if not sessions:
        print("[stage0] ERROR: no sessions found.", file=sys.stderr)
        return 1

    failed: list[int] = []
    for session_dir, number in sessions:
        print(f"\n{'='*60}", flush=True)
        try:
            _run_session(session_dir, number, args.regenerate_edit, outside_max_ms)
        except Exception as exc:
            C.log("stage0", "ERROR", f"P{number}: {exc}")
            failed.append(number)

    print(f"\n{'='*60}", flush=True)
    if failed:
        C.log("stage0", "ERROR", f"{len(failed)} failed: {['P' + str(n) for n in failed]}")
        return 1
    C.log("stage0", "done", f"All {len(sessions)} session(s) completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

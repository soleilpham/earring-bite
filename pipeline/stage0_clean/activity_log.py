"""Resolve which activity log a later stage should read, and read it.

Stage 0 is the only stage that BUILDS an activity log, so it is also the only
place that knows where one lives and which of the two variants wins. Stages 1
and 2 both import from here rather than each re-deriving the path — that
duplication is what let the old pipeline's three copies drift apart.

Two variants sit in `data/processed_data/<session>/stage_0/`:

    P#_clean_activity_log.txt        generated, rewritten every run
    P#_clean_activity_log_edit.txt   hand-edited, carries the `outside` window

The edited one wins whenever it is present, because editing it is the point.
`prefer="clean"` skips it, which is how `--clean-log` asks for the untouched
generated log.
"""
from __future__ import annotations
import os

from .. import config as C

_MIN_FIELDS = 3   # timestamp, datetime, "<action> <name>"


def resolve_log(number: int, prefer: str = "edit",
                session_dir: str | None = None) -> str | None:
    """Path of the activity log for one session, or None if there isn't one.

    `session_dir` overrides the location for callers that take their own output
    root on the command line (stage 2's --raw-root). `stage_1` is searched after
    `stage_0` so sessions processed by the older pipeline, which wrote the clean
    log into stage_1, still resolve.
    """
    session_dir = session_dir or os.path.join(C.paths.outputs, C.session_name(number))
    suffixes = ([C.files.edit_log_suffix] if prefer == "edit" else []) + \
               [C.files.clean_log_suffix]
    for suffix in suffixes:
        for stage in (C.paths.stage_0, C.paths.stage_1):
            path = os.path.join(session_dir, stage, f"P{number}{suffix}")
            if os.path.exists(path):
                return path
    return None


def describe(path: str) -> str:
    """`stage_0/P2_clean_activity_log_edit.txt` — enough to see which log won."""
    return os.path.join(os.path.basename(os.path.dirname(path)),
                        os.path.basename(path))


def read_intervals(path: str) -> list[tuple[str, int, int]]:
    """Every `start <name>` / `end <name>` pair -> [(name, start_ms, end_ms)].

    Sorted by start. A `start` is matched to the NEXT `end` of the same name
    (FIFO), so `start,start,end` pairs the first start rather than silently
    dropping it. Lines the participant never turned into a start/end pair are
    inert: `P2 traveling` partitions to an action of `"P2"`, which is neither.

    Unclosed starts are NOT returned here — only stage 1's outside builder gives
    them a span, and it has its own rule for how long (`stage1.open_end_ms`).
    """
    pending: dict[str, list[int]] = {}
    out: list[tuple[str, int, int]] = []
    for line in _lines(path):
        ts, action, name = line
        if action == "start":
            pending.setdefault(name, []).append(ts)
        elif action == "end" and pending.get(name):
            out.append((name, pending[name].pop(0), ts))
    return sorted(out, key=lambda r: r[1])


def read_open_starts(path: str, after_ms: int = 0) -> list[tuple[str, int]]:
    """`start <name>` markers with no matching `end`, at or after `after_ms`."""
    pending: dict[str, list[int]] = {}
    for line in _lines(path):
        ts, action, name = line
        if action == "start":
            pending.setdefault(name, []).append(ts)
        elif action == "end" and pending.get(name):
            pending[name].pop(0)
    return sorted((name, ts) for name, starts in pending.items()
                  for ts in starts if ts >= after_ms)


def read_outside_window(path: str) -> tuple[int, int | None] | None:
    """`(start_ms, end_ms | None)` of the `outside` interval, or None if absent.

    `end_ms is None` means the log opened `outside` and never closed it — the
    caller runs to the last sensor sample. First `start` wins, last `end` wins.
    """
    start = end = None
    for ts, action, name in _lines(path):
        if name != C.stage0.outside_label:
            continue
        if action == "start" and start is None:
            start = ts
        elif action == "end":
            end = ts
    return None if start is None else (start, end)


def _lines(path: str):
    """Yield (timestamp_ms, action, name) for every parseable log line."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < _MIN_FIELDS:
                continue
            try:
                ts = int(parts[0])
            except ValueError:
                continue
            action, _, name = parts[2].partition(" ")
            yield ts, action, name

"""Outside family: label every post-session sensor row with its bout, or idle.

Where combine.py covers the study, this covers everything after it — the hours
the participant kept the earrings on and went about their day, which is the
evaluation set for eating-or-not. Stage 0's `_edit` log records it as

    ..., start outside            <- the tail begins here
    ..., start carrot             <- a bout the participant marked by hand
    ..., end carrot
    ..., end outside              <- optional; absent means "to end of file"

Output is one `P#_<device>_outside_data.txt` per earring, the same 11 columns as
`data_and_log.txt`, with the SAME label convention: the bout's own name inside a
hand-marked bout, `idle` everywhere else. (It used to be a binary 0/1 here and a
food name in the study family; one rule now covers both, and stage 2 is what
collapses a name to 1 and `idle` to 0.)

The window runs from the first sample STRICTLY AFTER `start outside` to
`end outside`, or to the last sensor sample when the log never closes it. That
"+1 sample" is what keeps this family disjoint from combine.py's: `start
outside` is seeded at the last food's `end`, which combine.py includes.

Two shapes of hand-marked bout are honoured:

  * `start x` and `end x`     -> `[start, end]` carries the name `x`.
  * `start x` with no `end x` -> the next `stage1.open_end_ms` (1 h) does.
    Participants reliably logged the beginning of a meal and forgot the end, so
    an unclosed marker means "a meal started here", and an hour is a generous
    but bounded stand-in for the bout.

Overlapping bouts (P2 logged five unclosed ones in one afternoon) are resolved
by first-start-wins, so a sample carries one name and never two. `outside`
itself never becomes a bout: it is the window, not an event.
"""
from __future__ import annotations
import bisect
import os

from .. import config as C
from ..stage0_clean.activity_log import (read_intervals, read_open_starts,
                                         read_outside_window)

# A raw sensor row: earring_ms, unix_ms, datetime, device, ppg_ir, ppg_green,
# acc_x, acc_y, acc_z, temperature. Rows are cut to exactly this many fields
# before the label is appended — P10's left earring ends mid-write, leaving a
# trailing comma that would otherwise append an 11th empty field and push the
# label into column 11, where stage 2 reads an empty string instead of a name.
_RAW_FIELDS = 10


def parse_bouts(log_path: str, window_start: int,
                window_end: int | None) -> list[tuple[str, int, int, bool]]:
    """Hand-marked bouts inside the outside window -> `[(name, s, e, closed)]`.

    Clipped to the window and returned in start order. An unclosed `start x`
    gets `stage1.open_end_ms` of span and `closed=False`.
    """
    bouts = [(name, s, e, True)
             for name, s, e in read_intervals(log_path)
             if name != C.stage0.outside_label and s >= window_start]
    bouts += [(name, s, s + C.stage1.open_end_ms, False)
              for name, s in read_open_starts(log_path, window_start)
              if name != C.stage0.outside_label]

    clipped = []
    for name, s, e, closed in sorted(bouts, key=lambda b: b[1]):
        e = e if window_end is None else min(e, window_end)
        if e > s:
            clipped.append((name, s, e, closed))
    return clipped


class _Labeller:
    """`label(ts)` -> the name of the bout containing ts, else `idle`.

    Bouts are flattened first so overlaps cannot double-label: a later bout that
    starts inside an earlier one is truncated to begin where the earlier ends.
    First start wins, which is the only ordering the log actually justifies.
    """

    def __init__(self, bouts: list[tuple[str, int, int, bool]]):
        flat: list[tuple[int, int, str]] = []
        for name, s, e, _ in bouts:
            if flat and s <= flat[-1][1]:
                s = flat[-1][1] + 1
                if s >= e:
                    continue
            flat.append((s, e, name))
        self._starts = [s for s, _, _ in flat]
        self._spans  = flat

    def __call__(self, ts: int) -> str:
        i = bisect.bisect_right(self._starts, ts) - 1
        if i < 0 or ts > self._spans[i][1]:
            return C.IDLE_LABEL
        return self._spans[i][2]


def build_outside_data(session_dir: str, out_dir: str, log_path: str) -> list[str]:
    """Write `P#_<device>_outside_data.txt` for every earring; return the paths.

    Returns `[]` (with a log line) when the activity log has no `start outside`
    — a session whose tail was never marked simply has no outside family.
    """
    number = C.session_number(session_dir)
    window = read_outside_window(log_path)
    if window is None:
        C.log("stage1", "outside",
              f"P{number} SKIP — no '{C.stage0.outside_label}' interval in the log")
        return []

    start, end = window
    bouts = parse_bouts(log_path, start, end)
    label = _Labeller(bouts)

    open_n = sum(1 for b in bouts if not b[3])
    C.log("stage1", "outside",
          f"P{number} window {start} -> {end if end is not None else 'EOF'}; "
          f"{len(bouts)} bout(s)"
          + (f" ({open_n} unclosed -> {C.stage1.open_end_ms // 60_000} min each)"
             if open_n else ""))
    for name, s, e, closed in bouts:
        C.log("stage1", "outside", f"  {name}: {s} -> {e} ({(e - s) / 60_000:.1f} min"
                                   f"{'' if closed else ', unclosed'})")

    written: list[str] = []
    for sensor_file in C.files.sensor_files:
        data_path = os.path.join(session_dir, sensor_file)
        if not os.path.exists(data_path):
            continue
        device   = sensor_file.removesuffix("_data.txt")
        out_path = os.path.join(out_dir, f"P{number}_{device}{C.files.outside_data_suffix}")
        n_rows = n_bout = n_malformed = 0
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
                # STRICTLY after `start outside`: that instant is the last food's
                # `end`, which the in-meal family already owns.
                if ts <= start or (end is not None and ts > end):
                    continue
                lab = label(ts)
                n_rows += 1
                n_bout += lab != C.IDLE_LABEL
                out_fh.write(",".join(parts[:_RAW_FIELDS]) + f", {lab}\n")
        C.log("stage1", "outside", f"P{number}/{device} -> {os.path.basename(out_path)} "
                                   f"({n_rows:,} rows, {n_bout:,} in a bout"
                                   + (f", {n_malformed} malformed row(s) skipped"
                                      if n_malformed else "") + ")")
        written.append(out_path)
    return written

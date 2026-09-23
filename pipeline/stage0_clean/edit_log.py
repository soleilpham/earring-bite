"""Write the hand-editable activity log: the session, plus everything after it.

`activity_log.txt` mixes the six study food bouts in with free-text notes the
participant made for the rest of the recording (`P2 reading`, `P2 traveling`,
`P2 start eat roasted carrots`). The clean log keeps only the validated food
bouts, which is what the chew aligner needs — but it throws away the only record
of what happened during the hours of sensor data that follow.

So stage 0 writes two files:

    P#_clean_activity_log.txt        the session — six foods, nothing else.
                                     Regenerated from scratch on every run.
    P#_clean_activity_log_edit.txt   those lines, plus a seeded
                                     `start outside` / `end outside` pair
                                     spanning the last food's end to the last
                                     raw sensor sample, plus every raw log line
                                     timestamped after the last food bout,
                                     verbatim, in timestamp order.

The seeded `outside` pair is what makes the tail reachable at all: stage 1
builds its post-session dataset from that interval, so a session where nobody
wrote one by hand simply had those hours discarded (P11: 4 h / 218k samples).
The automatic `end outside` is only a starting point — it runs to the last
sample and cannot tell when the earrings came off — so pull it back by hand,
or cap it with `--outside-max-min`.

The `_edit` copy is what stage 1 reads, and it is **written once and never
overwritten** — its whole purpose is to be corrected by hand. The post-session
lines arrive as the participant typed them; turning the ones that matter into
proper `start <label>` / `end <label>` pairs is the manual step, and stage 1
then treats them exactly like the study's own food bouts.

Everything that is not a `start <x>` / `end <x>` pair is inert: stage 1 and
stage 2 both skip it, so notes can be left in place as context.
"""
from __future__ import annotations
import os
from datetime import datetime

from .. import config as C

_MIN_LOG_FIELDS = 3   # timestamp, datetime, "<action> <label>"

# Words that suggest a post-session line is another meal, for the summary line
# only. "study"/"data plotting" lines close the session rather than open a meal.
_EATING_WORDS = ("eat", "meal", "snack", "drink", "lunch", "dinner", "breakfast")
_NOT_A_MEAL   = ("stud", "data plot", "data collect")


def _last_sensor_sample_ms(session_dir: str) -> int | None:
    """Largest unix_ms across every raw sensor file for this session, or None.

    Scanned rather than seeked: the files are plain CSV with no index, and the
    last line is not guaranteed to carry the largest timestamp (BLE reconnects
    can deliver a packet out of order).
    """
    best = None
    for sensor_file in C.files.sensor_files:
        path = os.path.join(session_dir, sensor_file)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split(",")
                if len(parts) < 2:
                    continue
                try:
                    ts = int(parts[1].strip())
                except ValueError:
                    continue
                if best is None or ts > best:
                    best = ts
    return best


def _outside_lines(session_dir: str, last_end: int | None,
                   max_ms: int | None) -> list[tuple[int, str]]:
    """The seeded `start outside` / `end outside` pair, or [] if there is no tail.

    Spans the last food's `end` (plus `outside.start_gap_ms`) to the last raw
    sensor sample, capped at `max_ms` when one is given. This is a STARTING
    POINT for the hand edit, not an answer: it cannot tell when the earrings
    came off, and most of an uncapped tail is "no person" rather than "a person
    who is not eating" — see config.outside's comment.
    """
    if last_end is None:
        return []
    last_sample = _last_sensor_sample_ms(session_dir)
    start = last_end + C.stage0.outside_start_gap_ms
    if last_sample is None or last_sample <= start:
        return []
    end = last_sample if max_ms is None else min(last_sample, start + max_ms)
    if end <= start:
        return []
    return [(start, _log_line(start, f"start {C.stage0.outside_label}")),
            (end,   _log_line(end,   f"end {C.stage0.outside_label}"))]


def _log_line(ts_ms: int, text: str) -> str:
    """One activity-log line: `<unix_ms>, <YYYY-MM-DD HH:MM:SS>, <text>`.

    Local time, matching the datetime column the phone app writes.
    """
    stamp = datetime.fromtimestamp(ts_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S")
    return f"{ts_ms}, {stamp}, {text}\n"


def write_edit_log(session_dir: str, out_dir: str, regenerate: bool = False,
                   outside_max_ms: int | None = None) -> int:
    """Write `P#_clean_activity_log_edit.txt`; return its post-session line count."""
    number     = C.session_number(session_dir)
    clean_path = os.path.join(out_dir, f"P{number}{C.files.clean_log_suffix}")
    edit_path  = os.path.join(out_dir, f"P{number}{C.files.edit_log_suffix}")

    if not os.path.exists(clean_path):
        C.log("stage0", "edit", f"P{number} SKIP — no clean log")
        return 0

    if os.path.exists(edit_path) and not regenerate:
        # Never clobber the file the user edits by hand.
        C.log("stage0", "edit", f"P{number} KEEP {os.path.basename(edit_path)} "
                      f"(hand-edited copy; --regenerate-edit to rebuild)")
        return 0

    with open(clean_path, encoding="utf-8") as fh:
        lines = fh.readlines()

    last_end = _last_food_end(lines)
    tail     = _post_session_lines(session_dir, last_end)
    outside  = _outside_lines(session_dir, last_end,
                              C.stage0.outside_max_ms if outside_max_ms is None else outside_max_ms)
    # (timestamp, tie-break, text): the tie-break only settles equal timestamps,
    # keeping a session line ahead of a post-session line recorded the same ms,
    # and `start outside` (1) ahead of the participant's own notes (2) so the
    # window opens before anything it is meant to contain.
    entries = ([(_line_ts(l), 0, l) for l in lines]
               + [(ts, 1, t) for ts, t in outside]
               + [(ts, 2, t) for ts, t in tail])
    entries.sort(key=lambda e: (e[0], e[1]))

    with open(edit_path, "w", encoding="utf-8") as fh:
        fh.writelines(text for _, _, text in entries)

    C.log("stage0", "edit", f"P{number} → {os.path.basename(edit_path)}  "
                  f"({len(lines)} session + {len(tail)} post-session line(s)"
                  f"{f' + seeded {C.stage0.outside_label} pair' if outside else ''})")
    if outside:
        hours = (outside[1][0] - outside[0][0]) / 3.6e6
        C.log("stage0", "edit", f"P{number} seeded {C.stage0.outside_label}: {hours:.2f} h — "
                      "PULL `end outside` BACK to when the earrings came off "
                      "(--outside-max-min caps it instead)")
    _report_post_session_eating(number, tail)
    return len(tail)


def _post_session_lines(session_dir: str, last_end: int | None) -> list[tuple[int, str]]:
    """Every raw activity_log.txt line timestamped after the last food bout.

    Verbatim, including lines past the last sensor sample: they cost two lines
    of file and they are the record of what the participant was doing while the
    earrings kept recording.
    """
    if last_end is None:
        return []
    path = os.path.join(session_dir, C.files.activity_log)
    if not os.path.exists(path):
        return []

    out: list[tuple[int, str]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split(",")
            if len(parts) < _MIN_LOG_FIELDS:
                continue
            try:
                ts = int(parts[0].strip())
            except ValueError:
                continue
            if ts > last_end:
                out.append((ts, line if line.endswith("\n") else line + "\n"))
    return out


def _last_food_end(lines: list[str]) -> int | None:
    """Largest timestamp carrying an `end <food>` marker in the clean log."""
    ends = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < _MIN_LOG_FIELDS:
            continue
        action, _, food = parts[2].partition(" ")
        if action == "end" and food in C.files.foods:
            try:
                ends.append(int(parts[0]))
            except ValueError:
                continue
    return max(ends) if ends else None


def _line_ts(line: str) -> int:
    """The unix_ms in a log line's first field, or 0 if it hasn't got one."""
    try:
        return int(line.split(",", 1)[0].strip())
    except (ValueError, IndexError):
        return 0


def _report_post_session_eating(number: int, tail: list[tuple[int, str]]) -> None:
    """Name the post-session lines that mention eating.

    Those are the ones worth turning into `start`/`end` pairs by hand — without
    that, the sensor data over them is either discarded or labelled as a gap,
    and real eating goes into the dataset as not-eating.
    """
    hits = [line.split(",", 2)[-1].strip() for _, line in tail
            if any(w in line.lower() for w in _EATING_WORDS)
            and not any(w in line.lower() for w in _NOT_A_MEAL)]
    if hits:
        C.log("stage0", "edit", f"P{number} NOTE: {len(hits)} post-session line(s) mention eating "
                      f"— label them by hand to keep that data usable "
                      f"(first: {hits[0]!r})")

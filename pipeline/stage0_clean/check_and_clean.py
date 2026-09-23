"""Normalise activity_log.txt and validate the start/end food sequence.

Stage 0's first half: turns the free-text activity log into the canonical
"<action> <food>" clean log covering the session itself. edit_log.py adds the
post-session lines, to the separate editable copy.
"""
from __future__ import annotations
import os

from .. import config as C

_MIN_LOG_FIELDS = 3   # timestamp, datetime, "<action> <food>"


def validate_log(session_dir: str, out_dir: str) -> bool:
    """Normalize activity_log.txt and validate food sequence for one session.

    Writes P{n}_clean_activity_log.txt to out_dir on success.
    Returns True on success, False on any validation failure.
    """
    number = C.session_number(session_dir)

    if _missing_required_files(session_dir, number):
        return False

    normalized = _normalize_lines(session_dir)
    if not _sequence_is_valid(normalized, number):
        return False

    _write_clean_log(out_dir, number, normalized)
    return True


def _missing_required_files(session_dir: str, number: int) -> bool:
    """Log and return True if any required raw file for this session is absent."""
    food_files = [f"P{number}_{food}{ext}" for food in C.files.foods for ext in C.files.food_exts]
    missing = []
    if not all(os.path.exists(os.path.join(session_dir, f)) for f in food_files):
        missing.append("food files (.wav/.txt)")
    if not any(os.path.exists(os.path.join(session_dir, f)) for f in C.files.sensor_files):
        missing.append("sensor files")
    if not os.path.exists(os.path.join(session_dir, C.files.activity_log)):
        missing.append(C.files.activity_log)
    if missing:
        C.log("stage0", "validate", f"P{number} SKIP — missing {', '.join(missing)}")
        return True
    return False


def _normalize_lines(session_dir: str) -> list[str]:
    """Rewrite each raw log line's free-text label as "<action> <food>"."""
    normalized: list[str] = []
    with open(os.path.join(session_dir, C.files.activity_log), encoding="utf-8") as fh:
        for line in fh:
            parts = line.split(",")
            if len(parts) < _MIN_LOG_FIELDS:
                continue
            raw  = parts[-1].strip().lower()
            food = next((f for f in C.files.foods
                         if f in raw or (f == "noodle" and "noodles" in raw)), None)
            if not food:
                continue
            action = "end" if any(w in raw for w in C.log_markers.end_markers) else "start"
            normalized.append(f"{parts[0]},{parts[1]}, {action} {food}\n")
    return _truncate_at_session_end(normalized)


def _truncate_at_session_end(lines: list[str]) -> list[str]:
    """Cut the clean log where the study ends: the moment all six foods have
    been both opened and closed.

    The clean log is meant to describe the CONTROLLED SESSION only, but nothing
    above bounds it in time -- it keeps any line naming a study food. A
    post-session note that happens to mention one ("Start eating lunch rice and
    beef", P13) is therefore pulled in as an extra marker for that food, and the
    session then fails validation for a reason that has nothing to do with the
    session.

    Nothing is lost by cutting here. edit_log.py copies every raw line after the
    last food bout into the editable log's tail VERBATIM, so the note survives
    with its original wording, in the post-session window where it belongs.
    """
    need = set(C.files.foods)
    seen: dict[str, set[str]] = {}
    for i, line in enumerate(lines):
        action, food = line.split(",")[-1].strip().split(" ", 1)
        seen.setdefault(food, set()).add(action)
        if set(seen) == need and all({"start", "end"} <= a for a in seen.values()):
            return lines[:i + 1]
    return lines


def _check_group(number: int, food: str, actions: list[str]) -> bool:
    """Return True if one food's consecutive occurrences are exactly [start, end]
    in that order — catches missing halves, duplicated markers, and reversed
    (end-before-start) logging mistakes that a same-food/different-action check
    alone would miss."""
    if len(actions) > C.stage0.max_consecutive:
        C.log("stage0", "validate", f"P{number} WARN: '{food}' appears "
                           f">{C.stage0.max_consecutive} times consecutively")
        return False
    if actions != ["start", "end"]:
        C.log("stage0", "validate", f"P{number} WARN: '{food}' actions {actions} "
                           "(expected exactly ['start', 'end'])")
        return False
    return True


def _sequence_is_valid(normalized: list[str], number: int) -> bool:
    """Check every configured food appears exactly once as a consecutive
    (start, end) pair — not reordered, duplicated, or missing either half."""
    food_seen        = {f: False for f in C.files.foods}
    current, actions = None, []
    ok               = True

    for line in normalized:
        action, food = line.split(",")[-1].strip().split(" ", 1)
        food_seen[food] = True
        if food == current:
            actions.append(action)
        else:
            if current is not None and not _check_group(number, current, actions):
                ok = False
            current, actions = food, [action]

    if current is not None and not _check_group(number, current, actions):
        ok = False

    missing_foods = [f for f, seen in food_seen.items() if not seen]
    if missing_foods:
        C.log("stage0", "validate", f"P{number} FAILED — missing foods: {missing_foods}")
        return False
    if not ok:
        C.log("stage0", "validate", f"P{number} FAILED — sequence invalid")
        return False
    return True


def _write_clean_log(out_dir: str, number: int, normalized: list[str]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"P{number}{C.files.clean_log_suffix}")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.writelines(normalized)
    C.log("stage0", "validate", f"P{number} clean log → {os.path.basename(out_path)}")

"""The shared window -> chew -> label -> npz path, used by both window datasets.

`eating_or_not_data` and `outside_data` differ only in which span they cover,
whether chew ground truth exists for it, and therefore where the eating label
comes from. Everything after that — slicing the aligned record into windows,
attaching chews, writing the npz — is identical and lives here.

Each family is written THREE times, because the two earrings do not fail
together. The left earring is the one that dies (config.stage2 carries the
measurements), so a dataset that demands both earrings silently deletes whole
participants from the positive class, while one that pads the dead earring
fabricates data. Neither is acceptable. Instead EACH EARRING IS WINDOWED ON ITS
OWN COVERAGE, and a window is kept for whichever earrings actually recorded it:

    <dataset>/w<win>s<step>_right/   right earring complete  -- R_* only
    <dataset>/w<win>s<step>_left/    left  earring complete  -- L_* only
    <dataset>/w<win>s<step>/         BOTH complete           -- R_* and L_*

so a given moment appears in the right set, the left set, or both. The third is
exactly the intersection of the first two, kept as a set of its own because a
two-earring model wants it materialised rather than re-derived; drop it with
`stage2.write_fusion_variant = False`.

The sets match on (participant, `time_ms`), and the left channels are already
shifted onto the right earring's clock (record.place_on_grid), so a row of the
left set and the row of the right set with the same `time_ms` describe the same
20 ms grid points and can simply be concatenated. Not one of the three contains
a single NaN, and nothing anywhere is padded.

Output layout, one file per participant per window size per set:

    <set>/Study_data_P#.npz
        time_ms       (W,)          float64   each window's first sample, unix ms
        R_<channel>   (W, win_len)  float32   right earring (right and both sets)
        L_<channel>   (W, win_len)  float32   left earring  (left  and both sets)
        eating_label  (W,)          int8      0 not eating / 1 eating / 2 partial
        food_label    (W,)          <U        modal activity-log label
        data_count    (W,)          int32     real points from the set's earring(s)
        n_chews       (W,)          int32
        chew_ms       (T,)          float32   ragged chew offsets, concatenated
        chew_ptr      (W+1,)        int64     window i owns chew_ms[ptr[i]:ptr[i+1]]
        meta          ()            json

`win_len` is `window_s * 50`, so every window is the same shape and the arrays
are rectangular. One window size per run — see window.py.
"""
from __future__ import annotations
import json
import os

import numpy as np

from .. import config as C
from . import chew as chew_step
from . import label as label_step
from .manifest import merge as merge_manifest
from .window import STEP_LEN, build_windows, window_length


# Directory suffix per view. "both" is the plain, unsuffixed directory.
VIEW_SUFFIX = {"both": "", "right": "_right", "left": "_left"}


def size_dir(out_root: str, window_s: int, view: str = "both") -> str:
    return os.path.join(out_root,
                        f"w{window_s}s{C.stage2.step_s}" + VIEW_SUFFIX[view])


def estimate_gb(n_points: int, n_channels: int, window_s: int) -> float:
    """Rough uncompressed size of the window arrays this record will produce."""
    win_len = window_length(window_s)
    n_win   = max(0, (n_points - win_len) // STEP_LEN + 1)
    return n_win * win_len * n_channels * 2 * 4 / 1e9


def _emit(out_root: str, name: str, window_s: int, grid, data, labels, cov,
          chew_events_ms, label_source: str, meta: dict, view: str):
    """Window, label and write ONE view of a record. Returns its meta, or None.

    `cov` is the completeness indicator this view is judged on — the right
    earring's for the right view, the left's for the left view, and both ANDed
    for the fusion view. `data` holds only the channels the view carries.
    """
    out_dir = size_dir(out_root, window_s, view)
    win_ms  = window_s * 1000.0
    windows, time_ms, win_labels, data_count, _ = build_windows(
        grid, data, labels, cov, window_s)
    if len(time_ms) == 0:
        print(f"    w{window_s}s{C.stage2.step_s} [{view:5s}]: no window fits — skipped")
        return None

    chew_ms, chew_ptr, n_chews = chew_step.attach_to_windows(
        chew_events_ms, time_ms, win_ms)
    eating = (label_step.from_chews(chew_ms, chew_ptr, win_ms)
              if label_source == "chews" else label_step.from_log(win_labels))

    counts = {int(k): int(v) for k, v in zip(*np.unique(eating, return_counts=True))}
    meta = dict(meta, window_s=window_s, step_s=C.stage2.step_s,
                window_len=window_length(window_s),
                n_windows=int(len(time_ms)),
                label_source=label_source,
                n_chews=int(len(chew_ms)),
                label_counts=counts,
                earrings=view,
                channels_written=sorted(windows),
                complete_windows_only=bool(C.stage2.require_full_coverage),
                mean_data_count=round(float(data_count.mean()), 1))

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, f"{name}.npz"),
        time_ms=time_ms, eating_label=eating,
        food_label=win_labels.astype(str), data_count=data_count,
        n_chews=n_chews, chew_ms=chew_ms, chew_ptr=chew_ptr,
        **windows, meta=json.dumps(meta))

    print(f"    w{window_s}s{C.stage2.step_s} [{view:5s}]: {len(time_ms):>8,} "
          f"windows  labels {counts}  "
          f"{meta['mean_data_count']:.0f}/{meta['window_len']} real pts")
    return meta


def write_entry(out_root: str, name: str, window_s: int, grid, data, labels,
                cov_r, chew_events_ms, label_source: str, meta: dict,
                cov_l=None):
    """Write every view of one aligned record. Returns the fusion view's meta.

    Each earring is windowed on its OWN coverage, so a window survives for the
    right earring whenever the right earring recorded all of it, for the left
    whenever the left did, and for the fusion set only when both did. A window
    is never padded and never carries a channel the device did not record.

    `label_source` is "chews" (derive 0/1/2 from chew spread, label.py's rule) or
    "log" (derive 0/1 from the modal activity-log label, for a family that has no
    chew ground truth at all). `cov_l` is None when the session recorded no left
    earring at all, and then only the right view exists.

    The right and left views keep their own manifests, merged one entry at a
    time so a re-run of a single participant updates rather than truncates them.
    """
    by_side = {"R": {k: v for k, v in data.items() if k.startswith("R_")},
               "L": {k: v for k, v in data.items() if k.startswith("L_")}}
    has_left = cov_l is not None

    views = [("right", by_side["R"], cov_r)]
    if has_left:
        views.append(("left", by_side["L"], cov_l))
        if C.stage2.write_fusion_variant:
            views.append(("both", data, cov_r & cov_l))

    rows = {}
    for view, view_data, cov in views:
        row = _emit(out_root, name, window_s, grid, view_data, labels, cov,
                    chew_events_ms, label_source, meta, view)
        if row:
            rows[view] = row
            if view != "both":
                merge_manifest(size_dir(out_root, window_s, view), [row])

    # The fusion set is the primary one for the callers' own manifest; with no
    # left earring there is no fusion set and the right view stands in for it.
    return rows.get("both") or rows.get("right")

"""Step: attach chew ground truth to a record's windows.

Chews arrive as absolute `unix_ms` events (align/taps.py put them there). This
step answers, for each window, "which chews landed in it, and where" — stored as
offsets in ms from that window's own first sample, so a window is
self-describing once extracted.

The events are ragged: one window holds eight chews, its neighbour none. They
are stored flat with a pointer array rather than as an object array, which keeps
the npz loadable without `allow_pickle`:

    chew_ms   (total,)      float32   offsets, all windows concatenated
    chew_ptr  (n_win + 1,)  int64     window i owns chew_ms[ptr[i]:ptr[i+1]]

THE OUTSIDE FAMILY HAS NO CHEWS. There is no audio recording of the hours after
the study, so no chew ticks exist for it and every window comes back empty. That
is a real absence, not a failure — which is why outside_data.py takes its labels
from the activity log rather than from chew spread. See label.py.
"""
from __future__ import annotations

import numpy as np


def attach_to_windows(chew_events_ms: np.ndarray, time_ms: np.ndarray,
                      window_ms: float):
    """Chews per window -> `(chew_ms, chew_ptr, n_chews)`.

    `time_ms[i]` is window i's first sample; the window covers
    `[time_ms[i], time_ms[i] + window_ms)`. Offsets are relative to
    `time_ms[i]`. Windows overlap, so one chew is counted in several windows —
    that is the point of a sliding window, and exactly what lets a chew entering
    the newly-gained last second change that window's label.
    """
    n = len(time_ms)
    events = np.sort(np.asarray(chew_events_ms, dtype=np.float64))
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(1, np.int64), np.zeros(0, np.int32)
    if events.size == 0:
        return np.zeros(0, np.float32), np.zeros(n + 1, np.int64), np.zeros(n, np.int32)

    lo = np.searchsorted(events, time_ms,             side="left")
    hi = np.searchsorted(events, time_ms + window_ms, side="left")
    counts = (hi - lo).astype(np.int32)

    ptr = np.zeros(n + 1, np.int64)
    np.cumsum(counts, out=ptr[1:])
    flat = np.empty(int(ptr[-1]), np.float32)
    for i in range(n):
        if counts[i]:
            flat[ptr[i]:ptr[i + 1]] = events[lo[i]:hi[i]] - time_ms[i]
    return flat, ptr, counts

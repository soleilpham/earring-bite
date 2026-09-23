"""Detect earring-clock resets (device reboots) and split raw samples into epochs.

`earring_ms` is the earring's own on-device uptime clock (see MainActivity.java's
`embedded_timestamp_ms`), not Unix time. If the physical earring reboots mid-session
(e.g. a BLE disconnect severe enough to power-cycle the device), this clock resets
back near zero. A single linear fit of earring_ms -> unix_ms computed across such a
reset would be fit over two incompatible, overlapping ranges, corrupting every
downstream timestamp for the rest of the session.

A reset is a backward jump in earring_ms (in original arrival order) much larger than
the small out-of-order reordering ordinary BLE reconnects cause (observed up to ~1s in
this dataset) — anything past `reset_threshold_ms` is treated as a reboot instead.
"""
from __future__ import annotations

import numpy as np


def detect_epochs(
    earring_ms: np.ndarray, reset_threshold_ms: int
) -> tuple[np.ndarray, list[dict]]:
    """Assign each row (in original arrival order) to an epoch id.

    Returns (epoch_ids, resets) where epoch_ids[i] is the epoch index for row i,
    and resets is a list of {row, from_ms, to_ms, drop_ms} dicts, one per detected
    reset, in arrival order.
    """
    n = len(earring_ms)
    epoch_ids = np.zeros(n, dtype=np.int64)
    resets: list[dict] = []
    if n == 0:
        return epoch_ids, resets

    current_epoch = 0
    running_max = int(earring_ms[0])
    for i in range(1, n):
        v = int(earring_ms[i])
        if v < running_max - reset_threshold_ms:
            resets.append({
                "row":     i,
                "from_ms": running_max,
                "to_ms":   v,
                "drop_ms": running_max - v,
            })
            current_epoch += 1
            running_max = v
        elif v > running_max:
            running_max = v
        epoch_ids[i] = current_epoch

    return epoch_ids, resets

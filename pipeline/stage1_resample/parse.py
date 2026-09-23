"""Parse a stage-1 data_and_log.txt file into per-channel numpy arrays."""
from __future__ import annotations

import numpy as np

# Column layout of data_and_log.txt (see resample.py module docstring).
_MIN_FIELDS = 11


def parse_data_and_log(path: str) -> dict[str, np.ndarray]:
    """Read one P#_<device>_data_and_log.txt into a dict of channel arrays."""
    earring_ms_l: list[int]   = []
    unix_ms_l:    list[int]   = []
    ppg_ir_l:     list[float] = []
    ppg_green_l:  list[float] = []
    acc_x_l:      list[float] = []
    acc_y_l:      list[float] = []
    acc_z_l:      list[float] = []
    temp_l:       list[float] = []
    label_l:      list[str]   = []

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < _MIN_FIELDS:
                continue
            try:
                e_ms = int(parts[0])
                u_ms = int(parts[1])
                ir   = float(parts[4])
                gr   = float(parts[5])
                ax   = float(parts[6])
                ay   = float(parts[7])
                az   = float(parts[8])
                tmp  = float(parts[9])
            except ValueError:
                continue

            earring_ms_l.append(e_ms)
            unix_ms_l.append(u_ms)
            ppg_ir_l.append(ir)
            ppg_green_l.append(gr)
            acc_x_l.append(ax)
            acc_y_l.append(ay)
            acc_z_l.append(az)
            temp_l.append(tmp)
            label_l.append(parts[10])

    return {
        "earring_ms":  np.array(earring_ms_l,  dtype=np.int64),
        "unix_ms":     np.array(unix_ms_l,     dtype=np.int64),
        "ppg_ir":      np.array(ppg_ir_l,      dtype=np.float64),
        "ppg_green":   np.array(ppg_green_l,   dtype=np.float64),
        "acc_x":       np.array(acc_x_l,       dtype=np.float64),
        "acc_y":       np.array(acc_y_l,       dtype=np.float64),
        "acc_z":       np.array(acc_z_l,       dtype=np.float64),
        "temperature": np.array(temp_l,        dtype=np.float64),
        "label":       np.array(label_l,       dtype=object),
    }

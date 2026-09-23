"""Bite-level data: one row per (participant, earring, food block).

The window-level dataset that the rest of this package uses is 29,746 rows at
8s. That number is misleading. Windows slide by 1s inside a food block that
lasts five minutes, so a block contributes ~300 windows that are all the same
bite of the same food by the same person. THE INDEPENDENT UNIT IS THE BLOCK,
and there are 120 of them: 10 participants x 2 earrings x 6 foods.

That is the single most important fact about this problem and the window-level
view hides it. Sixty (participant, food) pairs per earring is a very small
dataset: the model has ~60 independent things to learn from, not 30,000.
Working at block level does not make the problem easier -- it makes the
difficulty visible, and it is the only level at which "accumulate chews until
the signal fades" is even expressible, since a fixed 8s window holds a median
of 4.6 chews out of a block's 330.

Source: `session_dataset.txt`, produced by pipeline/session_data.py, one row
per block with every per-sample channel as a space-separated array and
`chew_times_ms` relative to the block's own start.

Cache: blocks are wildly unequal in length (10k to 33k samples), so they are
stored CSR-style -- one flat (total_samples, 9) array plus an offset index --
rather than padded to the longest, which would waste ~40% of the array.
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

from . import config as C

SESSION_FILE = "session_dataset.txt"
# Column order matches config.RAW_CHANNELS so the same feature code applies.
_SESSION_COLS = ["ppg_green", "ppg_ir", "acc_x", "acc_y", "acc_z",
                 "ppg_ir_no_wander", "ppg_green_no_wander",
                 "ppg_ir_no_heartbeat_and_wander", "ppg_green_no_heartbeat_and_wander"]


def session_path() -> str:
    return os.path.join(C.DATA_DIR, SESSION_FILE)


def cache_path() -> str:
    return os.path.join(C.CACHE_DIR, "blocks.npz")


def build_cache(force: bool = False) -> str:
    """Parse session_dataset.txt into the CSR-style block cache."""
    out = cache_path()
    if os.path.isfile(out) and not force:
        print("[session] block cache present, skipping (--force to rebuild)", flush=True)
        return out
    src = session_path()
    if not os.path.isfile(src):
        raise SystemExit(f"no {SESSION_FILE} under {C.DATA_DIR} -- generate it with "
                         "pipeline/session_data.py")

    os.makedirs(C.CACHE_DIR, exist_ok=True)
    csv.field_size_limit(sys.maxsize)
    samples, ptr = [], [0]
    chews, chew_ptr = [], [0]
    participant, device, food, t_start = [], [], [], []

    with open(src, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        col = {n: i for i, n in enumerate(header)}
        missing = [c for c in _SESSION_COLS + ["participant", "device", "label", "unix_ms",
                                                "chew_times_ms"] if c not in col]
        if missing:
            raise SystemExit(f"{SESSION_FILE} missing column(s) {missing}")
        for row in reader:
            block = np.stack([np.fromstring(row[col[c]], sep=" ") for c in _SESSION_COLS])
            if block.shape[1] == 0:
                continue
            samples.append(block.T.astype(np.float32))       # (T, 9)
            ptr.append(ptr[-1] + block.shape[1])
            ch = np.fromstring(row[col["chew_times_ms"]], sep=" ").astype(np.float32)
            chews.append(ch)
            chew_ptr.append(chew_ptr[-1] + ch.size)
            participant.append(row[col["participant"]])
            # "Earring2_L" -> "L", matching the window dataset's device coding.
            device.append(row[col["device"]].rsplit("_", 1)[-1])
            food.append(row[col["label"]])
            t_start.append(int(float(row[col["unix_ms"]].split()[0])))
            print(f"[session]   {participant[-1]:4s} {device[-1]} {food[-1]:9s} "
                  f"{block.shape[1]:6d} samples {ch.size:4d} chews", flush=True)

    np.savez(out,
             samples=np.concatenate(samples), ptr=np.array(ptr, dtype=np.int64),
             chew_offsets_ms=np.concatenate(chews) if chews else np.empty(0, dtype=np.float32),
             chew_ptr=np.array(chew_ptr, dtype=np.int64),
             participant=np.array(participant), device=np.array(device),
             food=np.array(food), t_start=np.array(t_start, dtype=np.int64))
    print(f"[session] {len(ptr) - 1} blocks -> {os.path.relpath(out, C.PROJECT_ROOT)}", flush=True)
    return out


class Blocks:
    """The 120 food blocks, with per-block channel and chew access."""

    def __init__(self):
        path = cache_path()
        if not os.path.isfile(path):
            raise RuntimeError("no block cache -- run "
                               "`python3 -m food_prediction.session --build` first")
        with np.load(path, allow_pickle=True) as z:
            self._d = {k: z[k] for k in z.files}
        self.n = len(self._d["ptr"]) - 1
        self.participant = self._d["participant"].astype(str)
        self.device = self._d["device"].astype(str)
        self.food = self._d["food"].astype(str)
        self.t_start = self._d["t_start"]

    def channels(self, i: int) -> np.ndarray:
        """(9, T) raw channels for block i, in config.RAW_CHANNELS order."""
        lo, hi = self._d["ptr"][i], self._d["ptr"][i + 1]
        return self._d["samples"][lo:hi].T

    def chews(self, i: int) -> np.ndarray:
        lo, hi = self._d["chew_ptr"][i], self._d["chew_ptr"][i + 1]
        return self._d["chew_offsets_ms"][lo:hi]

    def labels(self, target: str) -> np.ndarray:
        classes = C.target_classes(target)
        to_int = {c: k for k, c in enumerate(classes)}
        return np.array([to_int.get(C.map_food_to_target(f, target), -1) for f in self.food],
                        dtype=np.int64)

    def participants(self) -> list[str]:
        return sorted(set(self.participant.tolist()))

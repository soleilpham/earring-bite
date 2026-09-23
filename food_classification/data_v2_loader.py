"""Adapter: session_dataset_v2 (snowballlab/eating-detection-earring-dataset,
HF) exposed through the exact same interface fp.session.Blocks provides, so
data2.py / train2.py / model2.py run against it completely unmodified.

session_dataset_v2 is one .npz per (participant, food), with BOTH ears'
channels already time-aligned (tap-derived audio offset + measured L/R lag) --
see chewgram_2dcnn/hf_session_dataset_v2/session_dataset_v2/manifest.json for
the sync-quality metadata (tap_snr, lr_cardiac_corr, coverage) this package
never had access to before. It is pre-add_filter.py though: only raw
ppg_ir/ppg_green/acc_x/y/z/temperature per ear, none of the wander/heartbeat-
filtered channels config.RAW_CHANNELS also expects. Those 4 channels are
zero-filled here rather than reconstructed -- `fp.features.build_features`
computes all 30 FEATURES unconditionally and `build_subset` slices out only
the requested ones, so the zero-fill only corrupts channels this run never
asks for (see the channel dependency check in build_features: ppg_ir,
ppg_green, acc_*, jerk_*, pos_*, acc_mag, jerk_mag, pos_mag all derive purely
from the raw ppg/acc columns and touch the zero-filled channels not at all).
Anything requiring the filtered columns (ppg_*_residual, ppg_*_wander, the
ir/green distance channels, ...) would silently return garbage and MUST NOT
be requested against this loader.

Each npz becomes TWO blocks (L, R) -- same participant x device x food
structure fp.session.Blocks already uses -- rather than fusing the ears into
one block, so this is a like-for-like comparison against the existing
session_dataset.txt numbers, not a different task.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from fp import config as C

# The vendored copy is the default. SESSION_V2_DIR points the loader at a
# different build of session_dataset_v2 -- e.g. the pipeline's live output in
# processed_outputs/ -- without touching any caller: the file layout, the npz
# key names and the meta schema are identical, only the participant roster and
# the sync calibration differ.
DEFAULT_DIR = os.environ.get("SESSION_V2_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "hf_session_dataset_v2", "session_dataset_v2")

# Matches fp.config.RAW_CHANNELS / fp.session._SESSION_COLS order exactly.
_ZERO_FILLED = {"ppg_ir_no_wander", "ppg_green_no_wander",
                "ppg_ir_no_heartbeat_and_wander", "ppg_green_no_heartbeat_and_wander"}
# Features safe to request against this loader (derive only from raw ppg/acc).
SAFE_FEATURES = ["ppg_ir", "ppg_green", "acc_x", "acc_y", "acc_z",
                 "jerk_x", "jerk_y", "jerk_z", "jerk_mag",
                 "pos_x", "pos_y", "pos_z", "pos_mag", "acc_mag"]


class BlocksV2:
    """Same interface as fp.session.Blocks: .n, .participant, .device, .food,
    .t_start, .channels(i) -> (9, T), .chews(i) -> 1D ms-since-block-start."""

    def __init__(self, src_dir: str = DEFAULT_DIR):
        files = sorted(glob.glob(os.path.join(src_dir, "Study_data_*.npz")))
        if not files:
            raise SystemExit(f"no session_dataset_v2 files under {src_dir}")

        participant, device, food, t_start = [], [], [], []
        self._channels: list[np.ndarray] = []
        self._chews: list[np.ndarray] = []

        for path in files:
            d = np.load(path, allow_pickle=True)
            meta = json.loads(str(d["meta"]))
            p, fd = meta["participant"], meta["food"]
            t0 = float(d["time_ms"][0])
            n = d["time_ms"].shape[0]
            chew_rel = (d["chew_times_ms"] - t0).astype(np.float32)
            for ear in ("L", "R"):
                cols = []
                for name in C.RAW_CHANNELS:
                    if name in _ZERO_FILLED:
                        cols.append(np.zeros(n, dtype=np.float32))
                    elif name == "ppg_ir":
                        cols.append(d[f"{ear}_ppg_ir"].astype(np.float32))
                    elif name == "ppg_green":
                        cols.append(d[f"{ear}_ppg_green"].astype(np.float32))
                    else:  # acc_x / acc_y / acc_z
                        cols.append(d[f"{ear}_{name}"].astype(np.float32))
                self._channels.append(np.stack(cols))  # (9, T)
                self._chews.append(chew_rel.copy())
                participant.append(p); device.append(ear); food.append(fd)
                t_start.append(int(meta["start_ms"]))
            d.close()

        self.n = len(self._channels)
        self.participant = np.array(participant)
        self.device = np.array(device)
        self.food = np.array(food)
        self.t_start = np.array(t_start, dtype=np.int64)

    def channels(self, i: int) -> np.ndarray:
        return self._channels[i]

    def chews(self, i: int) -> np.ndarray:
        return self._chews[i]

    def participants(self) -> list[str]:
        return sorted(set(self.participant.tolist()))

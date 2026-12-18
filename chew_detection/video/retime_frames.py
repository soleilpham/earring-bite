"""Write outputs/<session>/frame_times.npy = real video frame presentation times (s, video clock).

landmarks.npz extracted before 2026-11-23 stores t = i / nominal_fps. That is within 2 ms of the
real frame times except where the camera dropped frames (P14_broccoli: 124 ms after 290 s).
detect_chews.raw_signals() uses this sidecar when its length matches the landmarks.
Usage: .venv/bin/python retime_frames.py [session ...]
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_extract_all import OUT, list_videos


def frame_times(video):
    """Presentation times of every video frame from the packet PTS (no decoding; packets are in
    decode order, so sort). Shifted so the first frame is t=0, the clock OpenCV frame i lives on."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time", "-of", "csv=p=0", video], capture_output=True, text=True, check=True).stdout
    t = np.sort(np.array([float(x.strip(",")) for x in out.split() if x.strip(",") not in ("", "N/A")]))
    return t - t[0]


def one(item):
    sess, video = item
    npz = os.path.join(OUT, sess, "landmarks.npz")
    if not os.path.exists(npz):
        return sess, "no landmarks"
    n = len(np.load(npz)["t"])
    try:
        tp = frame_times(video)
    except subprocess.CalledProcessError as e:
        return sess, "ffprobe failed"
    if len(tp) != n:
        return sess, f"frame count mismatch {len(tp)} vs {n}: not written"
    np.save(os.path.join(OUT, sess, "frame_times.npy"), tp)
    t_nom = np.load(npz)["t"]
    return sess, f"max |real - i/fps| = {np.max(np.abs(tp - t_nom))*1000:.1f} ms"


if __name__ == "__main__":
    vids = list_videos()
    items = [(s, vids[s]) for s in (sys.argv[1:] or sorted(vids))]
    with ThreadPoolExecutor(4) as ex:
        for s, msg in ex.map(one, items):
            print(f"{s:14s} {msg}", flush=True)

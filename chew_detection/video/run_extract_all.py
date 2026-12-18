"""Run extract_landmarks over every video in <repo>/data/raw_data (skips sessions already done).

Usage: .venv/bin/python run_extract_all.py [--workers 6]
"""
import argparse
import glob
import os
import re
import sys
import traceback
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "..", "data", "raw_data"))   # Study_data_P#/ folders
OUT = os.path.join(HERE, "outputs")
FOODS = ("beef", "broccoli", "cabbage", "chicken", "noodle", "rice")


def session_name(path):
    """data/raw_data/Study_data_P7/P7_beef_video.mov -> P7_beef"""
    b = os.path.basename(path)
    m = re.match(r"(P\d+)_([a-z]+)", b)
    if not m or m.group(2) not in FOODS or " copy" in b:
        return None
    return f"{m.group(1)}_{m.group(2)}"


def list_videos():
    vids = {}
    for p in sorted(glob.glob(os.path.join(DATA, "Study_data_P*", "*.mov"))):
        s = session_name(p)
        if s and s not in vids:
            vids[s] = os.path.abspath(p)
    return vids


def _job(args):
    sess, video = args
    out = os.path.join(OUT, sess, "landmarks.npz")
    if os.path.exists(out):
        return sess, "skip", 0
    sys.path.insert(0, HERE)
    from extract_landmarks import extract
    try:
        n, f = extract(video, out, verbose=False)
        print(f"done {sess}: {n} frames, face {f:.1%}", flush=True)
        return sess, "ok", f
    except Exception:
        traceback.print_exc()
        return sess, "error", 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    vids = list_videos()
    print(f"{len(vids)} videos", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(_job, sorted(vids.items()), chunksize=1)
    bad = [r for r in res if r[1] == "error"]
    print(f"finished; {len(bad)} errors: {bad}")

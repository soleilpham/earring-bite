"""Pipelined stage 2-4: while extraction runs, detect chews + render the
annotated video for every session whose landmarks.npz is ready.
Loops until every readable video has an annotated mp4 (or extraction stops producing).

Usage: .venv/bin/python pipeline_watch.py [--workers 3]
"""
import argparse
import os
import sys
import subprocess
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_extract_all import OUT, list_videos


# an mp4 rendered before the detection code last changed is stale and gets re-rendered
CODE_MTIME = max(os.path.getmtime(os.path.join(HERE, f)) for f in
                 ("detect_chews.py", "render_video.py"))   # only these change what an mp4 shows (not offsets, labels, scoring)


def readable(video):
    """ffprobe can open the container (P9_rice_video.mov: "moov atom not found" -> never gets landmarks)."""
    return subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                          capture_output=True).returncode == 0


def job(sess, video):
    import run_detect_all as R
    from render_video import render
    R.process(sess, video, do_eval=True)
    out = render(sess, video, os.path.join(OUT, sess))
    print("rendered", os.path.relpath(out, HERE), flush=True)
    return sess


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    vids = list_videos()
    bad = sorted(s for s, v in vids.items() if not readable(v))
    if bad:
        print("unreadable video, skipped:", *bad, flush=True)
    vids = {s: v for s, v in vids.items() if s not in bad}
    idle = 0
    with Pool(a.workers) as pool:
        running, fails = {}, {}
        while True:
            # missing videos first; videos older than the detector code (stale) only when idle
            missing, stale = [], []
            for s, v in sorted(vids.items()):
                d = os.path.join(OUT, s)
                if s in running or not os.path.exists(os.path.join(d, "landmarks.npz")):
                    continue
                mp4 = os.path.join(d, f"{s}_chews.mp4")
                if not os.path.exists(mp4):
                    missing.append((s, v))
                elif os.path.getmtime(mp4) < CODE_MTIME:
                    stale.append((s, v))
            missing = [x for x in missing if fails.get(x[0], 0) < 3]   # give up after 3 failed attempts
            stale = [x for x in stale if fails.get(x[0], 0) < 3]
            for s, v in (missing or stale)[: max(0, a.workers - len(running))]:
                running[s] = pool.apply_async(job, (s, v))
            for s in [s for s, r in running.items() if r.ready()]:
                try:
                    running.pop(s).get()
                except Exception as e:
                    fails[s] = fails.get(s, 0) + 1
                    print("ERROR", s, f"(attempt {fails[s]})", e, flush=True)
            done = sum(os.path.exists(m := os.path.join(OUT, s, f"{s}_chews.mp4"))
                       and os.path.getmtime(m) >= CODE_MTIME for s in vids)
            # every readable video rendered or given up -> done (otherwise the idle timeout below ends the loop)
            if done + sum(fails.get(s, 0) >= 3 for s in vids) >= len(vids) and not running:
                break
            idle = idle + 1 if not running else 0
            if idle > 360:  # nothing to do for 30 min -> extraction has stopped
                break
            time.sleep(5)
    print(f"pipeline finished: {done}/{len(vids)} annotated videos")

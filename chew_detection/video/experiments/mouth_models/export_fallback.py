"""Write fallback_mouth_<sid>.npz (results/fallback/) in the outputs-style plug-in format:
t (video s, all frames), sig (chin_y mouth signal band-passed 0.7-2.5 Hz, robust z / 20 s RMS, mouth-opening up; NaN where
not valid), valid (mouth tracked: ROI-mesh presence >= 0.5, lips+chin in frame, inside a >= 1.5 s valid segment),
fps, presence. Also a phase check: F1@0.15 of the chain chews vs key presses as a function of a time shift."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_chain import build, chain, in_region, BAD_SYNC
from mm_common import RES, OUT, labels_video, match, prf
import pandas as pd
summ = pd.read_csv(os.path.join(OUT, "summary.csv")).set_index("session")
os.makedirs(os.path.join(RES, "fallback"), exist_ok=True)
shifts = np.round(np.arange(-0.3, 0.31, 0.05), 2)
acc = {s: [0, 0, 0] for s in shifts}
for sid in [l.strip() for l in open(os.path.join(RES, "sessions.txt")) if l.strip()]:
    B = build(sid)
    if B is None:
        continue
    y = B["bp"]["chin_y"]
    np.savez_compressed(os.path.join(RES, "fallback", f"fallback_mouth_{sid}.npz"), t=B["t"], sig=np.float32(y),
                        valid=B["inseg"] & np.isfinite(y), fps=B["fps"])
    if sid in summ.index and summ.loc[sid, "sync"] in BAD_SYNC:
        continue
    reg = B["region"] & B["inseg"]
    lab = in_region(labels_video(sid), B["t"], reg)
    ch = chain(y, B["t"], B["fps"], 0.3, 0.2)
    for s in shifts:
        d = in_region(ch + s, B["t"], reg)
        acc[s][0] += len(d); acc[s][1] += len(lab); acc[s][2] += match(d, lab, 0.15)
for s in shifts:
    nd, nl, tp = acc[s]
    print(f"shift {s:+.2f}  F1 {prf(nd, nl, tp)[2]:.3f}  nd {nd} nl {nl}")

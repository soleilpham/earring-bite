"""Synthetic face-cut validation on clean sessions (results/track_cut/<sid>.npz: everything above a line between the
nose tip and the upper lip blacked out, MediaPipe seed only on the first frame). Whole session scored (wav span):
mouth chain on each signal vs key presses, against the current full-face detector and the audio ensemble.
Chain parameters: the LOPO choice is not needed here; a fixed grid is reported (all values shown).
Output results/eval_cut.csv"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_chain import PROM_KS, RTHS, SIGS, build, chain, in_region, score  # noqa: E402
from mm_common import OUT, RES, audio_video, labels_video, prf  # noqa: E402

rows = []
for f in sorted(os.listdir(os.path.join(RES, "track_cut"))):
    if not f.endswith(".npz") or ".tmp" in f:
        continue
    sid = f[:-4]
    B = build(sid, "track_cut", whole=True)
    t, region, fps = B["t"], B["region"], B["fps"]
    lab = in_region(labels_video(sid), t, region)
    aud = in_region(audio_video(sid), t, region)
    cur = in_region(pd.read_csv(os.path.join(OUT, sid, "chews.csv")).t.values, t, region)
    base = dict(sid=sid, valid=B["valid"].mean(), inseg=B["inseg"].mean(), **{f"corr_{k}": v for k, v in B["corr"].items()})
    rows.append(dict(base, variant="current_fullface", **score(cur, lab, aud)))
    rows.append(dict(base, variant="audio", **score(aud, lab, aud)))
    for sg in SIGS:
        for pk in PROM_KS:
            for rt in RTHS:
                ch = in_region(chain(B["bp"][sg], t, fps, pk, rt), t, region)
                rows.append(dict(base, variant=f"cut:{sg}|{pk}|{rt}", **score(ch, lab, aud)))
df = pd.DataFrame(rows)
for c, n in (("F1", "tp15"), ("F1_25", "tp25")):
    df[c] = [prf(r.nd, r.nl, getattr(r, n))[2] for r in df.itertuples()]
df["F1_aud"] = [prf(r.nd, r.na, r.tpa)[2] for r in df.itertuples()]
df["cnt"] = (df.nd - df.nl) / df.nl
df.to_csv(os.path.join(RES, "eval_cut.csv"), index=False)
piv = df.pivot_table(index="variant", values=["F1", "F1_25", "F1_aud", "cnt"], aggfunc="mean")
top = piv.sort_values("F1", ascending=False)
print(df[df.variant.isin(["current_fullface", "audio"])][["sid", "variant", "F1", "F1_25", "cnt", "valid"]].to_string())
print(top.head(15).round(3).to_string())
for sg in SIGS:
    print(sg, top[top.index.str.startswith(f"cut:{sg}|")].head(1).round(3).to_string(header=False))
print(df.groupby("sid")[[c for c in df.columns if c.startswith("corr_")]].first().round(3).to_string())

"""Sanity check on P5_rice 24-30 s (face cut at the nose): mouth signals + mouth-chain chews vs the user's
chews (video time, from the annotation app review) and the key presses. -> figs/p5rice_24_30.png
Usage: p5rice_check.py [SIG PROM_K RTH]"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_chain import build, chain  # noqa: E402
from mm_common import HERE, audio_video, labels_video, match, prf  # noqa: E402

USER = np.array([24.38, 24.89, 25.38, 25.85, 26.45, 27.02, 27.59, 28.11, 28.65, 29.20, 29.81])
sig, pk, rt = (sys.argv[1], float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else ("comb", 0.45, 0.0)
B = build("P5_rice")
t, fps = B["t"], B["fps"]
lab, aud = labels_video("P5_rice"), audio_video("P5_rice")
win = (t >= 17) & (t <= 33)
fig, ax = plt.subplots(5, 1, figsize=(13, 10), sharex=True)
res = {}
for a, k in zip(ax, ["geo", "jo", "width", "flow", "comb"]):
    y = B["bp"][k]
    a.plot(t[win], y[win], lw=1.2)
    ch = chain(y, t, fps, pk, rt)
    ch = ch[(ch >= 24.1) & (ch <= 30.1)]
    tp = match(ch, USER, 0.15)
    res[k] = (len(ch), tp, prf(len(ch), len(USER), tp)[2])
    a.plot(ch, np.interp(ch, t, np.nan_to_num(y)), "ko", ms=5)
    for u in USER:
        a.axvline(u, color="r", lw=1)
    for u in lab[(lab > 17) & (lab < 33)]:
        a.axvline(u, color="g", lw=0.7, ls="--")
    lost = ~B["valid"] | True
    a.fill_between(t[win], -3, 3, where=~(np.isfinite(y[win])), color="k", alpha=0.08)
    mp = B["region"][win]
    a.fill_between(t[win], -3, 3, where=mp, color="orange", alpha=0.12)
    a.set_ylim(-3, 3)
    a.set_ylabel(k)
    a.set_title(f"{k}: {len(ch)} chews in 24.1-30.1 s, {tp}/{len(USER)} within 0.15 s of the user's (F1 {res[k][2]:.2f})",
                fontsize=9, loc="left")
au = aud[(aud >= 24.1) & (aud <= 30.1)]
tpa = match(au, USER, 0.15)
ax[-1].set_xlabel(f"video time (s). red = user's chews, green dashed = key presses, orange = MediaPipe face lost, "
                  f"black dots = mouth-chain chews ({sig} chain params prom {pk}, rhythm {rt}). audio ensemble: "
                  f"{len(au)} chews, {tpa}/11 match")
plt.tight_layout()
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
plt.savefig(os.path.join(HERE, "figs", "p5rice_24_30.png"), dpi=80)
print(res, "audio", len(au), tpa)

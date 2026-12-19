"""Figures -> results/fig_*.png (static; slots 1-3 of the default validated palette)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

B, O, A, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "font.size": 9})

# 1. P5_rice 0-22 s
sid = "P5_rice"
f = pd.read_csv(os.path.join(C.RES, "feats", f"{sid}.csv"))
feats, info = C.detect_ext(os.path.join(C.OUT, sid, "landmarks.npz"))
b = np.r_[0, np.cumsum(np.diff(f.t.values) > 2.0)]
keep = pd.Series(f.rel_rms.values).groupby(b).transform("median").values >= 0.3
sp = json.load(open(os.path.join(C.ROOT, "annotation_app", "v2", "annotations", sid, "SP.json")))
user = np.array(sorted(c["t"] for c in sp["chews"]))
R = C.session_ref(sid)
t, jaw = info["t"], info["jaw"]
m = t < 22
fig, ax = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
ax[0].plot(t[m], jaw[m], lw=1.2, color=INK2)
w = f.t.values < 22
for x, k in zip(f.t.values[w], keep[w]):
    ax[0].plot(x, np.interp(x, t, jaw), "o" if k else "x", color=B if k else O, ms=8, mew=2)
for u in user[user < 22]:
    ax[0].axvline(u, color=A, lw=2)
for kp in R["lab"][R["lab"] < 22]:
    ax[0].axvline(kp, color=INK, lw=1, ls=":")
ax[0].plot([], [], "o", color=B, label="detector chew, kept by H1")
ax[0].plot([], [], "x", color=O, mew=2, label="detector chew, dropped by H1 (bout median rel_rms < 0.3)")
ax[0].plot([], [], color=A, lw=2, label="user's corrected chew (SP)")
ax[0].plot([], [], color=INK, lw=1, ls=":", label="key press")
ax[0].legend(loc="upper left", fontsize=8, frameon=False)
ax[0].set_ylabel("jaw signal (after 20 s RMS norm.)")
ax[0].set_title("P5_rice 0-22 s: the 20 s RMS normalisation makes the 8-11 s still-face ripples look like chewing", loc="left", fontsize=10)
win = max(3, int(3 * info["fps"]))
# pre-normalisation relative RMS (the H1 feature) as a curve
from scipy.ndimage import uniform_filter1d
import detect_chews as D
s = D.raw_signals(os.path.join(C.OUT, sid, "landmarks.npz"))
bb, aa = C._bp(info["fps"])
from scipy import signal
chin, miss = D._fill(s["chin_nasion"]); jo, _ = D._fill(s["jaw_open"])
pre = (D._z(signal.filtfilt(bb, aa, chin), ~miss) + D._z(signal.filtfilt(bb, aa, jo), ~miss)) / 2
rr = np.sqrt(uniform_filter1d(pre ** 2, win)) / info["chew_ref"]
ax[1].plot(t[m], rr[m], color=B, lw=2)
ax[1].axhline(0.3, color=INK2, lw=1, ls="--"); ax[1].text(0.2, 0.33, "threshold 0.3", color=INK2, fontsize=8)
ax[1].set_ylabel("local RMS / session\nchewing RMS (rel_rms)"); ax[1].set_xlabel("video time (s)")
ax[1].set_ylim(0, max(2, rr[m].max() * 1.05))
fig.tight_layout(); fig.savefig(os.path.join(C.RES, "fig_p5rice_h1.png"), dpi=110); plt.close(fig)

# 2. threshold curve (all eval sessions pooled, not held-out) for the bout-median rule
sys.argv = ["x"]
import evaluate as E
ths = [0, .1, .2, .25, .3, .35, .4, .5, .6, .7]
rows = []
for th in ths:
    p = C.pooled(E.scores(lambda f, th: E.bout_median(f, "rel_rms", 2.0) >= th, th, E.SIDS)); p["th"] = th; rows.append(p)
d = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(d.th, d.f1_15, "-o", color=B, lw=2, ms=5, label="label F1 ±0.15 s")
ax[0].plot(d.th, d.f1_aud, "-o", color=O, lw=2, ms=5, label="audio-ensemble F1 ±0.15 s")
ax[0].axvline(0.3, color=INK2, ls="--", lw=1); ax[0].set_xlabel("bout median rel_rms threshold"); ax[0].set_ylabel("pooled F1 (81 sessions)")
ax[0].legend(frameon=False, fontsize=8)
ax[1].plot(d.th, d.cnt_err * 100, "-o", color=B, lw=2, ms=5)
ax[1].axvline(0.3, color=INK2, ls="--", lw=1); ax[1].set_xlabel("bout median rel_rms threshold"); ax[1].set_ylabel("median |count error| (%)")
fig.tight_layout(); fig.savefig(os.path.join(C.RES, "fig_h1_threshold.png"), dpi=110); plt.close(fig)

# 3. per-participant held-out change
pp = pd.read_csv(os.path.join(C.RES, "eval_posthoc_perpid_h1x.csv"))
pp = pp[pp.variant == "H1 bout(gap2.0) median rel_rms fine"].copy()
pp["k"] = pp.pid.str[1:].astype(int); pp = pp.sort_values("k")
x = np.arange(len(pp))
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.bar(x - 0.2, (pp.f1_15 - pp.base_f1_15) * 100, 0.38, color=B, label="label F1 ±0.15 s")
ax.bar(x + 0.2, (pp.f1_aud - pp.base_f1_aud) * 100, 0.38, color=O, label="audio-ensemble F1")
ax.axhline(0, color=INK2, lw=1); ax.set_xticks(x, pp.pid); ax.set_ylabel("held-out change (F1 points)")
ax.set_title("H1 (bout median rel_rms ≥ 0.3), leave-one-participant-out", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(C.RES, "fig_h1_perpid.png"), dpi=110); plt.close(fig)
print("ok")

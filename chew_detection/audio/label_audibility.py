"""How many labels have an audible event at all?  For each label, local 'SNR' =
max of the robust-z broadband (whitened log-mel mean) score in [-0.15, +0.05] s minus its
median over the surrounding +-1.5 s.  Reported per participant and per food, next to the
CNN F1, to show where the label set is not recoverable from audio."""
import json, os, numpy as np
from collections import defaultdict
from common import recordings, load_labels_dur, FEATS, OUT, FPS
by_pid, by_food = defaultdict(list), defaultdict(list)
for rid, pid in recordings():
    s = np.load(os.path.join(FEATS, rid + "_dsp.npz"))["mel_whitened_sum"]
    _, lab = load_labels_dur(rid)
    for t in lab:
        i = int(round(t * FPS))
        if i - 150 < 0 or i + 150 >= len(s): continue
        snr = s[i - 15:i + 6].max() - np.median(s[i - 150:i + 150])
        by_pid[pid].append(snr); by_food[rid.split("_")[1]].append(snr)
cnn = json.load(open(os.path.join(OUT, "cnn_results.json")))["noaug"]["per_pid_f1"]
print("pid   n     median_snr  frac_snr<0.5 (barely audible)  CNN F1")
rows = sorted(by_pid, key=lambda p: np.median(by_pid[p]))
for p in rows:
    a = np.array(by_pid[p]); print(f"{p:4s} {len(a):5d}   {np.median(a):6.2f}      {np.mean(a<0.5):6.1%}                   {cnn[p]:.2f}")
x = [np.mean(np.array(by_pid[p]) < 0.5) for p in rows]; y = [cnn[p] for p in rows]
print("corr(frac inaudible, CNN F1) =", round(np.corrcoef(x, y)[0, 1], 2))
for f, a in sorted(by_food.items(), key=lambda kv: np.median(kv[1])):
    a = np.array(a); print(f"{f:9s} median_snr {np.median(a):.2f}  inaudible {np.mean(a<0.5):.1%}")

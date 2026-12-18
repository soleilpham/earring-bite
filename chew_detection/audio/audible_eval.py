"""Score predictions only against *audible* labels: labels whose local burst SNR (see
label_audibility.py) is < 0.5 are removed together with any prediction within TOL of them
(neither rewarded nor penalised).  Usage: audible_eval.py preds.npz [name]"""
import sys, os, numpy as np
from common import recordings, load_labels_dur, match, FEATS, FPS, TOL
P = np.load(sys.argv[1]); TP = FP = FN = 0
for rid, _ in recordings():
    s = np.load(os.path.join(FEATS, rid + "_dsp.npz"))["mel_whitened_sum"]; _, lab = load_labels_dur(rid)
    snr = np.array([s[max(i-15,0):i+6].max() - np.median(s[max(i-150,0):i+150]) if i < len(s) else 9
                    for i in np.round(lab * FPS).astype(int)])
    keep, drop = lab[snr >= 0.5], lab[snr < 0.5]; p = np.sort(P[rid])
    if len(drop): p = p[np.min(np.abs(p[:, None] - drop[None]), 1) > TOL] if len(p) else p
    tp, fp, fn, _ = match(p, keep, TOL); TP += tp; FP += fp; FN += fn
pr, rc = TP / (TP + FP), TP / (TP + FN)
print(f"{sys.argv[2] if len(sys.argv)>2 else sys.argv[1]}: audible-label P={pr:.3f} R={rc:.3f} F1={2*pr*rc/(pr+rc):.3f}")

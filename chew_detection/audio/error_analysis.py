"""Where do detector errors fall?  FP inside a labelled chewing bout (gaps < 2 s between
labels) vs outside; FN rate by inter-chew interval.  Usage: error_analysis.py preds.npz"""
import sys, numpy as np
from common import recordings, load_labels_dur, match, TOL
P = np.load(sys.argv[1])
fp_in = fp_out = 0; ibi_fn = []; ibi_all = []; per = {}
for rid, _ in recordings():
    dur, lab = load_labels_dur(rid); p = np.sort(P[rid])
    j = np.clip(np.searchsorted(lab, p), 1, len(lab) - 1)
    nearest = np.minimum(np.abs(lab[j - 1] - p), np.abs(lab[j] - p))
    unmatched = nearest > TOL
    # inside bout: between two consecutive labels that are < 2 s apart
    k = np.searchsorted(lab, p)
    inb = (k > 0) & (k < len(lab)) & ((lab[np.minimum(k, len(lab) - 1)] - lab[np.maximum(k - 1, 0)]) < 2.0)
    fp_in += (unmatched & inb).sum(); fp_out += (unmatched & ~inb).sum()
    # FN by local interval
    jj = np.clip(np.searchsorted(p, lab), 1, max(len(p) - 1, 1))
    dn = np.minimum(np.abs(p[jj - 1] - lab), np.abs(p[np.minimum(jj, len(p) - 1)] - lab)) if len(p) else np.full(len(lab), 9)
    ibi = np.r_[np.inf, np.diff(lab)]
    ibi_fn += list(ibi[dn > TOL]); ibi_all += list(ibi)
    per[rid] = (len(p), len(lab))
print(f"unmatched predictions inside chew bouts: {fp_in}, outside bouts: {fp_out}")
ia, ifn = np.array(ibi_all), np.array(ibi_fn)
for lo, hi in [(0, .45), (.45, .6), (.6, .8), (.8, 1.2), (1.2, 3), (3, np.inf)]:
    n = ((ia >= lo) & (ia < hi)).sum(); m = ((ifn >= lo) & (ifn < hi)).sum()
    print(f"labels with prev-interval {lo}-{hi}s: {n:6d}  missed {m/max(n,1):.2%}")
r = np.array([a / b for a, b in per.values()]); print("pred/true count ratio per recording: median %.2f, 10-90%%: %.2f-%.2f" % (np.median(r), *np.percentile(r, [10, 90])))

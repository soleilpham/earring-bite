"""Step 5: ensemble the out-of-fold per-frame scores of the learned detectors.

Each source's score for a recording came from a model that never saw that recording's
participant.  For every held-out participant, the peak threshold and min_dist are chosen
on the OTHER participants' out-of-fold scores (exact labels of the held-out participant are
never used), then applied to the held-out one.
"""
import json, os, itertools, numpy as np
from scipy.signal import find_peaks
from common import recordings, load_labels_dur, evaluate, fmt, OUT, FPS, TOL
from dsp_detect import fast_match

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = {"cnn": f"{OUT}/cnn_scores_noaug_long.npz", "cnn_dsp": f"{OUT}/cnn_scores_dsp_long.npz",
       "gbm": f"{HERE}/gbm_cache/scores_short+long_w3.npz",
       # 3 more seeds of the label-trained CNN (audit cycle2/audio_shape: +0.010 F1, all 7 folds > +0.005)
       "cnn_s1": f"{OUT}/cnn_scores_noaug_long_s1.npz", "cnn_s2": f"{OUT}/cnn_scores_noaug_long_s2.npz",
       "cnn_s3": f"{OUT}/cnn_scores_noaug_long_s3.npz"}
S = {k: dict(np.load(v)) for k, v in SRC.items()}
recs = recordings(); pids = sorted(set(p for _, p in recs))
LAB = {r: load_labels_dur(r)[1] for r, _ in recs}
GRID = [(th, md) for th in np.arange(0.1, 0.81, 0.05) for md in (0.25, 0.3, 0.35, 0.4, 0.45)]


def combo(rid, ws):
    n = min(len(S[k][rid]) for k in ws)
    return sum(w * S[k][rid][:n].astype(np.float32) for k, w in ws.items()) / sum(ws.values())


def run(ws, name):
    sc = {r: combo(r, ws) for r, _ in recs}
    tab = {}   # rid -> array (len(GRID), 3)
    for r, _ in recs:
        tab[r] = np.array([fast_match(find_peaks(sc[r], height=th, distance=int(md * FPS))[0] / FPS, LAB[r], TOL)
                           for th, md in GRID])
    preds = {}
    for P in pids:
        tot = sum(tab[r] for r, p in recs if p != P)
        f1 = 2 * tot[:, 0] / np.maximum(2 * tot[:, 0] + tot[:, 1] + tot[:, 2], 1)
        th, md = GRID[int(np.argmax(f1))]
        for r, p in recs:
            if p == P: preds[r] = find_peaks(sc[r], height=th, distance=int(md * FPS))[0] / FPS
    res = evaluate(preds, name=name); res["weights"] = ws
    print(fmt(res), flush=True)
    return res, preds


if __name__ == "__main__":
    # The member set / weights are chosen per held-out participant on the OTHER participants too
    # (audit 2026-11-23: picking the best config by pooled test F1 was 0.0025 optimistic).
    CANDS = [{"cnn": 1}, {"cnn_dsp": 1}, {"gbm": 1}, {"cnn": 1, "cnn_dsp": 1},
             {"cnn": 1, "cnn_dsp": 1, "gbm": 1}, {"cnn": 1, "cnn_dsp": 1, "gbm": 0.5},
             {"cnn": 1, "cnn_dsp": 1, "gbm": 0.5, "cnn_s1": 1, "cnn_s2": 1, "cnn_s3": 1}]
    out, tabs = [], []
    for ws in CANDS:
        r, p = run(ws, "ens " + "+".join(f"{k}*{w}" for k, w in ws.items()))
        out.append(r)
        sc = {rr: combo(rr, ws) for rr, _ in recs}
        tabs.append({rr: np.array([fast_match(find_peaks(sc[rr], height=th, distance=int(md * FPS))[0] / FPS, LAB[rr], TOL)
                                   for th, md in GRID]) for rr, _ in recs})
    preds, picks = {}, {}
    for P in pids:
        best_f, best = -1.0, None
        for ci, tab in enumerate(tabs):
            tot = sum(tab[rr] for rr, p in recs if p != P)
            f = 2 * tot[:, 0] / np.maximum(2 * tot[:, 0] + tot[:, 1] + tot[:, 2], 1)
            if f.max() > best_f:
                best_f, best = float(f.max()), (ci, int(np.argmax(f)))
        ws = CANDS[best[0]]; th, md = GRID[best[1]]
        picks[P] = dict(config=ws, th=float(th), min_dist=float(md))
        for rr, p in recs:
            if p == P:
                preds[rr] = find_peaks(combo(rr, ws), height=th, distance=int(md * FPS))[0] / FPS
    res = evaluate(preds, name="ens nested (config+th+md on other pids)"); res["picks"] = picks
    print(fmt(res), flush=True)
    out.append(res)
    np.savez(f"{OUT}/ensemble_best_preds.npz", **preds)
    json.dump(out, open(f"{OUT}/ensemble_results.json", "w"), indent=1, default=str)

"""Simple baseline: gradient-boosted classifier on per-candidate features.

Candidates = every closing trough of the rule detector's jaw wave (signals.csv `jaw`, >= 0.2 s apart,
no amplitude / rhythm gate), timed like the rule chews (trough - 0.08 s).  Features = the per-frame
feature matrix (features.py) sampled at -1.0..+1.0 s around the trough (every 5 frames) + trough depth,
neighbouring-trough intervals and local face_found fraction.  Label = matched one-to-one to a key
press within 0.15 s.  LOPO; threshold tuned on one held-out training participant.
"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np, pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import features as FE, common as C

T0 = time.time()
S = FE.sids(); META = {s: FE.session_meta(s) for s in S}
OFFS = np.arange(-30, 31, 5)


def cands(s):
    f = FE.get(s)
    sig = pd.read_csv(os.path.join(FE.OUT, s, "signals.csv"))
    t = f["t"]; n = len(t)
    jaw = np.interp(t, sig.t.values, np.nan_to_num(sig.jaw.values))
    tr, pr = find_peaks(-jaw, distance=6, prominence=0.0)
    X = f["X"]
    feats = []
    for k, i in enumerate(tr):
        idx = np.clip(i + OFFS, 0, n - 1)
        prev = (i - tr[k - 1]) / 30 if k > 0 else 2.0
        nxt = (tr[k + 1] - i) / 30 if k < len(tr) - 1 else 2.0
        lo, hi = max(0, i - 15), min(n, i + 16)
        feats.append(np.r_[X[idx].ravel(), pr["prominences"][k], jaw[i], prev, nxt, f["found"][lo:hi].mean()])
    tc = t[tr] - 0.08
    return tc, np.array(feats, np.float32)


DATA = {}
for s in S:
    tc, F = cands(s); m = META[s]
    y = np.zeros(len(tc), int)
    if len(m["keys"]):
        pairs = C.match_pairs(tc, m["keys"], C.TOL)
        hit = {a for a, _ in pairs}
        y = np.array([t in hit for t in tc], int)
    ok = m["offset"] is not None and m["sync"] not in FE.BAD_SYNC and len(m["keys"]) > 0
    inspan = (tc >= m["span"][0]) & (tc <= m["span"][1]) if ok else np.zeros(len(tc), bool)
    DATA[s] = dict(t=tc, X=F, y=y, train=inspan)
print("candidates", sum(len(d["t"]) for d in DATA.values()), f"[{time.time()-T0:.0f}s]", flush=True)


def nms(t, p, th, gap):
    keep = []
    for i in np.argsort(-p):
        if p[i] < th:
            break
        if all(abs(t[i] - t[j]) >= gap for j in keep):
            keep.append(i)
    return np.sort(t[keep])


def f1(preds, ss):
    tp = nd = nl = 0
    for s in ss:
        m = META[s]; p = preds[s]; p = p[(p >= m["span"][0]) & (p <= m["span"][1])]
        tp += C.match(p, m["keys"]); nd += len(p); nl += len(m["keys"])
    return C.prf(tp, nd, nl)[2]


pids = sorted({FE.pid(s) for s in S}, key=lambda p: int(p[1:]))
trainable = [s for s in S if DATA[s]["train"].any()]
out_scores, info = {}, []
for fi, p in enumerate(pids):
    good = [q for q in pids if q != p and q not in ("P1", "P2")]   # P1/P2: face found 79% / 25%
    val = [good[(2 * fi) % len(good)], good[(2 * fi + 1) % len(good)]]
    tr = [s for s in trainable if FE.pid(s) not in [p] + val]
    Xtr = np.concatenate([DATA[s]["X"][DATA[s]["train"]] for s in tr])
    ytr = np.concatenate([DATA[s]["y"][DATA[s]["train"]] for s in tr])
    t1 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
    va = [s for s in trainable if FE.pid(s) in val]
    sc = {s: clf.predict_proba(DATA[s]["X"])[:, 1] for s in va}
    best = max(((f1({s: nms(DATA[s]["t"], sc[s], th, g) for s in va}, va), th, g)
                for th in np.arange(0.2, 0.71, 0.05) for g in (0.25, 0.3)))
    _, th, g = best
    te = [s for s in S if FE.pid(s) == p]
    for s in te:
        out_scores[s] = dict(t=DATA[s]["t"].tolist(), p=clf.predict_proba(DATA[s]["X"])[:, 1].tolist(), th=th, gap=g)
    tf = f1({s: nms(DATA[s]["t"], np.array(out_scores[s]["p"]), th, g) for s in te if s in trainable},
            [s for s in te if s in trainable])
    info.append(dict(test=p, val=val, th=float(th), gap=g, val_f1=best[0], test_f1=tf, sec=time.time() - t1))
    print(f"fold {p}: th {th:.2f} gap {g} val {best[0]:.3f} test F1 {tf:.3f} ({time.time()-t1:.0f}s)", flush=True)
os.makedirs(os.path.join(HERE, "results", "gbm"), exist_ok=True)
json.dump(out_scores, open(os.path.join(HERE, "results", "gbm", "cv_cands.json"), "w"))
json.dump(info, open(os.path.join(HERE, "results", "gbm", "cv_info.json"), "w"), indent=1)

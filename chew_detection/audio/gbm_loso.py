"""Leave-one-participant-out gradient-boosting chew detector.

  PY=/Users/sashimidabest/EarringBite/.venv/bin/python
  $PY -c "import gbm_loso; gbm_loso.sample_rows()"          # build frame sample once
  for v in base_w3 short_w3 short+long_w3 short+long_w5; do OMP_NUM_THREADS=1 $PY gbm_loso.py $v & done; wait
  OMP_NUM_THREADS=1 $PY gbm_loso.py eval                     # peak-pick + score -> outputs/gbm_results.json

1. Build frame features (gbm_features.build) per recording, keep a stratified frame sample
   (near labels |d|<=6 frames: 50 %, elsewhere: 6 %, weighted by 1/p).
2. For each of 14 participants fit HistGradientBoosting on the other 13 -> per-frame score
   for the held-out participant (OOF scores saved to gbm_cache/).
3. Peak picking (pick_peaks, absolute threshold, min_dist, light smoothing): parameters for
   participant p are chosen to maximise pooled F1 on the OOF scores of the OTHER 13
   participants only; then the held-out participant is scored with common.evaluate.
"""
import os, sys, json, time
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(v, "4")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from common import recordings, load_labels_dur, pick_peaks, match, evaluate, fmt, OUT, HERE, FPS
from gbm_features import build

CACHE = os.path.join(HERE, "gbm_cache")
os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)

VARIANTS = {
    #  name           feature groups              target
    "base_w3":      dict(groups=("base",), target=("bin", 3)),
    "short_w3":     dict(groups=("base", "short", "peak"), target=("bin", 3)),
    "short+long_w3": dict(groups=("base", "short", "peak", "long"), target=("bin", 3)),
    "short+long_w5": dict(groups=("base", "short", "peak", "long"), target=("bin", 5)),
    # (gaussian-regression target: implemented, not in the default run for compute reasons)
    "short+long_gauss": dict(groups=("base", "short", "peak", "long"), target=("gauss", 3)),
}
HGB = dict(max_iter=80, learning_rate=0.2, max_bins=63, max_leaf_nodes=31, min_samples_leaf=100,
           l2_regularization=1.0, early_stopping=False, random_state=0)
THRESH = np.round(np.linspace(0.05, 0.8, 16), 3)
MIN_DIST = [0.3, 0.35, 0.4, 0.45, 0.5]
SMOOTH = [0.0]
MAX_ROWS = int(os.environ.get("GBM_MAX_ROWS", 20000))


def group_of(name):
    if "@" in name: return "short"
    if "_minus_max" in name: return "peak"
    if any(s in name for s in ("_mean2", "_mean4", "_std2", "_std4", "_ac")): return "long"
    return "base"


def dist_to_label(lab, T):
    """|frame - nearest label frame| for every frame."""
    li = np.round(lab * FPS).astype(int)
    t = np.arange(T)
    j = np.clip(np.searchsorted(li, t), 1, max(len(li) - 1, 1))
    if len(li) == 0: return np.full(T, 10 ** 6)
    if len(li) == 1: return np.abs(t - li[0])
    return np.minimum(np.abs(t - li[j - 1]), np.abs(t - li[j]))


def sample_rows():
    p = os.path.join(CACHE, "sample.npz"); px = os.path.join(CACHE, "sample_X.npy")
    if os.path.exists(p):
        d = np.load(p, allow_pickle=True)
        if not os.path.exists(px):
            np.save(px, d["X"])
        # memory-map the big matrix; only the per-fold row subsample is copied into RAM
        return np.load(px, mmap_mode="r"), d["dist"], d["w"], d["pid"], list(d["names"])
    rng = np.random.default_rng(0)
    Xs, ds, ws, ps = [], [], [], []
    for rid, pid in recordings():
        X, names = build(rid)
        dur, lab = load_labels_dur(rid)
        dist = dist_to_label(lab, len(X))
        prob = np.where(dist <= 6, 0.5, 0.06)
        keep = rng.random(len(X)) < prob
        Xs.append(X[keep]); ds.append(dist[keep]); ws.append(1 / prob[keep]); ps += [pid] * keep.sum()
    X = np.concatenate(Xs); dist = np.concatenate(ds); w = np.concatenate(ws); pid = np.array(ps)
    np.savez(p, X=X, dist=dist, w=w, pid=pid, names=np.array(names))
    return X, dist, w, pid, names


def full_features(rid):
    p = os.path.join(CACHE, f"{rid}.npy")
    if os.path.exists(p):
        return np.load(p).astype(np.float32)
    X, _ = build(rid)
    tmp = p + f".{os.getpid()}.tmp.npy"          # atomic write (parallel variant processes)
    np.save(tmp, X.astype(np.float16)); os.replace(tmp, p)
    return X


def target(dist, spec):
    kind, k = spec
    if kind == "bin": return (dist <= k).astype(int)
    return np.exp(-0.5 * (dist / k) ** 2)


def grid_counts(scores):
    """{rid: array (n_params, 3) of tp, fp, fn} for every peak-picking parameter combo."""
    params = [(s, m, t) for s in SMOOTH for m in MIN_DIST for t in THRESH]
    out = {}
    for rid, sc in scores.items():
        _, lab = load_labels_dur(rid)
        out[rid] = np.array([match(pick_peaks(sc, t, m, smooth=s), lab)[:3] for s, m, t in params])
    return params, out


def main(selected):
    t0 = time.time()
    X, dist, w, pid, names = sample_rows()
    print(f"sample {X.shape}  pos(<=3)={np.mean(dist <= 3):.3f}  [{time.time() - t0:.0f}s]", flush=True)
    recs = recordings()
    pids = sorted(set(p for _, p in recs), key=lambda s: int(s[1:]))
    cols = {v: np.array([group_of(n) in VARIANTS[v]["groups"] for n in names]) for v in selected}
    for v in selected:
        print(f"  {v}: {cols[v].sum()} features", flush=True)

    scores = {v: {} for v in selected}
    for P in pids:
        tr = np.flatnonzero(pid != P)
        if len(tr) > MAX_ROWS:   # frame subsampling for speed (same rows for every variant)
            tr = np.sort(np.random.default_rng(int(P[1:])).choice(tr, MAX_ROWS, replace=False))
        Xtr = np.asarray(X[tr])
        models = {}
        for v in selected:
            spec = VARIANTS[v]["target"]
            y = target(dist[tr], spec)
            if spec[0] == "bin":
                m = HistGradientBoostingClassifier(**HGB)
            else:
                m = HistGradientBoostingRegressor(**HGB)
            m.fit(Xtr[:, cols[v]], y, sample_weight=w[tr])
            models[v] = m
        for rid, p in recs:
            if p != P: continue
            Xf = full_features(rid)
            for v in selected:
                m = models[v]; Z = Xf[:, cols[v]]
                scores[v][rid] = (m.predict_proba(Z)[:, 1] if hasattr(m, "predict_proba")
                                  else m.predict(Z)).astype(np.float32)
        print(f"fold {P} done [{time.time() - t0:.0f}s]", flush=True)
    for v in selected:
        np.savez(os.path.join(CACHE, f"scores_{v}.npz"), **scores[v])
    print(f"total {time.time() - t0:.0f}s")


def evaluate_saved(selected):
    """Peak-pick + score saved OOF scores; merge into outputs/gbm_results.json."""
    pids = sorted(set(p for _, p in recordings()), key=lambda s: int(s[1:]))
    results = []
    for v in selected:
        d = np.load(os.path.join(CACHE, f"scores_{v}.npz"))
        results.append(evaluate_variant(v, {k: d[k] for k in d.files}, pids))
    rp = os.path.join(OUT, "gbm_results.json")
    old = json.load(open(rp)) if os.path.exists(rp) else []
    old = [r for r in old if r["name"] not in selected]
    json.dump(old + results, open(rp, "w"), indent=1)


def evaluate_variant(v, sc, pids):
    params, cnt = grid_counts(sc)
    preds, chosen = {}, {}
    for P in pids:
        tot = sum(c for rid, c in cnt.items() if rid.split("_")[0] != P)  # training pids only
        f1 = 2 * tot[:, 0] / np.maximum(2 * tot[:, 0] + tot[:, 1] + tot[:, 2], 1)
        s, m, t = params[int(np.argmax(f1))]
        chosen[P] = dict(smooth=s, min_dist=m, thresh=float(t))
        for rid in sc:
            if rid.split("_")[0] == P:
                preds[rid] = pick_peaks(sc[rid], t, m, smooth=s)
    r = evaluate(preds, name=v)
    r["peak_params"] = chosen
    print(fmt(r), flush=True)
    return r


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "eval":
        evaluate_saved(args[1:] or [v for v in VARIANTS if v != "short+long_gauss"])
    else:
        main(args or [v for v in VARIANTS if v != "short+long_gauss"])

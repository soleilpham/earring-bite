"""Mouth-flow fill with a timing shift: LOPO over (shift, rhythm threshold) pairs."""
import itertools
import numpy as np, pandas as pd
import common as C, fill_eval as FE, fill_sources as FS
base = FE.score_variant(lambda s, th: np.array([]), 0)
def gf(s, par):
    if par is None:
        return np.array([])
    sh, th = par
    t, sc = FS.flow_cands(s)
    return FE.fill(s, t + sh, sc, th)
grid = [None] + list(itertools.product([-0.2, -0.14, -0.1, -0.05, 0.0], [0.375, 0.5, 0.6, 0.7]))
rows, perp = [], []
cache = {}
for g in grid:
    cache[g] = base if g is None else FE.score_variant(gf, g)
    if g is not None:
        p = C.pooled(cache[g]); b = C.pooled(base)
        print(g, f"dF1 {p['f1_15']-b['f1_15']:+.4f} dF1.25 {p['f1_25']-b['f1_25']:+.4f} dAud {p['f1_aud']-b['f1_aud']:+.4f} dCnt {p['cnt_err']-b['cnt_err']:+.4f}")
held, ch = [], {}
for p in FE.PIDS:
    best = max(grid, key=lambda g: C.pooled(cache[g][cache[g].pid != p])["f1_15"])
    ch[p] = best; held.append(cache[best][cache[best].pid == p])
held = pd.concat(held); b = C.pooled(base); v = C.pooled(held)
d = [C.pooled(held[held.pid == p])["f1_15"] - C.pooled(base[base.pid == p])["f1_15"] for p in FE.PIDS]
print("LOPO choices", ch)
print(f"held-out dF1 {v['f1_15']-b['f1_15']:+.4f} dF1.25 {v['f1_25']-b['f1_25']:+.4f} dAud {v['f1_aud']-b['f1_aud']:+.4f} dCnt {v['cnt_err']-b['cnt_err']:+.4f}"
      f" up/down {sum(x>1e-4 for x in d)}/{sum(x<-1e-4 for x in d)} added {held.n_add.sum()}")

"""Mouth-flow fill at fixed rhythm thresholds: added chews, their label/audio precision, pooled dF1; per participant."""
import numpy as np, pandas as pd
import common as C, fill_eval as FE, fill_sources as FS
base = FE.score_variant(lambda s, th: np.array([]), 0); bp = C.pooled(base)
gf, grid = FS.variants()["b mouth-flow fill"]
for th in grid[1:]:
    d = FE.score_variant(gf, th); p = C.pooled(d)
    print(f"th {th:.3f} add {d.n_add.sum():5d} lab-prec {d.add_lab.sum()/max(1,d.n_add.sum()):.2f} aud-prec {d.add_aud.sum()/max(1,d.n_add.sum()):.2f} "
          f"dF1 {p['f1_15']-bp['f1_15']:+.4f} dF1.25 {p['f1_25']-bp['f1_25']:+.4f} dCnt {p['cnt_err']-bp['cnt_err']:+.4f}")
d = FE.score_variant(gf, 0.5)
g = d.groupby("pid")[["n_add", "add_lab", "add_aud", "lab_in_lost"]].sum(); print(g.T.to_string())

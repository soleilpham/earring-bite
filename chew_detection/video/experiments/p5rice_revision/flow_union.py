"""Audio fill + shifted mouth-flow fill where audio has nothing within 0.25 s; and wider shift grid for flow alone."""
import numpy as np, pandas as pd
import common as C, fill_eval as FE, fill_sources as FS
base = FE.score_variant(lambda s, th: np.array([]), 0); b = C.pooled(base)
aud = FE.score_variant(lambda s, th: FE.fill(s, FS._aud(s)), 0); a = C.pooled(aud)
def summ(tag, d, ref, refp):
    p = C.pooled(d)
    dd = [C.pooled(d[d.pid == q])["f1_15"] - C.pooled(ref[ref.pid == q])["f1_15"] for q in FE.PIDS]
    print(f"{tag:40s} dF1 {p['f1_15']-refp['f1_15']:+.4f} dF1.25 {p['f1_25']-refp['f1_25']:+.4f} dAud {p['f1_aud']-refp['f1_aud']:+.4f} "
          f"dCnt {p['cnt_err']-refp['cnt_err']:+.4f}/{p['cnt_err_pooled']-refp['cnt_err_pooled']:+.4f} up/down {sum(x>1e-4 for x in dd)}/{sum(x<-1e-4 for x in dd)} add {d.n_add.sum()}")
for sh in (-0.25, -0.3):
    summ(f"flow alone shift {sh} th .5 (vs H1)", FE.score_variant(lambda s, th: FE.fill(s, FS.flow_cands(s)[0] + sh, FS.flow_cands(s)[1], .5), 0), base, b)
def uni(s, sh, th=0.5):
    A = FE.fill(s, FS._aud(s)); t, sc = FS.flow_cands(s); F = FE.fill(s, t + sh, sc, th)
    if len(F) and len(A):
        F = F[np.min(np.abs(F[:, None] - A[None, :]), axis=1) > 0.25]
    return np.sort(np.r_[A, F])
for sh in (-0.2, -0.25):
    summ(f"audio + flow({sh},.5) vs AUDIO fill", FE.score_variant(lambda s, th: uni(s, sh), 0), aud, a)
summ("audio fill vs H1", aud, base, b)

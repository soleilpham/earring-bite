"""Median lag (label - flow chew) and (audio - flow chew) for mouth-flow fill chews, per participant."""
import numpy as np, pandas as pd
import common as C, fill_eval as FE, fill_sources as FS
gf, _ = FS.variants()["b mouth-flow fill"]
rows = []
for s in FE.SIDS:
    a = gf(s, 0.375); R = FE.REF[s]
    for ref, nm in ((R["lab"], "lab"), (R["aud"], "aud")):
        if len(a) and len(ref):
            d = ref[None, :] - a[:, None]; k = np.argmin(np.abs(d), axis=1); dd = d[np.arange(len(a)), k]
            for x in dd[np.abs(dd) < 0.4]:
                rows.append(dict(pid=C.pid(s), ref=nm, lag=x))
df = pd.DataFrame(rows)
print(df.groupby(["ref"]).lag.describe().round(3))
print(df[df.ref == "lab"].groupby("pid").lag.agg(["count", "median"]).round(3).T.to_string())

"""Apply the recommended H1 rule to all 83 sessions and measure (a) chews removed, inside / outside
key-press runs, with audio support, (b) the annotation app's flags before / after (annotation_app/v2/core.py
compute_flags, default settings), (c) the P5_rice 0-22 s sanity check vs the user's corrected chews (SP.json).
Rule (H1best): group chews into bouts (gap > 2 s between consecutive chews starts a new bout); drop a bout
whose median rel_rms < 0.3, where rel_rms = 3 s RMS of the fused jaw signal BEFORE the 20 s RMS normalisation
at the chew's opening peak / median of that RMS over the session's chewing-bout frames.
Writes results/h1_apply_sessions.csv."""
import json
import os
import sys

import numpy as np
import pandas as pd

import common as C

sys.path.insert(0, os.path.join(C.ROOT, "annotation_app", "v2"))
import core  # noqa: E402

GAP, TH = 2.0, 0.3


def keep_h1(f):
    if not len(f):
        return np.zeros(0, bool)
    b = np.r_[0, np.cumsum(np.diff(f.t.values) > GAP)]
    return pd.Series(f.rel_rms.values).groupby(b).transform("median").values >= TH


rows = []
for sid in C.sessions(eval_only=False):
    f = pd.read_csv(os.path.join(C.RES, "feats", f"{sid}.csv"))
    k = keep_h1(f)
    r = dict(sid=sid, n=len(f), removed=int((~k).sum()))
    if sid in core.sessions():
        d = core.session_data(sid)
        bouts = d["bouts"]
        kept_t = f.t.values[k]
        bouts2 = [(a, b) for a, b in bouts if ((kept_t >= a - 0.3) & (kept_t <= b + 0.3)).any()]
        _, it0 = core.compute_flags(d["keys"], f.t.values, bouts, d["span"])
        _, it1 = core.compute_flags(d["keys"], kept_t, bouts2, d["span"])
        _, it2 = core.compute_flags(d["keys"], kept_t, bouts, d["span"])   # chews dropped, bouts.csv unchanged
        r["flags_after_bouts_kept"] = len(it2)
        r["nochew_after_bouts_kept"] = sum(i["kind"] == "nochew" for i in it2)
        r["nokey_after_bouts_kept"] = sum(i["kind"] == "nokey" for i in it2)
        cnt = lambda it: pd.Series([i["kind"] for i in it]).value_counts().to_dict() if it else {}
        c0, c1 = cnt(it0), cnt(it1)
        r.update(flags_before=len(it0), flags_after=len(it1),
                 **{f"{kk}_before": c0.get(kk, 0) for kk in ("lag", "far", "nochew", "nokey")},
                 **{f"{kk}_after": c1.get(kk, 0) for kk in ("lag", "far", "nochew", "nokey")})
        R = C.session_ref(sid)
        t = f.t.values
        insp = (t >= R["lo"]) & (t <= R["hi"])
        runs = C.runs(R["lab"])
        inr = np.array([any(a - .3 <= x <= b + .3 for a, b in runs) for x in t], bool)
        aud = C.matched_mask(t, R["aud"], .25)
        r.update(removed_outside_runs=int((~k & insp & ~inr).sum()), removed_inside_runs=int((~k & insp & inr).sum()),
                 removed_outside_span=int((~k & ~insp).sum()), removed_audio_supported=int((~k & insp & aud).sum()))
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(C.RES, "h1_apply_sessions.csv"), index=False)
print(df.sum(numeric_only=True).to_string())
print("sessions with any removal:", int((df.removed > 0).sum()), "/", len(df))
print(df.sort_values("removed", ascending=False).head(12).to_string(index=False))

# P5_rice sanity
f = pd.read_csv(os.path.join(C.RES, "feats", "P5_rice.csv")); k = keep_h1(f)
sp = json.load(open(os.path.join(C.ROOT, "annotation_app", "v2", "annotations", "P5_rice", "SP.json")))
user = sorted(c["t"] for c in sp["chews"] if c["t"] < 22)
print("\nP5_rice < 22 s  user:", np.round(user, 2))
for (_, r), kk in zip(f[f.t < 22].iterrows(), k[f.t.values < 22]):
    print(f"  chew {r.t:6.2f} rel_rms {r.rel_rms:5.2f} dt_wide10 {r.dt_wide10:5.2f}  -> {'keep' if kk else 'DROP'}")

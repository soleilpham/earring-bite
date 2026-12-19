"""Run the baseline detector (common.detect_ext, cfg={}) on every session, verify it reproduces
outputs/<sid>/chews.csv exactly, and cache per-chew features -> results/feats/<sid>.csv.
Also attaches lateral (H3) per-chew features: band-passed lateral channels at the chew's peak/trough.
Usage: python build_features.py [--workers 3]"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import signal

import common as C


def one(sid):
    npz = os.path.join(C.OUT, sid, "landmarks.npz")
    feats, info = C.detect_ext(npz)
    ref = pd.read_csv(os.path.join(C.OUT, sid, "chews.csv"))
    same = len(ref) == len(feats) and np.allclose(ref.t.values, feats.t.values, atol=6e-5) \
        and np.allclose(ref.prominence.values, feats.prominence.values, atol=6e-5)
    # lateral features at each chew: band-passed (raw units / nose-chin scale) peak-to-trough change
    lat, _ = C.lat_raw(npz)
    b, a = C._bp(info["fps"])
    t = info["t"]
    pk = np.searchsorted(t, feats.open_t.values); tr = np.searchsorted(t, feats.trough_t.values)
    for k, v in lat.items():
        x, _ = C.D._fill(v)
        bp = signal.filtfilt(b, a, x) if len(x) > 30 else x * 0
        sd = np.std(bp[info["ext"]]) if info["ext"].any() else np.std(bp)
        # strongest excursion within the cycle (peak .. trough), in session-SD units
        feats[f"lat_{k}"] = [np.ptp(bp[p:q + 1]) / (sd + 1e-12) if q >= p else 0 for p, q in zip(pk, tr)]
    feats["sid"] = sid
    os.makedirs(os.path.join(C.RES, "feats"), exist_ok=True)
    feats.to_csv(os.path.join(C.RES, "feats", f"{sid}.csv"), index=False)
    return sid, same, len(feats), len(ref)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    sids = C.sessions(eval_only=False)
    with Pool(a.workers) as p:
        res = p.map(one, sids)
    bad = [r for r in res if not r[1]]
    print(f"{len(res)} sessions, {len(res) - len(bad)} reproduce chews.csv exactly")
    for r in bad:
        print("MISMATCH", r)
    pd.DataFrame(res, columns=["sid", "identical", "n_new", "n_ref"]).to_csv(os.path.join(C.RES, "baseline_verify.csv"), index=False)

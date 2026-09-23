"""Build a feature cache from the regenerated windows, either earring layout.

Reads whatever channels the directory holds -- 20 for the both-earring build, 10
for the right-only build -- and writes per-channel statistics, absolute band
power and the accelerometer/PPG coherence block, with the names recorded so the
trainer can use every column without consulting a fixed list.

Temperature is excluded throughout: meal sessions were recorded in a lab and
daily wear was not, so its level separates the two recordings rather than the two
behaviours.
"""
from __future__ import annotations

import argparse, glob, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_v2 as V


def channels_of(f, T):
    out = [k for k in f.files if f[k].ndim == 2 and f[k].shape[1] == T
           and "temperature" not in k]
    return sorted(out)


def main(a):
    pat = "Study_data_P*.npz"
    files = sorted(glob.glob(os.path.join(a.windows, pat)),
                   key=lambda p: int(os.path.basename(p).split("_P")[-1].split("__")[0]
                                     .replace(".npz", "")))
    if a.outside:
        os.makedirs(a.out, exist_ok=True)
    acc = {k: [] for k in ("features", "y", "label3", "participant", "t0_ms", "food")}
    names = None
    for path in files:
        base = os.path.basename(path)
        who = "P" + base.split("_P")[-1].split("__")[0].replace(".npz", "")
        t = time.time()
        with np.load(path, allow_pickle=False) as f:
            # the window length comes from whatever channel is present: the _left
            # build has no R_ channels at all, and vice versa
            T = max(f[k].shape[1] for k in f.files if f[k].ndim == 2)
            chans = channels_of(f, T)
            raw = np.stack([f[c] for c in chans], 1)
            lab = f["eating_label"].astype(np.int64)
            t0 = f["time_ms"].astype(np.float64)
            food = f["food_label"].astype(str) if "food_label" in f.files else None
        keep = np.isfinite(raw).all(axis=(1, 2))
        raw, lab, t0 = raw[keep], lab[keep], t0[keep]
        if food is not None:
            food = food[keep]
        parts, nm = [], []
        for s in range(0, len(raw), a.chunk):
            c = raw[s:s + a.chunk].astype(np.float32)
            # rhythmicity and PPG-quality were only ever built into the v3 cache,
            # so the winning architecture has never seen them: chewing is
            # quasi-periodic where gait is metronomic (stride CV under 3%), and
            # that interval-domain difference is one of the few discriminators
            # that survives chew rate entraining to step rate
            blocks = [V.per_channel(c, chans), V.abs_power(c, chans),
                      V.coherence_block(c, chans),
                      V.rhythmicity_block(c, chans), V.ppg_quality_block(c, chans)]
            block = np.concatenate([b[0] for b in blocks], axis=1).astype(np.float64)
            # spectral moments and ratios can exceed the float32 range and become
            # inf on the cast; trees reject non-finite input outright
            parts.append(np.clip(np.nan_to_num(block, nan=0.0, posinf=1e6, neginf=-1e6),
                                 -1e6, 1e6).astype(np.float32))
            nm = sum([list(b[1]) for b in blocks], [])
        feats = np.concatenate(parts); names = nm
        if a.outside:
            np.savez(os.path.join(a.out, f"{who}_outside_features.npz"),
                     features=feats, label=lab, t0_ms=t0, participant=np.array([who]),
                     feature_names=np.array(names, dtype="<U80"))
        else:
            acc["features"].append(feats); acc["y"].append(np.where(lab == 2, -1, lab))
            acc["label3"].append(lab); acc["participant"].append(np.full(len(lab), who))
            acc["t0_ms"].append(t0)
            acc["food"].append(food if food is not None else np.full(len(lab), ""))
        print(f"  {who:5s} {len(lab):7,} windows x {feats.shape[1]} feats "
              f"({int((~keep).sum())} dropped)  ({time.time()-t:.0f}s)", flush=True)
    if not a.outside:
        c = {k: np.concatenate(v) for k, v in acc.items()}
        c["feature_names"] = np.array(names, dtype="<U80")
        np.savez(a.out, **c)
        b = c["y"] >= 0
        print(f"\n{len(c['y']):,} windows x {c['features'].shape[1]} features · "
              f"{int(b.sum()):,} binary ({(c['y'][b]==1).mean()*100:.1f}% eating)")
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--outside", action="store_true")
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())

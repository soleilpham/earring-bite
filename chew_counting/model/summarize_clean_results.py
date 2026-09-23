"""Prints a compact leaderboard of every leak-free LOSO result
(results/loso_clean_*.json) produced by this session's loso_eval.py /
ensemble_loso_clean.py / cnn_attention_loso.py, sorted by mae_per_sec.
"""
from __future__ import annotations

import glob
import json
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")

if __name__ == "__main__":
    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "loso_clean_*.json"))):
        with open(path) as f:
            d = json.load(f)
        name = os.path.basename(path).replace("loso_clean_", "").replace(".json", "")
        rows.append((name, d.get("window_sec"), d.get("mean_rounded_mae"), d.get("mae_per_sec"),
                     d.get("mean_rounded_r2"), d.get("n_features")))
        if "lr_paired" in d:
            lp = d["lr_paired"]
            rows.append((name + "+LR_paired", d.get("window_sec"), lp["mean_rounded_mae"], lp["mae_per_sec"],
                         lp["mean_rounded_r2"], d.get("n_features")))

    rows.sort(key=lambda r: (r[3] is None, r[3]))
    print(f"{'run':<48s} {'win_s':>5s} {'mae':>7s} {'mae/s':>7s} {'r2':>7s}  target<0.77")
    for name, win, mae, mps, r2, nfeat in rows:
        mark = "OK" if (mps is not None and mps < 0.77) else ""
        print(f"{name:<48s} {win!s:>5s} {mae:7.4f} {mps:7.4f} {r2:7.4f}  {mark}")

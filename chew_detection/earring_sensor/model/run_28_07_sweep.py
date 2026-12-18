"""Orchestrator for the 28-07 sweep: runs every planned individual variant
(heuristics first -- fast -- then CNN variants -- slow), appending each
result to results/sweep_28_07_log.jsonl and regenerating web_app/templates/
28-07.html after EVERY single completion, so the live page
(http://localhost:5002/28-07 during development) always reflects exactly
what's finished so far. Combos (combo_28_07.py) run separately, after this
individual sweep, since they depend on which channels/heuristics won.

Resumable: skips any tag already present in the results log, so it can be
killed and re-run without redoing finished work.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import results_io  # noqa: E402
import sweep_manifest as M  # noqa: E402
import generate_28_07_page as PAGE  # noqa: E402


def _run_one(variant: dict, window_sec: int, cnn_epochs: int, cnn_patience: int):
    tag = variant["tag"]
    existing = results_io.load_results()
    if tag in existing:
        print(f"[skip] {tag} already done", flush=True)
        return
    print(f"\n[run] {tag} ({variant['category']}) channels={variant['channels']}", flush=True)
    try:
        if variant["category"] == "heuristic":
            import peak_heuristics
            result = peak_heuristics.run_channel_loso(variant["channels"][0], window_sec=window_sec, tag=tag)
        else:
            import cnn_variant_loso
            result = cnn_variant_loso.run_variant_loso(
                variant["channels"], window_sec=window_sec, epochs=cnn_epochs, patience=cnn_patience, tag=tag)
    except Exception:
        print(f"[ERROR] {tag} failed:\n{traceback.format_exc()}", flush=True)
        return
    results_io.append_result(variant["category"], variant["label"], result)
    PAGE.generate()
    print(f"[done] {tag} -> mae_per_sec={result['mae_per_sec']:.4f}  (page regenerated)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--cnn-epochs", type=int, default=25)
    ap.add_argument("--cnn-patience", type=int, default=6)
    ap.add_argument("--only-category", type=str, default=None,
                     help="acc_kinematic_cnn|ppg_residual_cnn|heuristic -- restrict this run to one category")
    args = ap.parse_args()

    heuristics = M.heuristic_channels()
    acc_cnn = M.acc_kinematic_cnn_variants()
    ppg_cnn = M.ppg_residual_cnn_variants()

    # heuristics first (fast, ~seconds each) so the page fills in quickly,
    # then CNN variants (slow, ~10-30min each depending on channel count)
    order = heuristics + acc_cnn + ppg_cnn
    if args.only_category:
        order = [v for v in order if v["category"] == args.only_category]

    print(f"=== 28-07 sweep: {len(order)} planned variants ===", flush=True)
    for i, variant in enumerate(order, 1):
        print(f"\n--- {i}/{len(order)} ---", flush=True)
        _run_one(variant, args.window_sec, args.cnn_epochs, args.cnn_patience)

    print("\n=== individual sweep complete -- run combo_28_07.py next ===", flush=True)


if __name__ == "__main__":
    main()

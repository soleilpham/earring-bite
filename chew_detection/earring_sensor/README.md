# chew_detection/earring_sensor — leak-free chew-count regression (was `chew_counting/`)

Count the chews in an 8 s window, 10 participants, leave-one-participant-out. No
feature reads `eating_label` or `chew_times_ms`; every input is a pure function of one
window's raw acc / PPG signal.

| run (stored in `reference/`) | MAE / 8 s | MAE / s | R² |
|---|---|---|---|
| CNN + attention on `acc_x` only (28-07 sweep) | 1.198 | **0.1497** | 0.751 |
| CNN + HistGBM-hurdle blend, per-fold weight on validation | 1.226 | 0.1533 | 0.754 |
| CNN + attention on raw acc + PPG residual2 | 1.247 | 0.1558 | 0.719 |
| LightGBM hurdle, acc + residual1/2 features | 1.279 | 0.1598 | 0.744 |

> **The 0.104 MAE/s (R² 0.87) headline is not in any result file on disk.** It could not
> be traced to a run; the best stored leak-free LOSO number is 0.1497. The bilateral
> (L/R-averaged) ensemble, `model/final_ensemble_push.py`, is packaged but has no saved
> full-LOSO result. Its training was not run as part of this clean-up.

Full leaderboard, per-participant errors, the per-channel sweep and the 6,000-trial
search trace: web app → **/chew-count-loso**; the original write-up is on **/write-ups**
(`chew_count_v2/CLEAN_LOSO_README.md`).

Code copied byte for byte from the `chew-count-residual2-research` worktree's
`machine_learning_/chew_count_v2/` (that worktree is no longer in the repo), except
`generate_28_07_page.py`, which writes its page into `model/results/page/` instead of
into the web app. The web app reads the stored results from `reference/`.

## Layout

```
common_split.py        window loader + LOSO grouping (reads data/)
data/sync_data_8_sec_v2/   the 8 s windowed dataset (both earrings, 10 participants)
model/
  build_feature_cache.py        tabular features -> cache/features_8s.pkl
  build_raw_residual2_cache.py  raw acc + PPG residual2 waveforms -> cache/raw_res2_8s.pkl
  build_raw_kinematic_cache.py  position/velocity/acc/jerk + residuals -> cache/raw_kinematic_8s.pkl
  loso_eval.py                  GBM LOSO, direct or hurdle
  ensemble_loso_clean.py        GBM ensemble, L/R-averaged
  cnn_attention_loso.py         1-D CNN + self-attention pooling
  cnn_variant_loso.py           the same CNN on any channel subset (jerk, acc_x, ...)
  cnn_hurdle_blend_loso.py      CNN + HistGBM-hurdle blend
  final_ensemble_push.py        CNN + GBM blend with L/R-earring averaging
  mega_search_v3.py             6,000-trial two-phase search (P7+P8 proxy, then LOSO)
  run_28_07_sweep.py            drives cnn_variant_loso / peak_heuristics over the manifest
  summarize_clean_results.py    leaderboard over results/
  cache/                        the three 8 s caches the stored runs used
  results/                      empty; runs write here
reference/             the stored outputs (loso_clean_*.json, sweep_28_07_log.jsonl, mega search)
```

## Reproduce

Interpreter: the repo `.venv` plus `lightgbm` and `xgboost`. Do not fit LightGBM/XGBoost
in the same process as torch on macOS (OpenMP segfault); the blend scripts use
sklearn's HistGradientBoosting for that reason.

```bash
cd chew_detection/earring_sensor/model
PY=../../../.venv/bin/python
$PY build_raw_residual2_cache.py --window-sec 8        # optional, cache/ has it
$PY cnn_attention_loso.py --window-sec 8 --epochs 25 --patience 6 --batch-size 512 --tag cnn_attention_full
$PY cnn_hurdle_blend_loso.py --window-sec 8
$PY final_ensemble_push.py --window-sec 8 --epochs 25
$PY run_28_07_sweep.py                                 # the per-channel CNN sweep
$PY summarize_clean_results.py
```

## Verification (2026-09-22)

`build_raw_residual2_cache.py --window-sec 8`, run on the bundled `data/`, rebuilt
`cache/raw_res2_8s.pkl` **byte-identical** to the original, confirming the dataset is
the one the stored runs used. No model was retrained.

## Dead-code removal (2026-09-23)

Definitions unreachable from the package's scripts were removed (mainly the old
ratio train/val/test splitter in `common_split.py` and a few unused constants and
imports; the originals are no longer kept). Check after pruning: both
`cache/raw_res2_8s.pkl` and `cache/features_8s.pkl`, rebuilt with the pruned code, are
byte-identical to the originals.

## Re-check after the 2026-12-18 folder move

`common_split.load_windows(8)` loads 20 files / 70,079 windows / 10 participants, and
`build_raw_residual2_cache.py --window-sec 8` (run into a temp dir) rebuilds `cache/raw_res2_8s.pkl`
byte-identical. The
leaderboard in `reference/` (`summarize_clean_results.py` pointed at `reference/`)
matches the table above (blend 1.2264 / 0.1533 / 0.7539, CNN+attention 1.2465 / 0.1558 / 0.7190,
LightGBM hurdle 1.2788 / 0.1598 / 0.7440). Note: the repo `.venv` has no `lightgbm`/`xgboost`
installed (`pip install lightgbm xgboost` before running the GBM scripts).

# eating_detection — final eating / not-eating model

Binary eating detection from the earring: ear-agnostic rows, two ExtraTrees over
**disjoint** accelerometer and PPG feature sets, fused as `w·p_acc + (1−w)·p_ppg`,
12 s span, 12 participants, leave-one-subject-out, **no daily-wear data in training**.

| operating point | weight | threshold | LOSO macro-F1 | accuracy | recall | daily-wear specificity |
|---|---|---|---|---|---|---|
| released (spec ≥ 96%) | 0.65 | 0.41 | **0.9637** | 96.45% | 96.93% | 96.08% |
| strict (spec ≥ 97%) | 0.55 | 0.44 | 0.9605 | 96.14% | 95.67% | 97.05% |

Leave-one-food-out (`train_v5_lofo.py`): see `reference/lofo_w12.json`.
Full report: web app → **/eating-final**.

Code copied byte-for-byte from `eating_or_not_final/` (retired; no longer in the repo). Only the
files the final model needs are here; the rest of that package's experiments are
summarised in the web reports.

## Layout

```
build_cache_v2.py    stage-2 windows -> per-ear feature cache (v2b: +rhythmicity, +PPG quality)
build_cache_v3.py    both ears -> bilateral block (L/R ratio, xcorr, coherence, has_both)
features_v2.py       per-channel / abs-power / coherence / rhythmicity / PPG-quality blocks
train_v5.py          LOSO + daily wear, sensor-split fusion, threshold/weight sweep  <- the model
train_v5_lofo.py     leave-one-food-out at the released weight/threshold
summarize_final.py   operating points, curve, single-sensor, disagreement -> final_model.json
train_ear_agnostic.py, train_v4.py, crossval_windows.py, eon/   helpers imported by the above
train_final.py       refit the released recipe on all participants -> results/eating_model_final.joblib
predict_eating.py    score a recording's feature files with that model
cache/               the exact w12 caches the reference run used (in-meal + daily wear)
reference/           the stored outputs of that run (compare re-runs against these)
results/             re-runs write here (holds eating_model_final.joblib once train_final.py has run)
```

## Reproduce

Interpreter: the repo `.venv` (numpy 2.5.2, scipy 1.18.1, scikit-learn 1.9.0).
ExtraTrees uses `random_state=0`; results are deterministic.

```bash
cd eating_detection
PY=../.venv/bin/python
W=../data/processed_data/eating_or_not_windows_v2
O=../data/processed_data/outside_windows_v2

# 1. caches (optional: cache/ already holds them)
$PY build_cache_v2.py --windows $W/w12s1_left  --out cache/v2b_meal_w12_left.npz
$PY build_cache_v2.py --windows $W/w12s1_right --out cache/v2b_meal_w12_right.npz
$PY build_cache_v3.py --left $W/w12s1_left --right $W/w12s1_right --out cache/v3_meal_w12.npz
$PY build_cache_v2.py --outside --windows $O/w12s1_left  --out cache/v2b_out_w12_left
$PY build_cache_v2.py --outside --windows $O/w12s1_right --out cache/v2b_out_w12_right
$PY build_cache_v3.py --outside --left $O/w12s1_left --right $O/w12s1_right --out cache/v3_out_w12

# 2. the model (LOSO, ~15 min on 10 cores)
$PY train_v5.py --span 12 --prefix v2b --out results/v5_w12_v2b_bil.json
$PY train_v5_lofo.py --out results/lofo_w12.json

# 3. operating points
$PY summarize_final.py --probs results/v5_w12_v2b_bil_probs.npz --span 12 --results results \
    --out results/final_model.json
```

`final_model.json`'s `span_sweep_*` fields aggregate runs at other spans
(`v5_w{2..18}_v2b_bil.json`, `ear_agnostic_w*.json`) that are not part of this
package; they are shown on the /eating-final page. Every other field comes from the
probabilities file alone.

## Verification (2026-09-22)

`train_v5.py --span 12 --prefix v2b`, run from this folder on `cache/`, reproduced
`reference/v5_w12_v2b_bil_probs.npz` **bit for bit**: all 8 arrays
(`key, y, n_ears, p_acc, p_ppg, w_acc, w_ppg, w_key`; 40,086 in-meal and 251,504
daily-wear windows) are `np.array_equal`. The cache rebuild from
`data/processed_data/` was not re-run.

## Dead-code removal (2026-09-23)

Every definition not reachable from the five entry scripts was removed (e.g. the
old session loader, split and smoothing code in `eon/`, and the `main()`s of the
helper modules); the pre-prune originals were in `delete/` and are no longer in the repo. Check: the pruned
`build_cache_v2.py` / `build_cache_v3.py`, run on P10's windows from
`data/processed_data/`, produce features identical to the pre-prune code **and** to
P10's rows of the reference run's `cache/` (all arrays `np.array_equal`).
`train_v5.py`, `train_v5_lofo.py` and `summarize_final.py` were not modified.

## Deployable model (2026-11-22)

`train_final.py` refits the released recipe (v2b + bilateral, 200-tree ExtraTrees per
sensor, w = 0.65, threshold = 0.41) on **all 12 participants** from `cache/` and saves
`results/eating_model_final.joblib` (66 MB, ~2.5 min). The LOSO numbers above are the
estimate of how it does on a new person; the all-participant fit itself has no held-out score.

`predict_eating.py` scores `build_cache_v2.py` feature files (one or both earrings, plus the
optional `build_cache_v3.py` bilateral file) and writes one row per 12 s window
(`p_acc, p_ppg, p_eating, eating`). Pass a whole recording: features are z-scored within it.

```bash
$PY train_final.py
$PY predict_eating.py --left cache/v2b_out_w12_left/P5_outside_features.npz \
    --right cache/v2b_out_w12_right/P5_outside_features.npz \
    --bilateral cache/v3_out_w12/P5_outside_features.npz --out p5.csv   # 3.4% windows eating
```

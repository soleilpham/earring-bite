# Gradient-boosting frame classifier: LOSO results

Scripts: `gbm_features.py` (frame features), `gbm_loso.py` (sampling, LOSO training, peak picking, evaluation).
Scored with `common.evaluate` (±0.15 s, one-to-one), leave one participant out (14 folds).

## Method
- Features at 100 fps, robust-normalised per recording:
  - **base** (36): 16 pooled log-mel bands, 8 band log-RMS, 8 band AGC, mel_flux, 3 whitened-mel DFs.
  - **short** (+176, plus +12 peak features): 16 mel bands and 6 key DFs at offsets −150/−90/−60/−40/−20/+30/+80/+150 ms.
  - **peak**: key DF minus its rolling max over 0.3 and 0.6 s.
  - **long** (+57): 2 s and 4 s rolling mean and std of 4 coarse mel bands and 8 band log-RMS, plus envelope autocorrelation over 4 s at lags 0.4–1.0 s (max, argmax, mean) for 3 bands.
- Target: frame within ±3 (or ±5) frames of a label. Training rows come from a stratified sample: 50 % of frames within 6 frames of a label and 6 % of all other frames, weighted by 1/p. Each fold then draws a random 20k-row subset of its training rows.
- Model: sklearn `HistGradientBoostingClassifier` (80 iterations, lr 0.2, 31 leaves, 63 bins).
- Peak picking: `pick_peaks(prob, thresh, min_dist)`. For each held-out participant, thresh (0.05–0.8), min_dist (0.3–0.5 s) and score smoothing (always picks 0) maximise pooled F1 on the out-of-fold scores of the **other 13 participants only**. Those scores come from models that were trained with the held-out participant included, so a small indirect leak is possible. The held-out participant's own labels are never used. The selected values were very stable: min_dist 0.45 s and thresh 0.3 for the best variant.

## Results (LOSO)
Scored on the raw labels (before the 2026-11-23 key-repeat cleanup). On the cleaned labels: base_w3 0.515 / 0.615 / 0.561, 29.7 %, 3.67; short+long_w3 0.742 / 0.732 / 0.737, 12.2 %, 2.16 (see ../README.md).

| variant | P | R | F1 | pid-mean F1 | pid-min F1 | count err | 10s-MAE |
|---|---|---|---|---|---|---|---|
| base_w3 (no context) | 0.516 | 0.614 | 0.560 | 0.537 | 0.324 | 29.4 % | 3.66 |
| short_w3 | 0.721 | 0.728 | 0.724 | 0.694 | 0.366 | 18.0 % | 2.58 |
| **short+long_w3** | 0.742 | 0.730 | 0.736 | 0.708 | **0.426** | **12.0 %** | **2.18** |
| short+long_w5 | 0.754 | 0.722 | 0.738 | 0.708 | 0.396 | 13.0 % | 2.24 |

## Takeaways
- **Short temporal context helps most** (+0.16 F1): the burst-then-dip shape around a chew is what the model detects.
- **Long context (bout statistics and periodicity) gives a small but consistent gain**: +0.012 F1, higher precision, count error down from 18 % to 12 %, and the worst participant up from 0.37 to 0.43. This fits the idea that it suppresses speech and handling noise.
- Target width ±30 ms vs ±50 ms makes almost no difference. ±30 ms gives better count error and worst-participant F1.
- The hard participants are P3 (0.43) and P7 (0.43). P11 and P6 reach 0.90.
- Compute limits: the shared machine had a load of about 150 and was swapping. That forced 20k rows per fold and 80 trees, with OMP_NUM_THREADS=1 and one process per variant. More rows and trees should help. A Gaussian-regression target is implemented (`short+long_gauss`) but was not run.

## Reproduce
```
cd "/Users/sashimidabest/EarringBite/audio chew detection"
PY=/Users/sashimidabest/EarringBite/.venv/bin/python
$PY -c "import gbm_loso; gbm_loso.sample_rows()"   # build the frame sample once (about 6 min)
for v in base_w3 short_w3 short+long_w3 short+long_w5; do OMP_NUM_THREADS=1 $PY gbm_loso.py $v & done; wait
OMP_NUM_THREADS=1 $PY gbm_loso.py eval
```
The run writes `gbm_cache/` (sample, per-recording feature cache, OOF scores) and `outputs/gbm_results.json`.

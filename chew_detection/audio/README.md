# chew_detection/audio — contact-mic chew detector

Predict chew events from the earring contact-mic audio (`data/raw_data/Study_data_P#/P#_<food>.wav`)
using the matching Audacity point-label files (`P#_<food>.txt`, one chew time per row) as
ground truth. 84 recordings = 14 participants × 6 foods, 7.8 h, 30,859 labelled chews (30,795 after dropping 64 key repeats).

All numbers below are **participant-held-out** (no audio of a scored participant was used
to fit or tune the model that scores it). Scoring (`common.evaluate`): a predicted chew is a
hit if within ±0.15 s of a label (one-to-one); median inter-chew interval is 0.68 s.

## Results

| method | P | R | **F1** | worst pid F1 | count err / recording | 10 s count MAE |
|---|---|---|---|---|---|---|
| DSP (pre-audit): best function chosen per fold, 50 ms box smoothing | 0.555 | 0.699 | 0.619 | 0.40 | 34.7% | 3.91 |
| **DSP**: function + smoothing chosen per fold → 30–150 Hz Butterworth → TKEO → 120 ms Gaussian smoothing → 1 s rolling-median threshold → peaks | 0.622 | 0.727 | **0.670** | 0.40 | 25.3% | 3.23 |
| **DSP + post** (audit cycle 2, `outputs/dsp_preds.npz`): same, then drop peaks ≥ 40 dB above the recording's median sample-peak level (earring taps / handling) and use a recording-relative threshold max(0.1, 0.4 × median peak height); both chosen per fold. Without this step: `dsp_preds_nopost.npz` | 0.649 | 0.713 | **0.680** | 0.42 | 19.0% | 2.76 |
| **Rules, no ML** (`chew_rules.py` → `outputs/rule_dp_preds.npz`): 30–250 Hz burst that stands out and decays ≥ 4 dB fast, taps/long sounds rejected, per-recording level, then a deterministic tempo DP (one chew per cycle at the local period); 2 thresholds chosen per held-out pair | 0.709 | 0.672 | **0.690** | 0.33 | 12.4% | 2.47 |
| GBM frame classifier, band features only (no context) | 0.515 | 0.615 | 0.561 | 0.32 | 29.7% | 3.67 |
| GBM + ±150 ms context + 2–4 s rhythm/context features | 0.742 | 0.732 | 0.737 | 0.43 | 12.2% | 2.16 |
| CNN (log-mel → conv + dilated TCN → heatmap), 500 steps | 0.793 | 0.809 | 0.801 | 0.47 | 16.6% | 2.08 |
| CNN, 500 steps + augmentation (gain/noise/masks) | 0.772 | 0.785 | 0.778 | 0.42 | 21.5% | 2.51 |
| CNN, 1200 steps | 0.807 | 0.799 | 0.803 | 0.45 | 12.4% | 1.86 |
| CNN + DSP band envelopes as extra input, 1200 steps | 0.804 | 0.802 | 0.803 | 0.41 | 14.7% | 1.95 |
| Ensemble of CNN, CNN-DSP, GBM scores; member set + threshold chosen per held-out participant (pre cycle 2) | 0.839 | 0.795 | 0.816 | 0.46 | 11.0% | 1.68 |
| **Ensemble + 3 more seeds of the label-trained CNN** (cnn, cnn_dsp, gbm×0.5, cnn_s1–s3; member set + threshold chosen per held-out participant; `ensemble.py`, audit cycle 2: better in all 7 folds) | 0.852 | 0.804 | **0.827** | 0.47 | 9.9% | 1.58 |

Chance level: predictions circularly shifted at random within each recording score F1 0.33 at
±0.15 s, so 0.827 is 0.50 above chance (2026-11-23 audit). Labels are
quantised to an 85.3 ms grid (Audacity playback blocks) and 64 key-repeat labels (< 0.2 s after
the previous one) are dropped at load time (`common.dedupe_labels`); the CNN / GBM were trained
before that change (0.2% of labels, all within 85 ms of a real label). DSP, CNN and ensemble rows
and both GBM rows are scored on the cleaned labels. Two DSP design choices were made once on all recordings in `explore_spectrum.py`
(the low band and `SHIFT = 0.05` s); re-choosing SHIFT per fold with the final settings
picks 0.075 s in 13/14 folds (0.1 s once): F1 0.675 vs 0.670, median offset +4 ms vs −19 ms, so the fixed
0.05 s is slightly conservative (audit round 9).

**Audit 2026-11-23**: the earlier headline rows were selected on test data
(DSP 0.626 was the best of ~80 functions on the held-out scores; the ensemble config was picked by
pooled test F1, 0.818). Both are now chosen inside the participant-held-out loop. DSP smoothing
became Gaussian (σ = width/2) instead of a box, which merges the second transient per chew
cycle: +0.05 F1 and count error 34% → 25%.

CNN folds: 7 participant-disjoint folds (2 test participants each); threshold / min_dist chosen
on a validation participant inside the training set. GBM: 14-fold LOSO, capped at 20k
training rows / 80 trees per fold because the machine was heavily loaded (undertrained).
Ensemble / GBM peak thresholds (and the ensemble's member set) are chosen per held-out participant from the *other*
participants' out-of-fold scores; the held-out participant's labels are never used, but those
other scores come from models that did train on the held-out participant (a small, indirect
leak that affects three choices only: the member set, threshold and min_dist).

**Timing convention.** Predictions follow the labels' (annotator's) timing: the learned models
reproduce the key-press delay, and the DSP adds `SHIFT = 0.05` s. The label-free analysis
(audit, label-free pattern study) puts the audible burst peak ~45 ms before the label (~0.12 s
before the video jaw-closing trough). Subtract ~0.045 s from the learned-model / ensemble times (within a few ms of the labels) and ~0.025 s
from the DSP times (median 19 ms before the label) to get the physical burst peak. It also found the
ensemble reproduces 26% of labels that have no physical support and only 57% of confirmed chews the
annotator skipped, so its label F1 partly rewards copying the annotator.

## What was learned

1. **Where the chew is in the audio** (`explore_spectrum.py` → `outputs/event_locked_spectrum.png`):
   every label sits ~40–90 ms *after* a short (~80 ms) broadband click; contrast is strongest
   at 60–150 Hz, with secondary peaks at 2–2.5 kHz and 5–6 kHz, then a dip and the next chew
   ~0.55 s later.
2. **Filtering**: low bands win. 60–250 Hz and 30–150 Hz envelopes (log-RMS or Teager-Kaiser)
   are the best single detection functions; ≥1 kHz bands and spectral flux are worse
   (more speech/clatter).
3. **Amplify / normalise**: peak normalisation, RMS normalisation and 3 s AGC give the same
   detections once the envelope is in log units and thresholded against a rolling median
   (gain is an additive constant in log). What matters is the *adaptive* threshold
   (rolling median, 1 s) and smoothing (Gaussian, ~120 ms wide), not the absolute level.
4. **DSP failure mode** (`error_analysis.py`): ~13.6k false positives, 45% *inside* chewing
   bouts (a second transient per chew cycle) and the rest outside (speech, handling). (Before
   the Gaussian smoothing it was ~17k and count ratio 1.34.) The CNN cuts false positives 2.3×
   (to ~5.9k) and brings median predicted/true count ratio from 1.22 to 1.00, because it sees
   seconds of context.
5. **The labels are not all audible** (`label_audibility.py` → `outputs/label_audibility.txt`):
   the share of labels with no audible burst at the label time ranges 4% (P4) – 43% (P7),
   and correlates **r = −0.77** with per-participant CNN F1 (500-step CNN, raw labels). Rice has the most inaudible labels (29%;
   by F1 noodle is the hardest food), cabbage/broccoli (≈6%) the easiest. E.g. `outputs/preds_P3_rice_156.png`:
   regular 0.75 s labels over near-silence (presumably labelled from video). These labels
   explain much of the per-participant spread: on the participants whose labels are almost all
   audible (P4, P6, P10, P11; ≤ 10.3 % inaudible) the CNN reaches 0.81–0.96 F1 (0.91–0.96 except P10), and the three with the most
   inaudible labels (P7, P3, P2) score 0.47–0.64; P5 and P12 reach 0.91 despite ~21–23 % inaudible labels. They are not the whole story,
   though: scoring only against audible labels (`audible_eval.py`) lifts the ensemble just
   0.827 → 0.838, so the remaining error is also unlabelled bursts (precision) and fast/soft chews.
6. **Context is the key ingredient** for learned models: GBM goes 0.56 → 0.72 F1 by adding
   ±150 ms neighbouring frames, and long (2–4 s) rhythm features cut count error 18% → 12%.
   Augmentation hurt the CNN slightly; longer training and ensembling helped.
7. **Chew sound shape** (audit cycle 2, from video∧audio-confirmed chews).
   A chew is a 100–150 ms cluster of clicks: a 30–250 Hz rumble builds for ~100 ms, a 1–8 kHz crack peaks
   ~10 ms later (−3 dB ≈ 70 ms), fast decay (−10 dB in ~25 ms), then a 100–250 ms dip below background
   while the teeth are closed. P4, P6, P10, P12 have a weaker second click 130–170 ms after the jaw-closing
   trough (the 0.4 s refractory already suppresses it). Loudness is set by the person (78% of variance);
   the 1–6 kHz crack by the food (cabbage +4…+8 dB, beef/rice/noodle −2…−3 dB). Non-tap false positives
   share the low-band shape, so matched filters (F1 0.55) and explicit shape features don't beat the CNN;
   retiming CNN targets to the acoustic burst hurts (−0.02, the burst maximum jitters inside the cluster).
   More CNN seeds in the ensemble help in every fold; a rhythm-context re-ranker adds ~+0.005 on top
   (not adopted: below the bar on its own).
8. **Local / eating-segment amplification does not help** (audit cycle 2).
   Loud events (≥ 20 dB above median, ~3 % of frames) move the median/IQR normalisation by ~0.3 dB
   (one input unit ≈ 9 dB), so they hide almost nothing. Quiet bouts are quieter because their chews are
   weaker (3.5 dB less contrast above the local background); equalising them amplifies non-chew sounds just as
   much (chew-vs-FP AUC 0.67 global → 0.59–0.67 local). As CNN input, PCEN, rolling 2–10 s normalisation,
   loud-event clipping and per-eating-segment normalisation (audio- or even video-found segments) all scored
   F1 0.760–0.799 vs 0.806 (seed mean), with worse counts; as an extra ensemble member PCEN adds +0.0015
   (1/7 folds, count error worse). The DSP is no better with local scaling either (its 1 s rolling median is
   already local).

## Files

| step | script | output |
|---|---|---|
| decimate 48 k → 16 kHz + labels | `build_cache.py` | `cache/*.npz` |
| event-locked spectrum | `explore_spectrum.py` | `outputs/event_locked_spectrum.png` |
| band-pass / normalise / envelopes / flux | `dsp_features.py` | `features/*_dsp.npz`, `*_mel64.npy` |
| DSP peak-picking sweep, LOSO | `dsp_detect.py` | `outputs/dsp_results.json`, `dsp_preds*.npz` |
| CNN heatmap detector | `cnn_detector.py` | `outputs/cnn_results.json`, `cnn_preds_*.npz`, `cnn_logs/` |
| GBM frame classifier | `gbm_features.py`, `gbm_loso.py` | `outputs/gbm_results.json`, `gbm_notes.md`, `gbm_cache/scores_*.npz` |
| ensemble of out-of-fold scores | `ensemble.py` | `outputs/ensemble_results.json`, `ensemble_best_preds.npz` |
| rule-based detector (no ML) | `envlib.py` (band envelopes), `chew_rules.py` | `env_cache/env_*.npz`, `outputs/rule_dp_preds.npz` (README row), `rule_preds.npz` (greedy variant) |
| audible-only scoring | `audible_eval.py PREDS.npz` | `outputs/audible_eval.txt` |
| error / label analysis | `error_analysis.py`, `label_audibility.py` | stdout, `outputs/label_audibility.txt` |
| figures (scripts archived 2026-12-18; images kept) | — | `outputs/chain_*.png`, `preds_*.png` |
| shared helpers + scoring | `common.py` | |

Reproduce (interpreter: repo `.venv`):

```bash
cd chew_detection/audio; PY=../../.venv/bin/python
$PY build_cache.py && $PY dsp_features.py
$PY dsp_detect.py
$PY cnn_detector.py --variant noaug_long --aug 0 --folds 7 --steps 1200
$PY cnn_detector.py --variant dsp_long --aug 0 --dsp 1 --folds 7 --steps 1200
for s in 1 2 3; do $PY cnn_detector.py --variant noaug_long_s$s --aug 0 --folds 7 --steps 1200 --seed $s; done
$PY -c "import gbm_loso; gbm_loso.sample_rows()"; OMP_NUM_THREADS=1 $PY gbm_loso.py short+long_w3
OMP_NUM_THREADS=1 $PY gbm_loso.py eval                  # peak-pick + score the saved GBM scores
$PY ensemble.py                                         # -> F1 0.827 (last line)
$PY chew_rules.py                                       # -> rules F1 0.690 (tempo DP)
```

Disk: `cache/` 0.9 GB, `features/` 0.7 GB, `gbm_cache/` 1.5 GB, `env_cache/` 76 MB — all regenerable.
`cache/`, `features/*_mel64.npy` and the `outputs/*preds*.npz` files are also read by the annotation app.

Verified 2026-12-18 after the folder move: `ensemble.py` reproduces `ensemble_results.json` and
`ensemble_best_preds.npz` byte-for-byte (F1 0.827); `chew_rules.py` (rebuilt env cache) reproduces the audit's
stored rule predictions exactly (F1 0.690); `build_cache.py` finds all 84 wav + label pairs.

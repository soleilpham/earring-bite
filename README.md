# Eating Detection

Continuous eating detection from a wearable earring using PPG and accelerometer signals.

---

## Layout

| folder | what it is |
|---|---|
| `pipeline/` | raw recordings → cleaned, time-aligned, labelled datasets (3 stages) |
| `data/` | raw study data, `data/Study_data_P#/` (sensor `.txt`, per-food `.wav`, `activity_log.txt`) |
| `processed_outputs/` | pipeline outputs: per-session `stage_1/`, `stage_2/`, and the windowed datasets |
| `eating_detection/` | final eating / not-eating model — **0.9637 LOSO macro-F1** at 96% daily-wear specificity |
| `food_classification/` | few-shot 6-way food classifier — **0.21 → 0.44** block macro-F1 with 20–50 anchor chews |
| `chew_counting/` | leak-free chew-count regression — best stored LOSO **0.1497 MAE/s** |
| `web/` | Flask app: data tools (taps, alignment, signal viewer) and every results report |
| `delete/` | everything retired in the 2026-09-22 clean-up (experiments, archives, photos) — safe to remove once reviewed |

Each model folder is self-contained: its code, caches and stored reference outputs
live inside it, and it reads nothing outside itself except the datasets. Each has a
README with the exact reproduce commands and what was verified.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy scikit-learn torch matplotlib joblib   # models
pip install -r web/requirements.txt                            # web app + pipeline (pandas)
```

## Pipeline

```bash
# Stage 0 — normalise + validate the activity log, seed the `outside` window
python -m pipeline.stage0_clean.main
#   then hand-edit stage_0/P#_clean_activity_log_edit.txt

# Stage 1 — label every sensor row and derive wall-clock time from the earring clock
python -m pipeline.stage1_resample.main

#   MANUAL: align audio to the right earring in the /get-tap-data web UI

# Stage 2 — align the chew ground truth and build the datasets
python -m pipeline.stage2_dataset.main --window-s 4
```

Run a single participant by appending its number, e.g. `... .main 2 3`. Outputs go to
`processed_outputs/Study_data_P#/`. See `pipeline/README.md` for details.

## Web app

```bash
python3 web/app.py        # http://127.0.0.1:5001
```

The index lists every report. The final-model pages are **/eating-final** and
**/chew-count-loso**; **/write-ups** holds every README, audit and results write-up
from the retired packages, plus their three standalone reports (few-shot battery,
eating_or_not architecture suite, food-CNN summary). Those payloads were baked by
`web/bake_archive_reports.py` and are static: the site keeps working after `delete/`
is removed.

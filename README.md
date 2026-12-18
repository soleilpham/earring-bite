# Eating Detection

Continuous eating detection from a wearable earring using PPG and accelerometer signals.

---

## Layout

| folder | what it is |
|---|---|
| `web_app/` | Flask app: data tools (taps, alignment, signal viewer) and every results report |
| `annotation_app/` | chew annotation apps — `v1/` full chew review app, `v2/` video annotation (fix key-press labels against the video, synced audio) |
| `chew_detection/` | chew detectors — `audio/` (contact mic), `video/` (facial landmarks), `earring_sensor/` (leak-free chew-count regression, was `chew_counting/`; best stored LOSO **0.1497 MAE/s**) |
| `eating_detection/` | final eating / not-eating model — **0.9637 LOSO macro-F1** at 96% daily-wear specificity |
| `pipeline/` | raw recordings → cleaned, time-aligned, labelled datasets (3 stages) |
| `data/` | `raw_data/Study_data_P#/` (sensor `.txt`, per-food `.wav` + chew-tick `.txt`, video, `activity_log.txt`), `processed_data/` (pipeline outputs: per-session `stage_0/1/2`, `session_dataset_v2`, the windowed datasets), `archived/` (superseded datasets, other window sizes, `full_data.zip`) |

Each model folder is self-contained: its code, caches and stored reference outputs
live inside it, and it reads nothing outside itself except the datasets. Each has a
README with the exact reproduce commands and what was verified.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy scikit-learn torch matplotlib joblib   # models
pip install -r web_app/requirements.txt                        # web app + pipeline (pandas)
```

## Pipeline

```bash
# Stage 0 — normalise + validate the activity log, seed the `outside` window
python -m pipeline.stage0_clean.main
#   then hand-edit data/processed_data/Study_data_P#/stage_0/P#_clean_activity_log_edit.txt

# Stage 1 — label every sensor row and derive wall-clock time from the earring clock
python -m pipeline.stage1_resample.main

#   MANUAL: align audio to the right earring in the /get-tap-data web UI

# Stage 2 — align the chew ground truth and build the datasets
python -m pipeline.stage2_dataset.main --window-s 4
```

Run a single participant by appending its number, e.g. `... .main 2 3`. Inputs come from
`data/raw_data/Study_data_P#/`; outputs go to `data/processed_data/`. See
`pipeline/README.md` for details.

## Web app

```bash
python3 web_app/app.py        # http://127.0.0.1:5001
```

The index lists every report. The final-model pages are **/eating-final** and
**/chew-count-loso**; **/write-ups** holds every README, audit and results write-up
from the retired packages, plus their three standalone reports (few-shot battery,
eating_or_not architecture suite, food-CNN summary). Those payloads are static
(baked once; the bake script and its sources are retired). See `web_app/README.md`.

## Annotation app (v2: fix video chews against key presses)

Needs the study data in `data/raw_data/` (not in git) and the video detector outputs in
`chew_detection/video/outputs/` (`chews.csv`, `signals.csv`, `audio_offset.json`, `landmarks.npz`).

```bash
# one-time setup (from the repo root)
python3 -m venv .venv
.venv/bin/pip install flask numpy scipy pandas

# run
cd annotation_app/v2
../../.venv/bin/python server.py          # then open http://127.0.0.1:8770
```

1. Enter your initials (2–4 letters) when asked — editing is locked until you do.
   Reviewers FY and SP get their assigned videos under **My videos [V]**.
2. Press → for the next flag, watch the loop, then A accept · S snap to key press · D delete ·
   I add at playhead · Z undo (double-click the wave to add a chew). Press **?** for all keys.
3. Work saves automatically to `annotation_app/v2/annotations/<session>/<INITIALS>.json`;
   **Export** writes corrected chews + key-press offsets to `annotations/export/`.

Coordinator only: `make_assignments.py` creates the FY/SP split (`annotations/assignments.json`,
kept out of git so the shared list stays blind), `http://127.0.0.1:8770/compare` shows FY-vs-SP
agreement, `merge.py <session>` merges annotators. Details: `annotation_app/v2/README.md`.

The older full review app (audio + video methods, filters) still runs with
`cd annotation_app/v1 && ../../.venv/bin/python server.py --port 8768`.

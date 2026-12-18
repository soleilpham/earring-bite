# chew_detection

Three independent chew detectors for the EarringBite study. Raw recordings live in
`data/raw_data/Study_data_P#/` (repo root); each subfolder has its own README with results and details.
Interpreter: the repo `.venv` (`../.venv/bin/python` from here) unless noted.

**`audio/` — contact-mic audio.** Finds chew events in the earring's contact-mic `.wav`, scored against the
key-press labels (`P#_<food>.txt`, ±0.15 s, participant-held-out). Methods: DSP envelope peaks, a rule-based
detector (no ML), a GBM frame classifier, a log-mel CNN, and an ensemble of the CNN/GBM scores (best, F1 0.827).
Held-out predictions are in `audio/outputs/*preds*.npz` (wav time); the annotation app reads them.
```bash
cd audio; PY=../../.venv/bin/python
$PY build_cache.py && $PY dsp_features.py   # wav -> cache/, features/
$PY ensemble.py                             # ensemble from the cached out-of-fold scores (F1 0.827)
$PY chew_rules.py                           # rule-based detector (F1 0.690)
# full retraining (DSP, CNN, GBM): see audio/README.md "Reproduce"
```

**`video/` — face video.** MediaPipe Face Landmarker tracks the chin and mouth in each study `.mov`; the jaw
wave is band-passed and every jaw cycle inside a rhythmic bout is a chew. Per-session outputs in
`video/outputs/<session>/` (`chews.csv`, `audio_offset.json` video↔wav offset, `landmarks.npz`,
`frame_times.npy`, annotated `<session>_chews.mp4`); audited offsets in `video/offset_overrides.json`.
Needs its own `.venv` (mediapipe) and ffmpeg.
```bash
cd video
.venv/bin/python run_extract_all.py --workers 6   # landmarks (slow; skips finished sessions)
.venv/bin/python run_detect_all.py                # detect chews + summary.csv
.venv/bin/python render_video.py [P1_beef ...]    # annotated mp4s
.venv/bin/python tap_sync.py P5_beef              # independent offset check from the 3 calibration taps
```

**`earring_sensor/` — earring accelerometer / PPG.** Regresses the number of chews in an 8 s window from the
earring's raw acc + PPG signals (leave-one-participant-out, 10 participants; best stored run 0.150 chews/s MAE).
Bundled dataset in `earring_sensor/data/`, feature caches in `earring_sensor/model/cache/`, stored results in
`earring_sensor/reference/` (read by the web app).
```bash
cd earring_sensor/model; PY=../../../.venv/bin/python   # + pip install lightgbm xgboost
$PY cnn_attention_loso.py --window-sec 8 --epochs 25 --patience 6 --batch-size 512 --tag cnn_attention_full
$PY cnn_hurdle_blend_loso.py --window-sec 8
$PY summarize_clean_results.py
```

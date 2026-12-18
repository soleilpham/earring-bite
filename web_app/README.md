# web_app — data tools and results reports

Flask app. Run from the repo root:

```bash
python3 web_app/app.py        # http://127.0.0.1:5001
```

Needs Flask, numpy, scipy and pandas (`requirements.txt` is the full pinned set).
Note: the repo `.venv` has no pandas, so use an interpreter that does
(e.g. `pip install pandas` into `.venv`, or the system `python3`).

## What it serves

| group | pages | reads |
|---|---|---|
| tap tools | `/get-taps`, `/get-tap-data`, `/api/taps/*`, `/audio/...` | `data/raw_data/Study_data_P#/*.wav`, `data/processed_data/Study_data_P#/stage_1/`; writes `tap_annotations.json` |
| live analysis | `/signal-viewer`, `/signals`, `/ppg-lab`, `/chewing`, `/evolution` | stage 1 + `data/processed_data/session_dataset_v2/` (+ raw `.wav` for viewer audio) |
| outside dataset | `/outside-dataset` | `data/archived/outside_dataset_v2/` (legacy dataset, not rebuilt by the current pipeline) |
| image lab | `/image-lab`, `/food-roster` | `ml_data/imagelab/blocks.npz` + `imagelab_fp/` |
| frozen reports | `/eating-final`, `/chew-count-loso`, `/write-ups`, and the dated reports listed on `/` | `static/report_data/*.json`, `static/archive/` — static, baked once |

`catalog.py` is the page list the index and menu are built from, plus the 301 table
for the old date-based URLs. `core.py` holds the data roots.

`tap_annotations.json` here is **the live file**: the tap tools write it and
`pipeline/config.py:stage2.tap_annotations` reads it. (`data/raw_data/tap_annotations.json`
is an identical copy as of 2026-12-18; nothing reads it by default — only
`pipeline.stage2_dataset.session_data --raw-root data/raw_data` would.)

## Layout

```
app.py, routes/        Flask app + one blueprint per page group
core.py, catalog.py    data roots / page catalogue + legacy URL redirects
analysis_data.py       stage-1 reader + DSP for the live analysis pages
viewer_data.py, viewer_audio.py   /signal-viewer data layer
outside_data.py        /outside-dataset reader
imagelab_data.py, imagelab_fp/    /image-lab data layer
bake_colormaps.py      regenerates static/colormaps.js (run after adding a colormap)
templates/, static/    pages; static/report_data/ holds the frozen report payloads
ml_data/               request caches (gitignored, regenerated on demand)
```

## Retired 2026-12-18

Moved to `~/EarringBite_removed_2026-12-18/web_app/` (restore by moving back):

- `/chew-spectrogram` page, its asset route, `static/report_data/chew_spectrogram_manifest.json`
  and `bake_chew_spectrogram_manifest.py` — the media (`experiment/video/out/`) and the code
  that made them are no longer in the repo, so the page only showed broken images.
- `bake_archive_reports.py` — its sources (`delete/`) are gone; the payloads it baked
  (`eating_final.json`, `chew_count_clean.json`, `writeups.json`, `static/archive/`) remain and are served as-is.

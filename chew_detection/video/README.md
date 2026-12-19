# chew_detection/video — facial (jaw-landmark) chew detector

Video-based chew detection for every study video in `data/raw_data/Study_data_P#/` (repo root). A free face
landmark model tracks the chin and mouth, and each up/down jaw cycle is marked as one chew.

## Model

**MediaPipe Face Landmarker** (`models/face_landmarker.task`, Google, Apache-2.0, runs
on CPU). Per frame it gives 478 3-D face landmarks, 52 blendshapes (incl. `jawOpen`)
and a head-pose matrix. Frames are downscaled to 810 px wide before inference.

## Method

1. **Landmarks** (`extract_landmarks.py`): for every frame, save 19 key landmarks
   (chin 152, nasion 168, nose tip, inner/outer lips, mouth corners, eye corners,
   jaw angles), `jawOpen`, `mouthClose`, and head pitch/yaw/roll →
   `outputs/<session>/landmarks.npz`.
2. **Jaw signal** (`detect_chews.py`):
   * chin–nasion distance ÷ a 30 s running median of the inter-ocular distance (the chin moves
     down when the jaw opens; the slow median keeps it invariant to the person moving toward or away
     from the camera without adding the per-frame eye-landmark noise; audit round 10), and
   * the `jawOpen` blendshape.

   Each is band-passed to 0.7–2.5 Hz with a **first-order** zero-phase Butterworth (chewing
   runs about 1–2.5 chews/s), robustly z-scored, divided by its own 20 s rolling RMS (so neither
   channel dominates when its amplitude drifts), and averaged. Lip gap is also saved, but it
   is a weak chew cue because the lips are usually closed while chewing.
3. **Chewing bouts:** stretches where the jaw signal is *rhythmic*: the peak
   autocorrelation at chew-period lags (0.30–1.33 s: 0.33–1.4 s truncated to whole frames at the real ~29.996 fps; the 1.4 s end is exclusive) in a 2 s window is above
   `RHYTHM_TH` (0.375), the face is tracked, and the stretch lasts at least 1.5 s.
4. **Chews:** jaw-opening peaks inside a bout, at least 0.30 s apart (`MIN_GAP_S` = 0.33 s, truncated to 9 frames), with
   prominence ≥ 0.6 × local amplitude. Bouts are extended by half their median chew interval on each side, and a
   cycle whose mouth stays wide open (inner-lip gap > 0.04 × eye distance) is dropped (bite, talking, laughing). Each chew is **timed at the jaw-closing trough minus
   0.08 s**. With correct audio sync the labels sit about 0.25 s after the opening peak,
   0.09 s after half-closing and about 0.08 s before the trough; the trough is the most consistent
   anchor across people. `chews.csv` keeps `t` (chew time), `open_t` (peak), `trough_t`, and
   `burst_t` = trough − 0.12 s. **`t` follows the annotator's convention**: the label-free analysis
   (audit, label-free pattern study) found that the audible crush (audio burst peak) comes ~0.12 s
   before the trough and the key-press label ~45 ms after the burst, so the 0.08 s shift partly encodes
   the annotator's reaction delay. Use `burst_t` for physical timing (e.g. aligning with the earring sensors, after the wav → earring step
   in the Outputs table), `t` when comparing with the labels.
   A very large opening at the start of a bout is written to `bites.csv` as a **tag only** (its `t` is the
   opening-peak time, not the chew-time convention):
   the audit found most tagged "bites" are ordinary mid-bout chews, so they stay in the count.
4b. **Low-amplitude bouts dropped** (2026-12-18, from the P5_rice hand review): the 20 s RMS normalisation can blow
   tiny still-face ripples up to chew size (P5_rice 8–11 s: participant scooping rice, mouth closed). For each chew,
   `rel` = 3 s RMS of the fused jaw signal *before* that normalisation at the opening peak ÷ its median over the session's
   chewing frames; chews closer than 2 s form a group, and a group whose median `rel` < **0.3** is dropped
   (`LOW_AMP_BOUT_K`, `LOW_AMP_GAP_S`). Bouts left without chews are dropped too.
4c. **Face-lost fill** (`run_detect_all.FILL_SOURCES`, `detect_chews.fill_face_lost`): inside face-lost stretches
   (1 s mean of face-found ≤ 0.8 for ≥ 1 s, `FILL_MIN_LOST_S`), chews are taken from the **audio ensemble**
   (`../audio/outputs/ensemble_best_preds.npz`, moved to video time with the session offset; not used when the sync is
   `ambiguous` / `auto_unreliable`), only > 0.25 s from any detector chew. They carry `source = audio_fill` (last column of
   `chews.csv` / `bouts.csv`; detector rows say `video`), `prominence` 0, empty `rate_hz`, `open_t` = t − 0.25 s.
   **They are audio-derived, not seen in the video**; the key presses were also made by listening, so agreement with labels on
   these rows is partly circular. A per-frame fallback signal (e.g. a lip-region model) plugs in as
   `outputs/<sid>/fallback_<name>.npz` (`t`, `sig` = mouth opening up, `valid`, `fps`) + `"fallback:<name>"` in `FILL_SOURCES`
   (before `"audio"` to take precedence) → `detect_chews.fallback_chews` (same rhythm / prominence / trough rules).
5. **Validation** (`align_audio.py`, `run_detect_all.py`): the `.mov` audio track is aligned
   to the study `.wav` by two independent estimators (log-energy cross-correlation and
   GCC-PHAT on onset strength) that must agree within 20 ms (±15 s search, then ±45 s). The
   offset includes the start time of the `.mov` audio stream (48–95 ms), which a raw ffmpeg
   decode drops. Where the automatic estimate is unreliable, the audited value in
   `offset_overrides.json` is used and `audio_offset.json` / `summary.csv` say how it was
   verified (`sync`). Key-repeat labels (< 0.2 s after the previous one) are dropped, the
   `P#_food.txt` labels are moved to video time, and detections are matched one-to-one
   within **±0.15 s** (also reported at ±0.25 s, `f1_025`), only over the span both the video
   and the `.wav` cover. Frame times are the real presentation times (`frame_times.npy`,
   `retime_frames.py`), not frame index ÷ nominal fps.
6. **Annotated video** (`render_video.py`): 540p MP4 with the original audio. It shows
   the landmarks (big red dot = chin, yellow = top of nose; the line between them stretches
   when the mouth opens), a running chew counter, a red tint + big **CHEW** under the chin on each chew, a
   **BITE** tag, and a bottom panel with the jaw-movement wave (the detector's signal:
   chin-to-nose distance + jawOpen, filtered to the chewing rhythm). In the wave, up = mouth
   opening and down = jaw closing; one up-and-down is one chew cycle. The panel shows the past
   4 s and the next 2 s around a white "now" line. Each red dot is a detected chew, drawn on
   the wave at its chew time: just before the bottom of a dip, as the jaw closes and the teeth
   meet (the crunch). When a dot reaches "now" the whole picture flashes red with a big **CHEW** under the chin. Green wave = inside a
   chewing bout, grey = not chewing (no dots there).

## Outputs: `outputs/<session>/`

| file | content |
|---|---|
| `<session>_chews.mp4` | annotated video, the one to watch |
| `chews.csv` | one row per chew: trough frame, chew time `t` (s, label convention), opening peak `open_t`, `trough_t`, `burst_t` (physical, trough − 0.12 s), prominence, instantaneous rate (Hz), `source` (`video` or `audio_fill`, last column). **All times in `chews.csv`, `bouts.csv` and `bites.csv` are video time** (s from the first frame); wav time = video time − `offset_s` (from `audio_offset.json`). To reach earring (unix ms) time, also apply the main pipeline's tap alignment: `unix_ms = food_start_ms + (wav_time + audio_offset_s) × 1000`, with `audio_offset_s` from `web_app/tap_annotations.json` and the food start from the activity log (see `pipeline/stage2_dataset/align/taps.py`; left earring via the PPG link; the annotated tap offset is eyeballed, a median 61–77 ms off per `taps.py`, which limits `burst_t` → earring precision). `offset_decoded_audio_s` and `summary.csv` `align_z` describe the automatic estimate, not an audited override |
| `bouts.csv` | chewing bouts: start, end, number of chews |
| `bites.csv` | bite times |
| `signals.csv` | per-frame raw and filtered signals, plus the chewing flag |
| `plot.png` | whole-session overview: raw signals, jaw trace, chews vs audio labels |
| `landmarks.npz` | raw per-frame landmarks, blendshapes and pose |
| `audio_offset.json` | video↔wav offset used for validation (with both estimators, `reliable`, `sync`) |
| `frame_times.npy` | real frame presentation times (s), used instead of `landmarks.npz` `t` |

`outputs/summary.csv`: one row per session, with chew count, bouts, chew rate,
face-found rate, time spent chewing (`chew_time_s`, inside detected bouts), and precision / recall / F1 (±0.15 s; `f1_025` at ±0.25 s) / count error against the audio labels, and the `sync` status. `n_chews` counts the whole video; scoring uses only the span both the video and the wav cover (`n_det_scored`, `n_labels`; `count_err = n_det_scored − n_labels`).

## Reproduce

```bash
cd chew_detection/video
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt   # versions used for the audited outputs
curl -L --create-dirs -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

.venv/bin/python run_extract_all.py --workers 6   # landmarks (slowest step, ~60 fps/worker)
.venv/bin/python pipeline_watch.py --workers 3    # detect + render each session as landmarks appear
.venv/bin/python retime_frames.py                 # real frame times -> outputs/*/frame_times.npy (seconds)
.venv/bin/python run_detect_all.py                # (re)detect all + summary.csv (offsets cached in audio_offset.json)
.venv/bin/python tap_sync.py P5_beef [...]         # independent offset check from the 3 calibration slaps (prints JSON)
                                                   #   (needs web_app/tap_annotations.json: tap times in wav time)
.venv/bin/python render_video.py [P1_beef ...]    # render; skips existing mp4s (add --force to re-render the named ones)
```

Ffmpeg is required. Extraction and rendering skip finished sessions (delete a session's files, or use `render_video.py --force`,
to redo them); detection and retiming always rerun (cheap); delete `audio_offset.json` to re-estimate an offset.

## Revision 2026-12-18 (P5_rice hand review → `experiments/p5rice_revision/`)

Leave-one-participant-out (threshold chosen on 13 participants, scored on the 14th), 81 sessions with trusted sync:

| step | label F1 ±0.15 s | ±0.25 s | audio-ensemble F1 | median \|count err\| | participants up / down |
|---|---|---|---|---|---|
| before | 0.8090 | 0.8598 | 0.8051 | 4.25% | |
| + low-amplitude bouts dropped (threshold 0.3 in 14/14 folds) | 0.8144 | 0.8655 | 0.8105 | 3.52% | 13 / 0 |
| + audio fill of face-lost stretches | 0.8455 | 0.9064 | 0.8697 (circular) | 3.42% | 9 / 2 (−0.0002, −0.0006) |

`run_detect_all.py` after the change: pooled F1@0.15 0.8073 → 0.8435 (all 83), 0.8090 → 0.8455 (81 trusted). 2,901 chews
filled in 40 sessions (mostly P2 and P1, whose faces are often out of frame); 86% of them match a key press within ±0.25 s.
The dropped bouts were mostly outside key-press runs (411 of 1,792 such chews removed, only 18 heard by the audio ensemble).
Tested and **not** adopted: post-bite settle rule, lateral mouth-stretch landmarks and blendshapes (fusion or gate),
MediaPipe on a black-padded / last-face crop of the lost frames (recovers 23% of lost frames, +0.0003), lip-region optical
flow (helps P1/P2 but hurts more participants than it helps; adds nothing on top of the audio fill).
Previous outputs: `outputs_backup_2026-12-18/` (chews/bouts/bites/signals CSVs, summary.csv, old code). The annotated
`*_chews.mp4` videos were not re-rendered.

## Verification after the 2026-12-18 folder move

`run_detect_all.process()` re-run into a temp dir for P1_beef, P8_noodle and P13_rice reproduces `chews.csv`,
`bouts.csv`, `bites.csv` and `signals.csv` byte-for-byte (and the `summary.csv` F1). The face `.venv` was moved with
the folder; its script shebangs were repointed to the new path.

`experiments/lower_face/results/` is the only experiment output kept (the annotation app's optional "lower face"
lane reads it); the experiment code (lower_face, pad, open_mouth) was archived.

## Notes

* P13 had byte-identical `* copy.mov` / `* copy.wav` duplicates; they were deleted
  from the raw data on 2026-11-17. P11 noodle is named `P11_noodle.mov`, and P13/P14 videos
  have no `_video` suffix; `run_extract_all.list_videos` handles all of these.
* **The `.txt` chew labels are approximate, not ground truth.** They are timed in the
  `.wav`, which does not start in sync with the video, and they can lag or include
  false annotations. Precision, recall and F1 in `summary.csv` are therefore rough
  agreement scores, not accuracy. The video's chew detection never uses the labels; they
  were used only for sanity checks. The alignment depends on the audio
  cross-correlation; `sync` in `summary.csv` says how each offset was verified:
  `confirmed` / `corrected_audio` (audio-verified), `corrected_tap` (set from the 3 calibration slaps
  on the right earring, seen in the video), `supported` (the automatic or a local audio estimate is backed
  by the audio, the video chews or the taps), `corrected_video` (audio peak weak; chosen with the video chews as the
  witness, so video-vs-label scores there are optimistic) or `ambiguous` (excluded from pooled scores); a new session with no audited value gets
  `auto_reliable` / `auto_unreliable` from the automatic estimators.
  `tap` records the independent tap check (audit 2026-11-24): for the 70 sessions with
  tap annotations and video, the slaps confirm the offset within 30 ms in 54 (5 more are consistent but the fit is below the
  acceptance ratio) and corrected 4 (P2_rice,
  P3_chicken, P8_noodle, P8_rice; in P8_beef the 3-tap fit was a one-slap alias that the audio and label
  chew trains reject, so a tap correction is only accepted when the label-free chew-train alignment agrees); the visual contact frame lags the earring strike by a
  constant ~14 ms, scatter 9 ms.

* **P1_rice: sync tentative (−13.0 s, low confidence).** The old −3.04 s was wrong. −13.0 s aligns the experimenter
  touching the earring (video 8.9–10.75 s) with the wav's first handling-burst cluster (wav 22.3–23.4 s); the usual
  witnesses are uninformative for this session (audit cycle 2). Kept `ambiguous` (excluded
  from pooled scores) until confirmed by eye and ear.
* **P2_cabbage** has the face in only 3.3% of frames, so 0 video chews (F1 0 in the "all 82" row; excluded
  from the face-found ≥ 80% row).
* **83 sessions, not 84:** P3_beef has no video. `P9_rice_video.mov` was truncated (recording cut off, no
  "moov" index); on 2026-12-01 it was rebuilt with untrunc using P9_beef as the reference (the truncated original was in
  `Study_data_P9/_truncated_original/`, which is no longer under `data/`). The rebuilt video covers only wav 0–137 s of the 236 s session;
  face found 99.9%, offset +0.0617 s from the 3 taps (`corrected_tap`), F1 0.868 vs key presses over the overlap.

## Audit (2026-11-23)

The full audit write-up was archived on 2026-12-18. Changes made, scored on the same rules
(±0.15 s, labels deduplicated, scored span):

| sessions | F1@0.15 before → after | F1@0.25 before → after | median count error |
|---|---|---|---|
| all 82 | 0.677 → 0.807 | 0.762 → 0.858 | 6.9% → 3.9% |
| sync not ambiguous (81) | 0.680 → 0.810 | 0.765 → 0.861 | 6.5% → 4.1% |
| sync neither ambiguous nor video-recovered, face found ≥ 80% (71) | 0.720 → 0.851 | 0.807 → 0.903 | 5.4% → 3.4% |

With P9_rice added (recovered after the audit; no "before"): all 83 F1 0.807 / 0.858, count error 4.1%;
not ambiguous (82) 0.810 / 0.861, 4.2%; clean (72) 0.851 / 0.903, 3.5%.

The band, filter order, chew-time anchor and shift were chosen leave-one-participant-out
(audit 2026-11-23), and the rhythm window was shortened to 2 s in round 2
(+0.006 held-out F1 at a small cost in median count error). Round 10 replaced the per-frame inter-ocular
distance with a 30 s running median (held-out +0.0074 F1 on the verified pool, 9/13 folds > +0.005; also
better against the audio bursts, label-free; P4_broccoli, the session with the most camera-distance
change, counts worse). Round 14 divides each channel by its own 20 s rolling RMS before fusing and raised
`RHYTHM_TH` to 0.375 (held-out +0.010 F1, count error and label-free agreement both slightly better; found
after ~40 configurations, and under a fully nested test it clears +0.005 in 8/13 verified-pool folds but
only 7/14 in the wider pool, so treat the gain as modest). Cycle 2 (false-positive / false-negative review,
audit cycle 2) drops cycles with a wide-open mouth (median inner-lip gap > 0.04 ×
eye distance: a fork closing at a bite, talking, laughing) and extends each bout by half its median chew interval
(recovers missed first / last chews): held-out +0.007 F1, better agreement with the audio bursts in 11/12
participants, mean count error better but median count error 2.9% → 3.4% (not significant). The verified pool grew from 63 to 71
sessions after the tap check (it now includes harder sessions, so its F1 is lower than before). "Before"
uses the raw labels and old offsets; the other constants were tested and kept. The z-score uses
face-found frames only (round 4: removes a 2.5e8 blow-up in face-lost sessions; F1 unchanged).

**Label-free view** (audit pattern study): with video and audio as independent witnesses,
78% of video chews have an audio burst, and video finds 87% of the chews audio and labels both have.
The labels themselves miss 10% of chews both modalities confirm (30% of first and 44% of last chews
in a bout) and 7% of labels have no physical support, so label F1 near 0.85–0.9 is close to the ceiling
the labels allow (re-run on the round-14 outputs, 76 sessions with verified sync).

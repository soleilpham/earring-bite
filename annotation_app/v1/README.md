# annotation app v1 — full chew review app

A local web app for reviewing and correcting chew predictions. It shows a session's video,
synced to the earring contact-mic audio, with every chew track on one zoomable timeline and
an **editable review track** the reviewer corrects and saves.

```bash
cd annotation_app/v1
../../.venv/bin/python server.py                 # then open http://127.0.0.1:8765
../../.venv/bin/python server.py --port 8768     # another port (or: REVIEW_PORT=8768 ../../.venv/bin/python server.py)
```
Port: `--port`, else the `REVIEW_PORT` environment variable, else 8765.
Uses the repo `.venv` (Flask, numpy, scipy); the video-method worker runs with `chew_detection/video/.venv`.
Paths below are relative to the repo root unless they start with `annotation_app/v1/` or are bare app-local
paths (`reviews/`, `cache/`, `vendor/`).

**Inputs**: `data/raw_data/`, `chew_detection/video/` (outputs, `detect_chews.py`, `.venv`),
`chew_detection/audio/` (outputs, cache, features, `common.py`, `dsp_detect.py`) and `vendor/label_explain/`:
a vendored copy of the parts of the old `chew pipeline audit/cycle2/label_explain/` analysis this app reads
(`chew_rules.py`, `envlib.py`, `gui/` per-session exports, `tables/rule_results.txt`, `tables/feature_auc.txt`,
`cache/cands.npz` reduced to the columns used). The band envelopes the rules pipeline needs are built on first use
into `cache/env/` (regenerable). On first start it computes per-session scores
for the session list (about 10 s; cached in `reviews/_scores_cache.json`, recomputed
automatically when a prediction file, offset, video chew file or label file changes). Restart the
server after re-running a model: it keeps loaded files in memory.

## What is on screen

| lane | source | notes |
|---|---|---|
| video | `chew_detection/video/outputs/<s>/<s>_chews.mp4` (face overlay) or the original `.mov` | toggle "video" |
| contact mic spectrogram / waveform | `chew_detection/audio/features/<s>_mel64.npy`, `chew_detection/audio/cache/<s>.npz` | |
| audio method | CNN score curve + the chosen method's chews (`ensemble` / `cnn` / `dsp` / `rules`) | `chew_detection/audio/outputs/`, `vendor/label_explain/` |
| face: jaw signal · video chews | `signals.csv` jaw trace, `chews.csv` (tall tick = chew/closing, short = jaw-open peak), bites (orange), bouts (purple shading), face-lost (red) | `chew_detection/video/outputs/<s>/` |
| annotated labels | `data/raw_data/Study_data_P#/P#_<food>.txt` key presses | |
| **REVIEW** | your corrected chews: amber = only one model found it (pending), hollow green = both models agree and nobody has checked it, solid green = accepted by a person; letter = origin (B both models, V video, A audio, L label, + manual) | `reviews/<s>.json`, change log `reviews/log/<s>__<initials>.jsonl` |

Playback uses the video's clock. The contact-mic `.wav` is played alongside it with
`wav_time = video_time - offset` (offset from `chew_detection/video/outputs/<s>/audio_offset.json`)
and is re-synced when playback starts, twice more as the video clock settles (0.35 s and 0.9 s), and every 200 ms
(re-seeked when it is more than 30 ms off). Measured in headless Chromium (element clocks; audio output
latency not included): once settled, usually within 5 ms; at most ~15–20 ms at 0.25×–1× and ~22 ms at 2× (an
offset under the 12 ms re-sync tolerance is not corrected; 1.5× not measured); for about 0.3 s after each
play / seek / loop restart up to ~75 ms, and up to ~0.12 s just after a speed change. Under heavy CPU load
(other jobs using most cores) the offset grew to 30–90 ms (up to ~0.19 s at 2×), mostly with the video
muted; close other heavy jobs before fine timing work. Slowed playback drops in pitch (pitch-preserving time-stretch is off
because it delayed the mic by ~25 ms). The contact mic can be
amplified up to 20×. The **Scores** card shows P/R/F1 of every track against the labels,
or against your review track, at ±0.10/0.15/0.25 s, and it updates live while you edit.

**Layout (all tabs).** Left = the **player**: the main view (video, or the audio visualizer in the Audio tab),
one compact transport row (▶ · ±1 s · time · speed · 🎙 contact-mic / 🎥 video-mic volume · ◐ annotated/original
video · ⇥ follow) and one timeline bar (**Tracks ▾** · **(?)** guide · resize grip · **▾ Hide** = B), then the
timeline. Right = the **adjust panel** (drag the divider; double-click = default). The page never scrolls on a
desktop screen; the timeline scrolls inside its box. Labels are short; every card has a **?** that opens its
explanation, and hovering a control, lane name or marker gives a one-line tooltip. Advanced cards (Pipeline,
Filters, Average chew, Visualizer outside the Audio tab) start folded.

**Methods** (card at the top of the right panel, all tabs). 🎙 *Audio*: ensemble, CNN, DSP or rules
(interpretable), with its F1 vs key presses (description: tooltip / ?); it drives the audio lane, the Audio
tab, the Scores card and the review start. "compare with" draws a second method as faint ticks in the audio
lane. *Video method*: variants of the face detector computed per session by `video_methods.py` (it imports
`chew_detection/video/detect_chews.py` and runs its chain on another jaw signal; run with the face pipeline's
python, cached in `cache/video_methods/`): **current detector** (asserted equal to `chews.csv`; checked on
all 82 sessions), **chin-to-nose only**, **jawOpen only**, **closed-mouth lip fill** (FILL_lli_nt of
the audit's `cycle2/closed_mouth/step3_fusion19.py`, re-implemented in `video_methods.py`: the lower inner lip below the nose tip mixed in
where the chin channel is weak). The chosen one replaces the video chews, jaw-open ticks and jaw wave
everywhere (face lane, Video tab, Scores card, review start); its F1 is shown next to the picker.

## Comparison tabs: Audio ↔ Key press, Video ↔ Key press

The header has three tabs (T cycles them; the tab is remembered per browser, the session stays in the URL
hash, and the playhead, zoom and review state are shared). The two comparison tabs show where a detector and
the key presses agree, using the Scores card's matching (greedy one-to-one, ±tolerance, same audio model;
the counts are identical):

* **Timeline**: feature lanes, then the detector lane (audio model score + chews, or the jaw wave + video
  chews; orange = no key press nearby), your key presses (red = no detection nearby) and the **match** lane:
  green link = matched pair with key press − detection in ms (≈ 0 ms is normal: the stored detections are already in the key-press convention; medians: ensemble +3, cnn +4, dsp +19, rules +13, video +2 ms), red ▼ = missed by the
  detector, orange ▲ = detection without a key press. A faint red / orange band shows the ±tolerance window.
* **Summary**: counts, precision / recall / F1, median and middle half of the timing offset with a histogram,
  and a 10 s agreement strip (click a block to jump there).
* **Selected**: the ±0.3 s spectrogram / waveform around the selected event and each feature's value there,
  next to this session's typical value at matched chews and halfway between key presses.
* **Disagreements** list (filter by type, "still to decide", or matched pairs). Click a row, a marker or a
  tick, or press J / K: it seeks and loops ±1 s.
* **Keys differ per tab**: in the comparison tabs N = not a chew and J / K step the list; in Review, N /
  Shift+N = next / previous pending chew as before. The hint line under the timeline and the `?` table say so.
* **Verdicts**: Y = it is a chew (accepts the reviewed chew there, or adds one), N = not a chew (removes the
  one reviewed chew nearest the event, if within ±tolerance; neighbouring chews stay); both advance to the next undecided row, ⌘Z undoes. They edit the REVIEW
  track (same autosave / rev check) and are kept in `decisions` in `reviews/<session>.json`, which drives the
  "decided" progress. With no review yet, the panel offers a one-click start (models, key presses or empty).
* **Feature lanes** (choose them in Tracks ▾; the folded "Average chew" card plots the mean ±0.5 s around matched,
  missed and extra events). Audio: 30–250 Hz rumble and 1–8 kHz crack band (dB above a 2 s 30th-percentile
  floor), burst → dip (how far the level falls 50–350 ms later), rhythm strength / chew period (3 s windowed
  autocorrelation peak at 0.35–1.5 s). Video: inner-lip gap, face tracked, head pitch / yaw, rhythm of the jaw
  wave. Computed by `/api/session/<s>/features?kind=audio|video` from `chew_detection/audio/cache/<s>.npz` and
  the face outputs, cached in `cache/features/` (a first audio request takes ~2 s). More lanes can be added in
  `features_json()` in `server.py`, or by writing
  `vendor/label_explain/gui_features/<s>.json` (folder absent by default) = `{"features": [{key, name, kind: "audio"|"video",
  time: "wav"|"video", t0, dt, v, color?, unit?, help?}]}` (shown, unticked, after a server restart).
* **Label-explain analysis** (`vendor/label_explain/gui/`, wav time; read at session load,
  restart the server after it is regenerated):
  * `<s>_rule_preds.npy` is offered as audio model **"rules (interpretable)"** (hand-built rules + tempo DP,
    held out, key-press convention) wherever the audio-model selector applies (Scores card, audio tab,
    review start).
  * `<s>_labels.csv` gives each key press an evidence category. In the audio tab, "colour key presses by
    evidence" (in Tracks ▾ → Annotation, on by default) colours the key-press lane: white = audible chew
    (a_clear / a_busy / d_double), yellow = weak burst (b_*), grey = no sound (c_*), magenta = inside a
    non-chew sound (e_*), teal = timing outlier (f_*); a red foot = no detection nearby. The Selected card
    gives the category in plain words plus the analysis's `reason`. The Disagreements filter
    "key presses to re-check" lists key presses in b_weak_off, c_*, e_* and f_*.
  * `<s>_features.npz` adds the lanes "fast decay after the burst" (`decay_db`) and "rule evidence"
    (`evidence`), described from `features.json` (hover). Add more in `LX_LANES` in `server.py`.
* **Audio ↔ Key press has no video picture and runs on the contact-mic clock** (so detections / key presses
  before the video starts are reachable here; the Video tab tags them "before video" and leaves them out of
  J/K and the progress). Its main view is the **audio visualizer** of the contact mic
  as it plays (Web Audio AnalyserNode after the volume and any hear filter): a large scrolling spectrogram
  (log 20 Hz–8 kHz, rumble 30–250 Hz and crack 1–8 kHz bands marked), band level meters and an oscilloscope.
  It is a player view: a 6 s window of the session's spectrogram (log frequency) with a bold white **NOW** line
  1/3 from the left (time label on it): past on the left, upcoming on the right; key presses (white, top) and
  detections (blue, bottom) approach NOW and MATCH / MISSED / NO KEY flashes as they cross; click = seek. The
  same view when paused. A slim strip below holds the live band meters and oscilloscope of what you hear; the
  header shows "Contact mic: now m:ss.mmm" and 🎧 (original / the active hear filter). In the other tabs the
  visualizer is a folded card in the right panel.
* **Filters** card (Audio tab, right panel): the label analysis's features ranked by AUC
  (`vendor/label_explain/tables/feature_auc.txt`, target labels) with their
  leave-one-participant-out threshold and a plain-language meaning. ☑ keeps only the audio method's detections
  whose burst (highest-hL candidate of `vendor/label_explain/cache/cands.npz` in [t−0.20, t+0.05] s, as the analysis
  ties labels to bursts) passes the threshold; several stack in AUC order. It shows detections removed (grey
  dashed in the audio lane), key presses newly missed (Disagreements filter "Newly missed"),
  P/R/F1 before → after and a step chart of F1 as each ticked feature is added. The Scores card is not filtered.
  The **🎧 Hear** card plays what a feature listens to: rumble band 30–250 Hz or crack 1–8 kHz (live band-pass in the browser),
  transients = short bursts that fall fast (dec / dom / w6; server-rendered: rumble band gated by level above
  background × fast decay) or the rumble minus its 2 s background (hL; server-rendered power subtraction).
  Rendered audio is cached in `cache/hear/`. **H** switches A (filtered) / B (original); a "what you hear" lane
  shows the filtered signal. The mic stays on the video clock (same re-sync / settle logic).
* The video tab shows a message instead when the session has no video, no face-model output, a
  no_overlap sync, or (with "show anyway") an unverified sync or a face found in < 50 % of frames.

## Pipeline (layers and filters)

The **Pipeline** card (comparison tabs) breaks the selected detector into its steps; 👁 shows a step's lane on the
timeline (also Tracks ▾ → Pipeline), ☑ switches a filter step off, the slider changes its constant, **Reset**
returns to the pipeline's values. The chews are recomputed on the server (`POST /api/session/<s>/pipeline`, cached by
parameters, ~0.01–0.1 s; sliders are debounced) and used everywhere (lanes, Agreement, Scores, review start) until
Reset. The card shows F1 and its change from the default and a waterfall of the chews left after each step.

* **Video** (`video_methods.pipeline`, run in a persistent worker with the face pipeline's python): raw chin–nasion /
  IOD and jawOpen → band-pass + robust z / 20 s RMS → fused jaw wave → rhythm gate (2 s autocorrelation > 0.375,
  face tracked) → min bout 1.5 s → bout extension 0.5 × chew interval → prominence ≥ 0.6 × RMS, min gap 0.33 s →
  mouth-open filter (inner-lip gap ≤ 0.04) → chews (trough − 0.08 s). Defaults reproduce `chews.csv` exactly
  (asserted; checked on all 82 sessions), for every video method.
* **Audio** (`pipelines.py`, this server's python; imports the detectors without changing them):
  DSP (TKEO of 30–150 Hz → smoothing → rolling median → threshold + min distance → recording-relative threshold →
  loud-tap filter → +50 ms), Rules (envelope → background → candidates + evidence → long / tap rejection →
  r = evidence / typical → tempo DP → +50 ms), CNN / ensemble (member scores → weighted average → threshold +
  min distance). Defaults are the held-out run's per-participant choices; they reproduce the stored DSP, rules and
  ensemble predictions exactly. The CNN's saved scores are float16, so its recompute moves 1–4 tied peaks by
  10–80 ms; at the defaults the stored CNN chews are used.
* The feature **Filters** (AUC) stay as an optional final stage on the audio method's chews.

## Notes from the audit (2026-12-01)

* Matching everywhere (Scores, comparison tabs, session list) is the project's Python rule (`chew_detection/audio/common.py`
  `match()`: pairs within ±tol, closest first) on full-precision times, so the counts equal
  the Python recompute exactly (e.g. P4_rice ensemble ±0.10 → 325, P2_cabbage rules ±0.15 → 304, P9_rice rules
  → 155). (An optimal two-pointer match would give 327 for the first; it was not used because the reported F1s use
  the greedy rule; no extra float slack is added, as in Python.)
* Pipeline changes are kept per session and pipeline until Reset (or the "⚙ modified ✕" chip next to the
  method's F1); lanes using them are marked ⚙.
* The visualizer uses an STFT spectrogram (128 ms window, 128 log rows, 50 fps) of what you hear
  (`/api/session/<s>/vizspec?mode=`); rendered hear audio is loudness-matched (RMS) to the original.
* A 🎧 chip on the timeline bar shows an active hear filter in every tab (✕ = off; "Audio only" turns it off when
  leaving the Audio tab). The comparison tabs have a sticky decision bar (✓ Y · ✕ N · ↶ · ◀ K · J ▶ · ⟲ ·
  progress, or "▶ Review: Models / Keys / Empty" when no review exists).
* API errors are JSON; pipelines / scipy are imported at server start. The page redraws only while playing or
  when something changed (paused ≈ 1 % CPU).

## Reviewing

1. Pick a session (☰ Sessions lists them all with the number of key presses, video/audio model F1 against the key
   presses, full-face % (face model), lower-face % (mouth-and-chin tracker, where it was run), sync confidence and review status;
   type `todo` to filter unfinished ones).
2. **▶ Start review** (top right, or in the Review panel) asks for your initials, then starts from: both models merged, video chews, audio predictions, the labels, or empty.
   In the merged start, chews the video and audio models agree on always start as accepted. With
   "pre-accept events another source confirms" ticked (the default), chews only one source found also
   start as accepted when a label (other starts: a label or the other model) lies within the selected
   ±tolerance; N skips all
   accepted chews. Untick it to check the single-source chews yourself (the labels are an unreliable
   reference).
3. **Step through** (Review panel) chooses what N visits: amber (only one model found it), green unchecked (both
   models agree) or all. Press **N** to jump to the next one. It plays a ±0.75 s loop around the chew (Esc, O, a click
   outside the loop, or the amber "looping · stop" button ends it); then
   **Enter** accepts it and marks it checked by a person, **Del** deletes it, **M** moves it to the playhead, or **S/V/K** snaps it to
   the nearest audio peak / video chew / label. **A** adds a chew at the playhead.
   You can also drag chews on the Review lane, double-click the lane to add one, or shift-click a tick in
   the labels, face or audio lane to copy it into the review. **G** jumps to the next *gap*: a place where a
   label or a model fired but there is no reviewed chew nearby.
4. ⌘Z/⇧⌘Z undo/redo. Changes autosave about 1 s after each edit. Tick "session fully reviewed" when done.
   If a session is open in two tabs, a save from the out-of-date tab is refused ("changed in another tab —
   reload") instead of overwriting the other tab's work.
   Its unsaved edits are kept in `reviews/history/<session>-conflict-<rev>-<tab>.json`, and a reset from an
   out-of-date tab is refused too. A review file that cannot be read is moved to
   `reviews/history/<session>-<time>-damaged.json` and the session opens without a review.
5. Export the review as CSV (video and wav time, origin, status; all chews) or as an Audacity `.txt` in
   wav time with the accepted chews only, the same format as the original label files.

Press **?** in the app for every key.

**Change log and merging.** Every saved change (start, add, delete, move, accept, verdict, done, notes, reset) is
appended as one JSON line to `reviews/log/<session>__<initials>.jsonl`. Each reviewer writes their own file, so
reviews made on different git branches merge without conflicts (`.gitattributes` marks the files `merge=union`).
When the server starts or a session is opened, `reviews/<session>.json` is rebuilt from all log files if they hold
lines it has not applied (later timestamp wins on the same chew; the old state goes to `reviews/history/…-premerge.json`).
Commit `reviews/log/`; the `.json` state files can be regenerated from it.

**Other aids.** During playback one word, "chew", appears under the chin: green = both models (pulses when the key
press agrees too), blue = one model + key press, orange = one model alone, white = key press alone. The Scores card
has a key-press timing table (median, SD, share within ±100 ms, drift) with a plain-language reason. The transport bar
has waveform amplification (1–16× or auto-fit to the view) and a "tall" waveform. Methods → Video offers the
experimental "lower face" tracker for the sessions under `chew_detection/video/experiments/lower_face/results/`.

Saved reviews are `reviews/<session>.json`. A snapshot goes to `reviews/history/` at most every
5 min, and "reset…" archives the review there instead of deleting it. No input file is ever modified.

## Known data issues (visible in the session list)

* **P2 (all foods except noodle), P1 broccoli/cabbage**: the face model found the face in only 3–58 % of frames
  (P1_chicken 77 % and P2_noodle 70 % are also under 80 % and partly affected),
  so the video chews are mostly missing there (video F1 ≤ 0.16). Use the audio track/labels as the base.
* **Sync status** (session list, audited 2026-11-23/24; hover for the calibration-tap check): `ambiguous`
  (P1_rice) means the video↔wav offset is unresolved (the current value is known to be wrong): do not trust its alignment.
  `corrected_video` (P14_rice — its tap annotation is unusable) means the offset was chosen with the video
  chews as the witness, so video-vs-label F1 there is optimistic. `corrected_tap` (P2_rice, P3_chicken,
  P8_noodle, P8_rice) offsets were set from the three slaps on the right earring seen in the video. Offsets include
  the .mov audio-stream start (48–95 ms, median 65 ms).
* Labels: key-repeat entries (< 0.2 s after the previous label; 64 in 13 sessions) are dropped.
* P3_beef has no video (audio + timeline only). P9_rice's video was rebuilt from a truncated recording and covers only the first 137 s of its 236 s wav.

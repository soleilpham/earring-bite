# Chew annotation app v2

Correct the **video chew detector's chews** using the key presses as the reference. The app compares
each session's video chews (`chew_detection/video/outputs/<sid>/chews.csv`) with the key presses
(`data/raw_data/Study_data_P#/P#_<food>.txt`). It lists the places where they disagree ("flags"), and
you fix the chews while you watch the video with synced audio. Key presses and `chews.csv` are never changed.

```bash
cd annotation_app/v2
../../.venv/bin/python server.py        # http://127.0.0.1:8770
```

## Screen
* **Header:** the session picker (flags left / total). Next to it, this session's key-vs-video numbers,
  recomputed live from your corrected chews: keys matched, F1, median lag (key − video) and SD of the
  lag (hover for the robust SD). It also shows who else has worked on the session (e.g. `AB 12/30`,
  `SP ✓`). **All participants** opens the overview. Your initials are on the right; click them to change.
* **CHEW cue** on the video: the word CHEW flashes for 0.2 s at every video chew (blue, your corrected
  chews) and every key press (white). It is placed just right of the jaw (left if there is no room), following
  the face (`landmarks.npz`, 10 Hz). Toggle **Cue: Video · Key · Both · None** (key C, remembered); in Both
  the two words are two fixed lines (blue above white). It follows the video clock, so it stays in sync at
  any speed and after seeks.
* **Video**, with audio **Video** (room mic), **Earring** (contact mic, default; slider = volume) or **Both**.
  The audio is kept in sync with the video: it is re-synced on play, seek and speed change.
* **Graph** (one strip): the jaw wave the detector peaks on (`signals.csv` `jaw`, as drawn by
  `render_video.py`; up = mouth opening). Blue dots are video chews. White ticks along the bottom are key
  presses. An orange ▼ is a flag (green once decided); a faint orange bar along the top marks a run of
  mismatches in a row. Grey rings show where moved or deleted chews were originally. A hollow purple ring
  with "?" is a chew you marked unsure (hover = your note).
* **Right panel:** the current flag (`5 / 40`, what is wrong in a few words), then the actions,
  Prev / Next, Undo and Loop. For a flag that is part of a run, a small line ("part of 6 in a row
  (8.1–16.2 s)") offers the bulk actions.

**Resume:** each video reopens where you last were (per reviewer initials, saved in this browser); → then goes to the next flag after that point.

## Initials (required)
You must enter your initials (2–4 letters) before you can edit; until then all edits are blocked. The
initials are kept per browser, and are recorded on the file, on every decision and on every chew you edit.

## Keys (also under **?**)
| key | | key | |
|---|---|---|---|
| Space | play / pause | A | accept the chew as it is |
| ← / → | previous / next flag | S | snap the chew to the key press (or add one there) |
| , / . | 1 frame back / forward (Shift 0.1 s) | D | delete the chew |
| L | loop: 1st press = start here, 2nd = end here | I | add a chew at the playhead |
| R | everything up to the red line is reviewed (green bar; asks first if it closes 3+ open flags) | | |
| 1 2 3 | speed ¼× ½× 1× | Z | undo |
| V | my videos (your assigned list; click one to open) | ? | help |
| C | CHEW cue: Video · Key · Both · None | U | mark the chew (or flag) unsure + note; again = edit note |
| ⇧D ⇧S ⇧A | run: delete all its chews · add chews at all its key presses · keep all | ⇧U | jump to the next unsure chew / flag |

Mouse:
* Every action also has a button.
* On the graph:
  * click = seek
  * **double-click = add a chew** (placed at the mouth-open peak, see below; Alt = exact)
  * drag a blue dot = move that chew exactly where you drop it (Alt+drag = snap to the peak)
  * drag the loop's shaded edges = adjust the loop
  * drag empty space = pan; wheel / pinch = zoom
  * click an orange ▼ = open that flag
* The **Loop [L]** button turns the loop on and off.
* Opening a flag loops 1.2 s centred on it (a timing flag: centred between key press and chew) and starts at
  the loop start. The length is set under ⚙ (0.6–4 s).

## Placement: exactly where you put them
Chews go exactly where you place them: double-click on the wave, drag a dot, **I** (at the red line), or
**S / ⇧S** (0.16 s before the key press — the median lead of a reviewer's chew before the key press).
**Alt** + double-click / Alt + drag snaps to the nearest mouth-open peak of the jaw wave + 50 ms (⚙), within
±0.25 s. Each placed chew records `anchor: "exact" | "peak"`. The detector's own chews stay where they are.

## Unsure chews and notes
**U** (or **? Unsure**) marks the selected chew, or the current flag's chew, or the flag itself when it has
no chew, as unsure, and opens a one-line note (Enter saves, Esc skips). U again, or a click on the purple
note line, edits the note; **Not unsure** removes the mark. Undo covers all of it. ⇧U jumps to the next
unsure one. The on-video cue shows "CHEW?" for an unsure chew. My videos and the overview show the count
("? 2"). Notes are your own: nobody else (and no other reviewer) ever sees them.

## When a flag counts as done
A flag is done when any of these holds (the panel says which):
1. you **decided** it (A / S / D / bulk, or an add that answers its key press);
2. your own chews **already settle it** ("✓ settled by your edits"): a chew you placed now answers the key
   press (nochew), the predicted chew was deleted or moved (nokey / lag / far). Untouched predictions never count;
3. it lies in a stretch you marked **reviewed** with **R** ("Reviewed up to m:ss", green bar under the wave).

So after a model update your earlier work keeps counting, and you are not asked again about places you fixed.

## Prediction updates (retrained model)
Predictions come from `chew_detection/video/experiments/learned_model/preds/tcn_ann+audio_fill/`
(`CHEW_PREDS=rule` = the rule detector's `outputs/<sid>/chews.csv`). Each saved file records a fingerprint of
the predictions it was made on (`preds_sig`, `preds_t`). If the predictions change, opening the video carries
your work over automatically: chews you placed or moved and everything inside reviewed stretches are kept,
the new predictions fill the rest, old decisions move to `decisions_stale`, and a
`<INITIALS>.before_rebase_<time>.json.bak` backup is written first.

## Saving safeguards
* Saves go to the reviewer the video was opened for, even if initials change mid-save; switching video or
  initials waits for pending saves and asks before discarding anything unsaved.
* A file changed elsewhere (another tab, a rebase) is never overwritten: the app asks you to reload.
* Initials that are not an assigned reviewer get a warning (they are not blind).
* Flag sensitivity (⚙ k / floor) can only be changed by the coordinator, not by assigned reviewers.

## What a flag is
Key presses (wav time + sync offset = video time) are matched one-to-one to the original video chews:
closest pair first, within ±0.25 s, only where both the video and the earring audio exist. For each matched
pair, lag = key − chew. The session's typical lag is the median, and its spread is MAD × 1.4826. The flags are:
* **video chew N ms early / late vs key**: the lag is outside median ± max(k × spread, floor). The defaults
  are k = 3 and floor = 60 ms (change them under ⚙). This flag is also raised for an unmatched key press with
  an unmatched chew within 0.3 s ("far").
* **no video chew for this key press**: every unmatched key press (a repeat < 0.2 s after a press is ignored).
* **video chew without key press**: every unmatched video chew.

Every mismatch inside the part where video and earring audio overlap is its own flag, and ← / → visit them
in time order. Same-kind mismatches less than 1.5 s apart form a **run** (faint orange bar). For a run
there are bulk actions: **⇧D** delete all its video chews, **⇧S** add chews at all its key presses, **⇧A**
keep all. A bulk action decides every still-open flag of the run at once, as one decision per flag (tagged
`bulk`), and undoes in one step. Over all 83 sessions there are 8324 flags (5083 key presses without a chew,
2553 chews without a key press, 365 timing, 323 far) in 1141 runs. Sessions with poor face tracking (e.g. P2)
have many key presses without a video chew. Flags are recomputed whenever `chews.csv` / `bouts.csv` / the
labels / the offset change.

## Files (one per annotator, so nobody's edits mix)
* `annotations/<sid>/<INITIALS>.json`: your corrected chews (video time, `by` on the ones you edited) and
  your decision per flag (who and when), `flag_notes` (flags you marked unsure) and `log` (unsure mark /
  note / unmark edits). Each person writes only their own file. It is saved
  automatically with an atomic write, and a save from an out-of-date tab of the same person is refused.
  Opening a session loads only your own file, or starts from the original predictions.
* **Export** writes two files. `annotations/export/<sid>_<INITIALS>_chews.csv` has the `chews.csv` columns
  first and unchanged, so it is a drop-in replacement, followed by `edit` (original / moved / added),
  `t_original`, `key_t` (the matched key press, video clock), `lag_ms` (key_t − t), `match` (matched /
  no_key / outside_audio), `by`, `unsure` (0/1), `note` (CSV-quoted) and `anchor` (peak / exact; empty
  = the detector's placement). `<sid>_<INITIALS>_keys.csv` lists every key press in the video:
  `key_t`, `key_t_wav` (the label file's clock), the matched `chew` number, `lag_ms` and `match` (matched /
  no_chew). Matching is the app's greedy ±0.25 s rule on the corrected chews. In the chews file, untouched
  chews keep their row; moved and added chews get frame, trough_t and burst_t derived from `t`.
* **Merge** (on request only): the **Merge** button in the overview, or
  `../../.venv/bin/python merge.py <sid>|--all`. It writes `annotations/merged/<sid>.json`:
  * A change is applied only where every annotator made the same one: same delete; moves within 40 ms of
    each other; added chews within 50 ms of each other.
  * Every disagreement is listed under `conflicts`, with what each person did, and the original
    prediction is kept there.
  * A chew or flag that anyone marked unsure goes to `conflicts` too (with everyone's notes under `unsure`)
    and is not applied.
  * `flags` lists each annotator's decision per flag.
* `annotations/_settings.json`: k, floor, loop length and the chew-after-peak offset.

## Two reviewers, blind overlap (FY, SP)
* `../../.venv/bin/python make_assignments.py --reviewers FY SP` has been run once. It wrote
  `annotations/assignments.json` and refuses to overwrite it without `--force`; `--show` prints the split.
  * 17 of the 83 videos (20%) are reviewed by both FY and SP, spread over the participants and foods.
  * The other 66 are split 33/33, balanced per participant and by number of flags.
  * Each person's queue is shuffled with its own seed, so shared videos are mixed in with their own.
* **Blind:** with initials FY or SP (any case), the header list shows all 83 videos: "My videos (50)" in
  that person's queue order, then "Other videos (33)" by name; the side list (**My videos [V]**) shows only
  their 50. Any video can be opened and edited (in the person's own file). The app never shows anybody else's
  work or which videos are shared. The server enforces this: other people's files,
  annotator lists, the shared list, merge and compare are never returned to FY or SP.
  Any other initials see all videos (coordinator view).
* **Compare** (after review): open `http://127.0.0.1:8770/compare` (not linked from the app; refused to FY
  and SP) or run `../../.venv/bin/python compare.py`. On the shared videos it shows:
  * how many are completed by both, one or none of the reviewers;
  * flag decisions: % agreement, Cohen's kappa (<0.4 poor, 0.4–0.6 moderate, 0.6–0.8 good, >0.8 excellent)
    and the confusion table;
  * FY vs SP corrected chews: F1, precision and recall at ±0.10 s and ±0.05 s, and the median time difference;
  * each reviewer's changes (moved / deleted / added) and their F1, lag and SD vs the key presses, next to
    the original predictions;
  * unsure chews: how many each marked, how many the same chew (±0.10 s), and the chew F1 with and without
    every chew either marked unsure;
  * a one-line verdict.

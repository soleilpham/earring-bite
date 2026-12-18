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
* **Video**, with audio **Video** (room mic), **Earring** (contact mic, default; slider = volume) or **Both**.
  The audio is kept in sync with the video: it is re-synced on play, seek and speed change.
* **Graph** (one strip): the jaw wave the detector peaks on (`signals.csv` `jaw`, as drawn by
  `render_video.py`; up = mouth opening). Blue dots are video chews. White ticks along the bottom are key
  presses. An orange ▼ is a flag (green once decided), and grey rings show where moved or deleted
  chews were originally.
* **Right panel:** the current flag (`5 / 18`, what is wrong in a few words), then the actions,
  Prev / Next, Undo and Loop.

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
| 1 2 3 | speed ¼× ½× 1× | Z | undo |

Mouse:
* Every action also has a button.
* On the graph:
  * click = seek
  * **double-click = add a chew.** It snaps to the jaw-closing dip within ±0.1 s, using the detector's
    convention chew = dip − 80 ms. Hold Alt to place it exactly.
  * drag a blue dot = move that chew
  * drag the loop's shaded edges = adjust the loop
  * drag empty space = pan; wheel / pinch = zoom
  * click an orange ▼ = open that flag
* The **Loop [L]** button turns the loop on and off.
* Opening a flag seeks 1.5 s before it and loops 3 s.

## What a flag is
Key presses (wav time + sync offset = video time) are matched one-to-one to the original video chews:
closest pair first, within ±0.25 s, only where both the video and the earring audio exist. For each matched
pair, lag = key − chew. The session's typical lag is the median, and its spread is MAD × 1.4826. The flags are:
* **video chew N ms early / late vs key**: the lag is outside median ± max(k × spread, floor). The defaults
  are k = 3 and floor = 60 ms (change them under ⚙). This flag is also raised for an unmatched chew right
  next to an unmatched key press.
* **no video chew for this key press**: the video detector is in a chewing bout but found no chew there.
* **video chew without key press**: an unmatched chew inside a run of key presses.

Flags closer than 0.3 s are one item. Snap puts the chew at key − typical lag, so it keeps the video convention.
Sessions with poor face tracking (e.g. P2) have few video chews and therefore few flags.

## Files (one per annotator, so nobody's edits mix)
* `annotations/<sid>/<INITIALS>.json`: your corrected chews (video time, `by` on the ones you edited) and
  your decision per flag (who and when). Each person writes only their own file. It is saved
  automatically with an atomic write, and a save from an out-of-date tab of the same person is refused.
  Opening a session loads only your own file, or starts from the original predictions.
* **Export** writes `annotations/export/<sid>_<INITIALS>_chews.csv`, with the same columns as `chews.csv`.
  Untouched chews keep their row. For moved or added chews, frame, trough_t and burst_t are derived from
  `t`, and for added chews open_t and prominence are left empty.
* **Merge** (on request only): the **Merge** button in the overview, or
  `../../.venv/bin/python merge.py <sid>|--all`. It writes `annotations/merged/<sid>.json`:
  * A change is applied only where every annotator made the same one: same delete; moves within 40 ms of
    each other; added chews within 50 ms of each other.
  * Every disagreement is listed under `conflicts`, with what each person did, and the original
    prediction is kept there.
  * `flags` lists each annotator's decision per flag.
* `annotations/_settings.json`: the k and floor values.

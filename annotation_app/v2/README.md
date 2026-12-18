# Chew annotation app v2

Fix the key-press chew labels against the video. The app compares each session's key presses
(`data/raw_data/Study_data_P#/P#_<food>.txt`) with the video chew detector
(`chew_detection/video/outputs/<sid>/chews.csv`), lists the places where they disagree ("flags"),
and lets you fix each one while watching the video with synced audio.

```bash
cd annotation_app/v2
../../.venv/bin/python server.py        # http://127.0.0.1:8770
```

## Screen
Video · one timeline (white = key press, blue = video chew, orange ▼ = flag, green ▼ = checked, red = playhead)
· right panel with the current flag and the actions. Audio: **Video** (room mic), **Earring** (contact mic,
default; slider = volume) or **Both**, kept in sync with the video (re-synced on play / seek / speed change).
A session with uncertain sync (e.g. P1_rice) shows "⚠ sync uncertain".

## Keys (also in the app under **?**)
| key | | key | |
|---|---|---|---|
| Space | play / pause | A | accept (keep the key press) |
| ← / → | 1 frame (Shift: 0.1 s) | S | snap the key press to the video chew |
| N / J | next flag | D | delete the key press |
| P / K | previous flag | I | add a key press at the playhead |
| 1 2 3 | speed ¼× ½× 1× | Z | undo |
| L | loop on/off | ? | help |

Mouse: every action has a button; on the timeline click = seek, drag a white tick = move that key press,
drag empty space = pan, wheel / pinch = zoom, click an orange marker = open that flag.
Opening a flag seeks 1.5 s before it and loops 3 s.

## What a flag is
Key presses (wav time + sync offset = video time) are matched one-to-one to video chews, closest pair first,
within ±0.25 s. For the matched pairs, lag = key press − video chew; the session's typical lag is the median and
its spread is MAD × 1.4826. Flags (only where video and earring audio overlap):
* **key press N ms late / early** — lag outside median ± max(k × spread, floor) (default k = 3, floor = 60 ms; ⚙);
  or a key press with no chew within 0.25 s that sits next to a chew with no key press.
* **no video chew** — a key press with no video chew although the video detector is in a chewing bout.
* **no key press** — a video chew with no key press, inside both a video chewing bout and a run of key presses.
* **double key press** — a key press < 0.2 s after the previous one.

Flags closer than 0.3 s are one item. **Snap** puts the key press at video chew + typical lag, so it keeps the
same timing convention as the rest of the session. Sessions without usable video chews (e.g. P2) have few or no flags.

## Where corrections go
* `annotations/<sid>.json` — corrected key presses (wav time), your decision per flag, who / when. Saved
  automatically (atomic write; a save from an out-of-date tab is refused). The raw `.txt` is never changed.
* **Export** writes `annotations/export/<sid>.txt` in the original label format (start, end, label; wav time;
  untouched lines are copied exactly).
* `annotations/_settings.json` — k and floor.

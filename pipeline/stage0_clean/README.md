# Stage 0 — `stage0_clean`

Turns `data/raw_data/Study_data_P#/activity_log.txt` into the two logs the rest of the
pipeline reads. **Nothing else in the pipeline builds, normalises or validates an
activity log** — stages 1 and 2 both import `activity_log.py` from here to find
and parse it, so there is exactly one answer to "which log is in force".

```
data/raw_data/Study_data_P#/activity_log.txt   ─┐
data/raw_data/Study_data_P#/Earring*_data.txt  ─┴─► stage_0/P#_clean_activity_log.txt
                                            stage_0/P#_clean_activity_log_edit.txt
```

## Run it

```bash
python -m pipeline.stage0_clean.main                 # all sessions
python -m pipeline.stage0_clean.main 2 3             # participants 2 and 3
python -m pipeline.stage0_clean.main 2 --regenerate-edit
python -m pipeline.stage0_clean.main --outside-max-min 45
```

## Step by step

### 1. Check the raw session is complete — `check_and_clean.py`

`_missing_required_files` requires, before anything is written:

- all six foods present as both `P#_<food>.wav` and `P#_<food>.txt`,
- at least one `Earring*_data.txt`,
- `activity_log.txt`.

A session missing any of these is reported and skipped. P6 fails here (no sensor
files) and always has.

### 2. Normalise every log line — `_normalize_lines`

The raw log is free text a person typed on a phone: `start eating broccoli`,
`finished the noodles`, `P2 traveling`. Each line becomes `"<action> <food>"`:

- **food** — the first of `config.files.foods` that appears as a substring, with
  `noodles` mapped to `noodle`. A line naming no food is dropped from the clean
  log entirely.
- **action** — `end` if the line contains any of `config.log_markers.end_markers`
  (`end`, `stop`, `finish`), otherwise `start`.

Output keeps the original timestamp and datetime columns verbatim.

### 3. Validate the food sequence — `_sequence_is_valid`

Every food in `config.files.foods` must appear **exactly once, as a consecutive
`(start, end)` pair, in that order**. `_check_group` rejects three distinct
mistakes a same-food-different-action check would miss: a missing half, a
duplicated marker, and an `end` logged before its `start`.

**If validation fails, nothing is written and the session is reported as
failed.** When an edit to `activity_log.txt` doesn't seem to take, look for the
`WARN`/`FAILED` line naming the offending food. P1 fails here (`rice` appears
more than twice consecutively).

### 4. Write the two logs — `_write_clean_log`, `edit_log.py`

```
data/processed_data/Study_data_P#/stage_0/
├── P#_clean_activity_log.txt        # the session: six foods, nothing else
└── P#_clean_activity_log_edit.txt   # the same + the tail — EDIT THIS
```

`P#_clean_activity_log.txt` is regenerated from raw on every run.

`P#_clean_activity_log_edit.txt` is **written once and never overwritten** —
being hand-corrected is its entire purpose. `--regenerate-edit` rebuilds it,
discarding your edits. It contains, merged in timestamp order:

1. every line of the clean log,
2. a seeded `start outside` / `end outside` pair,
3. every raw `activity_log.txt` line timestamped after the last food bout,
   verbatim, including the ones naming no food.

The tie-break in `write_edit_log` settles equal timestamps deliberately: a
session line sorts ahead of a post-session line recorded in the same
millisecond, and `start outside` sorts ahead of the participant's own notes, so
the window opens before anything it is meant to contain.

## The `outside` interval — why the hand edit matters

```
1782330291256, 2026-06-24 15:44:51, start outside
1782365359579, 2026-06-25 01:29:19, end outside
```

Seeded to span the last food's `end` (plus `stage0.outside_start_gap_ms`, 0) to
the last raw sensor sample, found by `_last_sensor_sample_ms` — which scans
every sensor file rather than seeking to the end, because a BLE reconnect can
deliver the last line out of order.

This pair is what makes the tail reachable at all: **stage 1 builds its entire
outside family from it, and that family is the eating-or-not evaluation set.** A
session with no `start outside` simply has no outside data (P9, P11).

The automatic `end outside` is a starting point, not an answer. It runs to the
last sample and cannot tell when the earrings came off. On this dataset those
tails run 0.04 h (P9) to 41.9 h (P12) — ~22M rows — and the effective packet
rate over them falls to 4–20 Hz because the earrings sat off-body with
intermittent BLE. Uncapped, most of `outside` is therefore not "a person who is
not eating" but **"no person"**, a negative class a model can separate on device
handling alone.

**Pull `end outside` back to when the participant actually stopped wearing
them.** `--outside-max-min` applies a blanket cap instead.

`_report_post_session_eating` prints the post-session lines mentioning eating
(`eat`, `meal`, `snack`, `drink`, `lunch`, `dinner`, `breakfast`, minus
study/data-plotting lines) — those are the ones worth turning into
`start <name>` / `end <name>` pairs by hand. Without that, real eating enters the
dataset labelled as not-eating.

Editing food boundaries here works too; every later stage reads this file.

## What the other stages take from here

| function | used by | for |
|---|---|---|
| `resolve_log` | stages 1, 2 | which log file is in force (`_edit` beats generated, `stage_0/` beats `stage_1/`) |
| `read_intervals` | stages 1, 2 | every closed `start`/`end` pair as `(name, start_ms, end_ms)` |
| `read_open_starts` | stage 1 | `start` markers with no `end`, which get `stage1.open_end_ms` |
| `read_outside_window` | stages 1, 2 | the `outside` pair itself |

`read_intervals` pairs a `start` with the **next** `end` of the same name (FIFO),
so `start, start, end` pairs the first start instead of silently dropping it.
Lines that never became a pair stay inert: `P2 traveling` partitions to an action
of `"P2"`, which is neither `start` nor `end`.

## Config (`pipeline/config.py`)

| Key | Meaning |
|---|---|
| `files.foods`, `files.food_exts`, `files.sensor_files` | what a complete session must contain |
| `log_markers.start_markers` / `end_markers` | words that decide `start` vs `end` |
| `stage0.max_consecutive` | food repeat limit (2 = one start, one end) |
| `stage0.outside_label` | the marker naming the tail (`outside`) |
| `stage0.outside_start_gap_ms` | gap between the last food's end and `start outside` |
| `stage0.outside_max_ms` | blanket cap on the seeded window (`--outside-max-min`) |

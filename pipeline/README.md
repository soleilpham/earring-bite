# Pipeline

Raw earring sensor recordings + a hand-typed activity log + per-food chew audio
→ aligned, labelled datasets for eating detection.

Three stages. Each reads the previous stage's output and writes new files;
**nothing is ever edited in place**, so re-running one stage never disturbs the
others. Every stage has its own `README.md` with the step-by-step detail.

| stage | package | turns | into |
|---|---|---|---|
| **0** | [`stage0_clean/`](stage0_clean/README.md) | raw activity log + raw sensor files | two cleaned logs, one of them hand-editable |
| **1** | [`stage1_resample/`](stage1_resample/README.md) | raw sensor files + the log | labelled rows with wall-clock timestamps, in two families |
| **2** | [`stage2_dataset/`](stage2_dataset/README.md) | those rows + chew audio ticks | three aligned `.npz` datasets |

## Flow

```mermaid
flowchart TD
    subgraph RAW["data/raw_data/Study_data_P#/"]
        AL["activity_log.txt<br/><i>free text, typed on a phone</i>"]
        SENS["Earring*_data.txt<br/><i>both earrings, 50 Hz</i>"]
        WAV["P#_&lt;food&gt;.wav<br/><i>contact mic</i>"]
        TICK["P#_&lt;food&gt;.txt<br/><i>chew ticks, audio seconds</i>"]
    end

    subgraph S0["STAGE 0 — clean"]
        NORM["normalise + validate<br/>six foods, one start/end pair each"]
        EDIT["seed the <code>outside</code> window<br/><b>hand-edit this file</b>"]
    end

    subgraph S1["STAGE 1 — combine + resample"]
        COMB["combine<br/><i>label each row: food name / bout name / idle</i>"]
        RES["resample<br/><i>unix_ms ≈ slope·earring_ms + intercept</i><br/><i>per segment · no grid · no interpolation</i>"]
        FILT["filter <i>(optional)</i><br/>4 PPG wander/heartbeat columns"]
    end

    WEB["<b>/get-tap-data web UI</b><br/><i>manual step</i><br/>→ tap_annotations.json"]

    subgraph S2["STAGE 2 — align + build"]
        ALA["Link A · 3 calibration taps<br/>audio → RIGHT earring"]
        ALB["Link B · PPG heartbeat xcorr<br/>LEFT → RIGHT earring"]
        WIN["window<br/><i>3/4/5/8/12/16 s, step 1 s</i>"]
        CHEW["chew<br/><i>attach chew events</i>"]
        LAB["label<br/><i>0 / 1 / 2</i>"]
    end

    subgraph OUT["data/processed_data/"]
        DS1["session_dataset_v2/<br/><i>continuous, per food bout</i>"]
        DS2["eating_or_not_windows_v2/<br/><i>windowed, whole meal session</i>"]
        DS3["outside_windows_v2/<br/><i>windowed, post-session tail</i>"]
    end

    AL --> NORM --> EDIT
    SENS --> EDIT
    EDIT --> COMB
    SENS --> COMB --> RES --> FILT
    RES --> WEB
    WAV --> WEB
    WEB --> ALA
    RES --> ALA --> ALB
    TICK --> ALA
    ALB --> CHEW
    ALB --> WIN --> CHEW --> LAB
    CHEW --> DS1
    LAB --> DS2
    LAB --> DS3
```

## What each stage actually does

**Stage 0 — clean the log.** The activity log is free text a person typed on a
phone. Stage 0 normalises every line to `"<action> <food>"`, and *refuses to
write anything* unless all six foods appear exactly once as a consecutive
`(start, end)` pair. It then writes a second, hand-editable copy that also
carries a seeded `start outside` / `end outside` pair spanning the last food's
end to the last sensor sample, plus every raw log line from after the study,
verbatim.

That editable copy is where the human work happens. The seeded `end outside`
runs to the last sample and cannot tell when the earrings came off — on this
dataset those tails run 0.04 h to 41.9 h, and the packet rate over them falls to
4–20 Hz because the earrings were sitting on a desk. **Uncapped, most of
`outside` is not "a person not eating" but "no person".** Pulling that boundary
back, and turning the participant's own notes into `start x` / `end x` pairs, is
what creates the eating-or-not evaluation set.

**Stage 1 — combine and resample.** Two disjoint families are cut from the same
raw files: the study itself (`[first food − 30 s, last food end]`, labelled with
the food's name) and everything after it (`(start outside, end outside]`,
labelled with the participant's own bout name). Both use one convention: a name,
or `idle`.

Then every sample gets a wall-clock timestamp derived from the **earring's own
clock**, not the phone's. The phone stamps one real clock reading per BLE packet
and back-fills the 16 samples inside it, so raw `unix_ms` carries arrival jitter
that `earring_ms` does not — while the two clocks genuinely differ in rate
(+31 ppm on P10, a drift of +112 ms/hour). Fitting
`unix_ms ≈ slope · earring_ms + intercept` per contiguous segment keeps the
earring's spacing and borrows only the phone's rate and offset.
**No grid, no interpolation**: a dropped packet stays a gap between two real
rows.

**Stage 2 — align and build.** The chew ground truth lives in the audio clock
and has to be carried to both earrings:

```
audio  ──[ 3 calibration taps ]──►  RIGHT earring  ──[ PPG heartbeat ]──►  LEFT earring
```

The taps are struck on the right earring, so `tap_annotations.json` has one
offset per (session, food) and **no device field** — there is no left-ear offset
to be had, which is exactly why the heartbeat link exists. Once a chew has an
absolute `unix_ms` it applies to both earrings. From that aligned record stage 2
builds one continuous dataset and two windowed ones.

## Quickstart

```bash
# 0. clean and validate the logs
python -m pipeline.stage0_clean.main
#    -> now EDIT data/processed_data/Study_data_P#/stage_0/P#_clean_activity_log_edit.txt
#       (pull `end outside` back; label post-session meals as start/end pairs)

# 1. label the rows and give them wall-clock time
python -m pipeline.stage1_resample.main
python -m pipeline.stage1_resample.main --filter      # + the 4 PPG filter columns

# 1.5 MANUAL: align audio to the right earring in the /get-tap-data web UI
#     -> web_app/tap_annotations.json

# 2. align the chews and build the datasets (one window size per run)
python -m pipeline.stage2_dataset.main --window-s 4
python -m pipeline.stage2_dataset.main --datasets outside --window-s 16 --max-gb 4
```

Every command takes participant numbers (`3`, `Study_data_P3`) to limit the run,
and omitting them processes every session under `data/raw_data/`. Inputs are
read from `data/raw_data/Study_data_P#/`; every output goes to `data/processed_data/`
(both set in `pipeline/config.py:paths`). Stage 2 reads the tap offsets from
`web_app/tap_annotations.json` (`config.stage2.tap_annotations`).

## Output layout

```
data/processed_data/
├── Study_data_P#/
│   ├── stage_0/
│   │   ├── P#_clean_activity_log.txt              # generated every run
│   │   └── P#_clean_activity_log_edit.txt         # hand-edited, never overwritten
│   ├── stage_1/
│   │   ├── P#_<device>_data_and_log.txt           # in-meal, labelled
│   │   ├── P#_<device>_resampled.txt              # in-meal, wall-clock
│   │   ├── P#_<device>_outside_data.txt           # tail, labelled
│   │   ├── P#_<device>_outside_resampled.txt      # tail, wall-clock
│   │   └── *_with_filter.txt                      # --filter only
│   └── stage_2/                                   # legacy per-device txt (not written by the current stage 2)
│
├── session_dataset_v2/            # continuous, one entry per (participant, food)
├── eating_or_not_windows_v2/      # windowed, one dir per window size
│   └── w<L>s1{,_left,_right}/  Study_data_P#.npz + manifest.json
└── outside_windows_v2/            # windowed, one dir per window size
    └── w<L>s1{,_left,_right}/  Study_data_P#__outside.npz + manifest.json
```

Only `w12s1_left` / `w12s1_right` (what `eating_detection/` consumes) are kept in
`data/processed_data/`; the other window sizes from earlier runs, and the retired
`eating_or_not_dataset_v2/` / `outside_dataset_v2/`, are in `data/archived/`.

## What the data looks like

Ten participants survive stage 0. P1 fails validation (`rice` logged more than
twice consecutively); P6 has no sensor files.

```
        meal session              post-session tail
  P     min                   h                      bouts
  ────────────────────────────────────────────────────────
   2   47.0  ██████████     7.1  ███████████             5
   3   44.0  █████████      5.7  █████████               1
   4   40.0  ████████       4.9  ███████                 0   ← negatives only
   5   43.6  █████████      6.9  ██████████              2
   7   39.4  ████████       9.3  ██████████████          1
   8   47.9  ██████████     8.7  █████████████           4
   9   38.8  ████████        —   (no `outside` interval)
  10   46.5  █████████      7.6  ███████████             1
  11   68.7  ██████████████  —   (no `outside` interval)
  12   66.6  █████████████  3.7  █████                   2
  ────────────────────────────────────────────────────────
       8.0 h total         53.9 h total                16 bouts
```

| | meal session | post-session tail |
|---|---|---|
| duration | 8.0 h across 10 participants | 53.9 h across 8 |
| labels | six food names + `idle` | 16 hand-marked bout names + `idle` |
| chew ground truth | yes — audio ticks, tap-aligned | **no** — there is no audio |
| eating label from | chew spread (0 / 1 / 2) | the activity log (0 / 1) |

Two consequences worth knowing before training on this:

- **The tail has no chew ground truth**, because nobody recorded audio for it. Its
  labels are the participant's own word for what they were doing, and an unclosed
  `start x` covers one hour by rule. "Potentially eating" is the honest reading
  of a 1 there.
- **P4 has an `outside` window but no marked bouts**, so it contributes only
  negatives. P9 and P11 have no tail at all.

## Design rules the whole pipeline holds to

1. **Never interpolate across a real gap.** Stage 1 passes real samples through
   untouched; stage 2's 50 Hz grid leaves NaN wherever the nearest real sample is
   more than 200 ms away. A BLE dropout stays visible as missing data instead of
   becoming plausible-looking fabricated signal.
2. **Never overwrite the hand-edited file.** `P#_clean_activity_log_edit.txt` is
   written once. `--regenerate-edit` is the only way to lose those edits.
3. **One source of truth per fact.** All three stages import `pipeline/config.py`
   and `stage0_clean/activity_log.py`; the older `00_`/`01_`/`02_` package names
   began with a digit, could not be imported, and so each stage carried its own
   drifting copy of the paths, the food list and the log suffixes.
4. **Refuse a number you cannot identify.** A clock slope from too short a
   segment, an L/R lag from too weak a cardiac correlation, a tap offset from too
   weak a tap — each is rejected and flagged rather than applied. A wrong number
   silently applied is worse than a missing one.
5. **Fail loudly on stale inputs.** Stage 2 will not read a filtered file older
   than its source, and refuses a `label` column written in the retired binary
   convention — both would otherwise parse cleanly and corrupt a whole dataset.

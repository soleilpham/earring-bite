# Stage 2 — `stage2_dataset`

Aligns the chew ground truth onto the sensor data, then builds one of three
datasets from the aligned record.

## The alignment chain

```
audio (chew ground truth)
   │
   │  Link A — 3 calibration taps        align/taps.py + align/tap_refine.py
   ▼
RIGHT earring
   │
   │  Link B — PPG heartbeat xcorr       align/heartbeat.py
   ▼
LEFT earring   ← inherits the chew ground truth through the right
```

**Link A: audio → right earring.** The chew ticks in `data/raw_data/Study_data_P#/
P#_<food>.txt` are seconds within that food's own audio recording.
`web_app/tap_annotations.json` gives the offset that maps them onto sensor time.

> **All 60 entries are keyed `<session>/<food>` and carry
> `{tap_times_s, audio_offset_s}` with no device field.** There is exactly one
> offset per food and it was measured against the **right** earring, because the
> participant struck that earring and the contact mic together — the left is
> never struck. That is precisely why Link B has to exist.

`taps.py` does better than the stored `audio_offset_s`, which was set by dragging
a slider by eye: `tap_refine.py` slides the *known* 3-tap spacing over the right
accelerometer's jerk signal and scores each candidate offset by its **weakest**
of three peaks. Measured on this data the eyeballed value is off by a median of
61–77 ms (max 158 ms), constant within a food, so every chew in it inherits the
same bias — ~15% of a 500 ms per-chew segment.

Why a matched filter and not "the three strongest peaks": taps are ~680 ms apart
and chewing's median inter-chew interval is 597–768 ms, so three chews mimic
three taps. Peak-picking locks onto chewing whenever the taps are soft, and a
wider search window makes it *worse* (P3/chicken went from 391 ms to 9268 ms
residual as the window grew from ±6 s to ±30 s). The quality gate is **tap SNR**,
not the fit residual — once peaks are only accepted within `TOL_MS` of the
templated position the residual is bounded by construction and proves nothing.
Confirmed taps score 69–293 against a background of ~0.07; below `MIN_TAP_SNR`
(10) the eyeballed offset is kept and flagged.

**Link B: left → right earring.** The pulse reaches both ears within ~1–2 ms
physiologically, so cross-correlating the two band-passed PPG traces measures
essentially pure clock error. Green, not IR: green has ~2× the cardiac
correlation here (0.66 vs 0.33) despite IR's ~15× larger amplitude.

Measured offsets are consistent across all six of a participant's foods:

```
P10  -4ms    P9  -35ms   P2  +64ms   P12  -70ms      (already close)
P8 +172ms    P7 -366ms   P11 +313ms                  (real offsets)
P4          cardiac correlation 0.06 — unmeasurable
```

An uncorrected 172–366 ms offset is 8–18 samples at 50 Hz, up to ~70% of a 500 ms
per-chew segment. PPG is quasi-periodic, so the lag is unambiguous only within
±half a cardiac period (~310–420 ms); P7 and P11 sit near that boundary, so the
lag is estimated per interval and reduced by the **median**, and anything below
`stage2.min_cardiac_corr` is left uncorrected and flagged rather than shifted by
a number nobody trusts.

**Sign:** `xcorr_lag_ms(right, left)` returns `+lag` when the left trace must
move **later**, so it is **added** to the left's timestamps. The opposite sign
doubles the offset instead of cancelling it.

> `tap_annotations.json` is produced by the `/get-tap-data` web UI, which reads
> stage 1's resampled data and the audio. **That is a manual step between stage 1
> and stage 2**, not something this stage runs.

## The three datasets

| dataset | shape | path | output |
|---|---|---|---|
| `session` | continuous, per food bout | align → chew | `session_dataset_v2/` |
| `eating_or_not` | windowed, whole meal session | align → window → chew → label | `eating_or_not_windows_v2/w<N>s1/` |
| `outside` | windowed, post-session tail | align → window → chew → label | `outside_windows_v2/w<N>s1/` |

```bash
python -m pipeline.stage2_dataset.main                        # all three, 4 s windows
python -m pipeline.stage2_dataset.main --datasets session
python -m pipeline.stage2_dataset.main --datasets eating_or_not --window-s 8
python -m pipeline.stage2_dataset.main 2 7 --window-s 12
python -m pipeline.stage2_dataset.main --datasets outside --window-s 16 --max-gb 4

# each also runs standalone, with more options
python -m pipeline.stage2_dataset.session_data 2
python -m pipeline.stage2_dataset.eating_or_not_data --window-s 5
python -m pipeline.stage2_dataset.outside_data 7 --lr-lag-ms -366
```

## Step by step

### 0. The aligned record — `record.py`, `grid.py`, `io.py`

Every dataset starts identically, so it is written once: read both earrings
(`io.read_resampled`), measure and apply the L→R offset (`align_lr`), and place
both on one shared 50 Hz grid (`place_on_grid`).

**Nothing is interpolated, in either stage.** `grid.on_grid` gives each grid
point the value of the **nearest real sample**, and only when that sample is
within `stage2.sample_tol_ms` (20 ms, one sampling period); otherwise the point
is **NaN**. Every number that reaches a model is a number the device actually
measured, never a blend of two measurements taken either side of a dropout.

The tolerance is one period rather than something looser because the earrings'
oscillators run ±140 ppm off nominal, so the phase between a sample train and the
fixed grid slides continuously through ±10 ms; one period admits that slide and
nothing else. A dropped BLE packet is 16 samples (320 ms), far outside any
sample's reach, and is correctly reported as missing.

`grid.labels_on_grid` takes the *nearest* sample's label — a label is a name, not
a quantity — with no tolerance, since a label is defined between its endpoints
whether or not a sample arrived.

Channels come back as `R_<channel>` / `L_<channel>` in float32. The left side is
all-NaN when that earring never recorded. Six channels a side normally, ten when
stage 1's optional filter step has been run — `--filtered auto` (the default)
prefers the filtered files **but only when they are newer than the base files
they came from**, so a stale sibling from a previous pipeline is never used
silently. `io._check_label_convention` additionally rejects a file whose `label`
column is the old binary `0`/`1`, which would otherwise parse fine and mark every
window "eating".

### 1. `window` — slice into fixed windows (`window.py`)

Window *i* covers grid points `[i·step, i·step + win)`. Step is 1 s (50 points);
the window is one of **2, 4, 6, 8, 10, 12, 14, 16, 18 s**.

**One size per run.** At step 1 s an 18 s window stores every sample eighteen
times, so building all nine at once costs ~90× the data for no new information.

Because the grid is uniform every window is exactly `win_s × 50` points, so the
whole set is one rectangular `(n_windows, win_len)` array per channel.

**Windows must be complete** (`stage2.require_full_coverage`): a window survives
only if *every* one of its grid points carries a real sample. The released npz
files therefore contain **no NaN**. `data_count` is still written, and equals
`win_len` for every kept window.

**Each earring is judged on its own coverage**, because the two do not fail
together — the left is the one that dies (see `config.stage2`). So each family
is written three times:

| directory | kept when | channels |
|---|---|---|
| `w<L>s<step>_right/` | the right earring covered the whole window | `R_*` (10) |
| `w<L>s<step>_left/` | the left earring covered the whole window | `L_*` (10) |
| `w<L>s<step>/` | both did | `R_*` + `L_*` (20) |

The third is exactly the intersection of the first two (`write_fusion_variant`
turns it off). The sets match on `(participant, time_ms)`, and the left channels
are already shifted onto the right earring's clock, so a left row and a right row
with the same `time_ms` cover the same grid points and can be concatenated.

Dropping rather than keeping-and-counting follows from not interpolating: a
partially covered window is not a window with less information in it, it is one
whose missing points are undefined, and every consumer would have to impute them
— reintroducing exactly the fabrication `on_grid` refuses. Padding a dead earring
is the same fabrication, which is why the split above exists instead. In the meal
family the three sets differ by ~2%; in the outside family, demanding both
earrings would discard 28% of the windows.

`slice_windows` builds a `sliding_window_view` — a stride trick, no copy — and
indexes it with the kept starts, so a dropped window is never allocated.

### 2. `chew` — attach the chew ground truth (`chew.py`)

For each window, which chews landed in it and where, as offsets in ms from that
window's own first sample. Ragged, so stored flat with a pointer array rather
than an object array (keeping the npz loadable without `allow_pickle`):

```
chew_ms   (T,)      float32   offsets, all windows concatenated
chew_ptr  (W+1,)    int64     window i owns chew_ms[ptr[i]:ptr[i+1]]
```

Windows overlap, so one chew is counted in several — that is the point of a
sliding window, and exactly what lets a chew entering the newly-gained last
second change that window's label.

### 3. `label` — eating / not eating / partial (`label.py`)

Unchanged from the original classifier:

```
no chews at all                                    -> 0  not eating
chews in >= stage2.eating_coverage_frac of the     -> 1  eating
  window's 1-second bins (spread through it)
chews present but concentrated in fewer bins       -> 2  partial eating
```

A window is "eating" when chewing runs *through* it, not merely when a chew
appears in it. Because windows step by 1 s, consecutive windows differ by
dropping their first second and gaining a new last one, and a chew arriving in
that newly-gained second is what moves a window from 0 to 2, or 2 to 1.

> **The outside family cannot use this rule.** There is no audio recording of the
> hours after the study, so no chew ticks exist and the chew step legitimately
> attaches nothing. Running the chew rule there would score every window 0 and
> silently erase the hand-marked bouts. `label.from_log` labels those windows
> from the activity log instead: a modal label that is a bout name is eating (1),
> `idle` is not (0). There is no partial class — the log records *that* a meal was
> happening, not how continuously. `meta["label_source"]` records which rule ran.

## Output

### `session_dataset_v2/Study_data_P#__<food>.npz`

```
time_ms        (n,)  float64   unix ms, one per 50 Hz grid point
R_<channel>    (n,)  float32   right earring
L_<channel>    (n,)  float32   left earring (all-NaN if it never recorded)
chew_times_ms  (k,)  float64   absolute unix ms of every chew in the bout
meta           ()    json      offsets, provenance, coverage
```

No window step and no label step: a consumer derives whatever labels it wants
from `chew_times_ms` on whatever segmentation it chooses. Kept continuous
because an arbitrary window boundary would cut a natural chewing bout in half.

### `eating_or_not_windows_v2/w<N>s1/Study_data_P#.npz` and `outside_windows_v2/w<N>s1/Study_data_P#__outside.npz`

```
time_ms       (W,)          float64   each window's first sample, unix ms
R_<channel>   (W, win_len)  float32   right earring
L_<channel>   (W, win_len)  float32   left earring
eating_label  (W,)          int8      0 / 1 / 2
food_label    (W,)          <U        modal activity-log label
data_count    (W,)          int32     real right-earring points (= win_len)
n_chews       (W,)          int32
chew_ms       (T,)          float32   ragged chew offsets
chew_ptr      (W+1,)        int64
meta          ()            json
```

Plus a `manifest.json` per size directory.

`eating_or_not` spans the first food's start to the last food's end, **including
the idle stretches between bouts** — `session_dataset_v2` writes only the bouts,
so a model trained on it has never seen a person sitting at the table not eating,
and inherits both a false class prior and a false idea of what "not eating" looks
like. It deliberately stops at the food boundaries rather than using stage 1's
30 s tap head: a deliberate finger-tap is a distinctive transient that would make
"idle" trivially separable for entirely the wrong reason.

## Files

| file | role |
|---|---|
| `align/taps.py` | Link A — audio → right earring |
| `align/tap_refine.py` | the matched-filter tap search and its SNR gate |
| `align/heartbeat.py` | Link B — left → right earring |
| `io.py` | readers, suffix resolution, the staleness and label-convention guards |
| `grid.py` | the shared 50 Hz grid and its no-bridging rule |
| `record.py` | read → align → place on grid, shared by all three datasets |
| `window.py` | slicing into fixed windows |
| `chew.py` | attaching chew events to windows |
| `label.py` | the two labelling rules |
| `windowed.py` | the shared window → chew → label → npz path |
| `session_data.py`, `eating_or_not_data.py`, `outside_data.py` | the three datasets |
| `export_sync_calibration.py` | regenerates `SYNC_CALIBRATION.md` / `.json` from a build |

`SYNC_CALIBRATION.md` is the per-participant record of what alignment actually
did, generated from the built manifest so it cannot drift from the code. Regenerate
with `python -m pipeline.stage2_dataset.export_sync_calibration`.

## Config (`pipeline/config.py`, `stage2` namespace)

| Key | Meaning |
|---|---|
| `tap_annotations` | where `tap_annotations.json` is found |
| `fs`, `sample_tol_ms` | the 50 Hz grid and its nearest-real-sample tolerance |
| `require_full_coverage` | drop windows holding any missing sample |
| `write_fusion_variant` | also write the both-earring intersection set |
| `cardiac_band`, `min_cardiac_corr`, `max_lr_lag_ms`, `min_lag_segment_s` | Link B |
| `window_sizes_s`, `default_window_s`, `step_s` | windowing |
| `eating_seg_s`, `eating_coverage_frac` | the label rule's bin size and threshold |
| `label_not_eating` / `label_eating` / `label_partial_eating` | 0 / 1 / 2 |
| `session_dir`, `eating_or_not_dir`, `outside_dir` | output roots |

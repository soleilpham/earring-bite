# Stage 1 — `stage1_resample`

Two families, built side by side from the same raw sensor files and the same
stage-0 log, then given wall-clock timestamps derived from the earring's own
clock.

```
data/raw_data/Study_data_P#/Earring*_data.txt  ─┐
stage_0/P#_clean_activity_log_edit.txt ┴─► combine  ─►  resample  ─► [filter]
```

| family | window | label |
|---|---|---|
| **in-meal** | `[first food start − 30 s, last food end]` | the food's name, or `idle` |
| **outside** | `(start outside, end outside]` — from the first sample **strictly after** `start outside` | the participant's own bout name, or `idle` |

The two windows are disjoint and together cover the whole recording. `start
outside` is seeded at the last food's `end`, which the in-meal family includes,
so the outside family starts one sample later.

**Both families use the same label convention: a name, or `idle`.** The outside
family used to write a binary `0`/`1` instead. Collapsing a name to 1 and `idle`
to 0 is stage 2's job, not stage 1's.

Stage 1 writes **no statistics and no README** of its own.

## Run it

```bash
python -m pipeline.stage1_resample.main                  # all sessions, both families
python -m pipeline.stage1_resample.main 2 3              # participants 2 and 3
python -m pipeline.stage1_resample.main 3 --steps combine
python -m pipeline.stage1_resample.main --family meal    # skip the outside family
python -m pipeline.stage1_resample.main --filter         # also run the optional step 3
python -m pipeline.stage1_resample.main 3 --clean-log    # ignore the hand-edited log
```

## Step by step

### 1. `combine` — label the rows and trim

**In-meal (`combine.py`).** Only the six study foods make an interval. Each raw
row is labelled with the food whose `[start, end]` contains its `unix_ms`, else
`idle`, and the file is trimmed to
`[first start − stage1.search_before_ms, last end]`.

The 30 s head is not decoration: **the three calibration taps live in it**, and
stage 2 cannot align audio to the right earring without them.

**Outside (`outside.py`).** Everything after the study. Two shapes of hand-marked
bout become a labelled span:

- `start x` **and** `end x` → `[start, end]` carries the name `x`.
- `start x` with **no** `end x` → the next `stage1.open_end_ms` (**1 hour**)
  does. Participants logged the beginning of a meal far more reliably than the
  end, so an unclosed marker means "a meal started here"; an hour is a generous
  but bounded stand-in. P2's five unclosed markers in one afternoon are exactly
  this case.

Overlapping bouts are flattened first-start-wins by `_Labeller`, so a sample
carries one name and never two. `outside` itself never becomes a bout — it is
the window, not an event.

Writes `P#_<device>_data_and_log.txt` and `P#_<device>_outside_data.txt`, 11
columns each, the raw row passed through untouched with `label` appended.

> **Known wrinkle.** Labels are assigned from the **raw** `unix_ms`, before step 2
> corrects it, so an interval boundary can land up to a few hundred ms off in the
> resampled output. Measured on P2's outside family that is 5 rows (~82 ms) at
> one bout edge. It affects boundary samples only, never the bulk of a bout, and
> it is inherited from the original pipeline rather than introduced here.

### 2. `resample` — recompute `unix_ms` from `earring_ms`

**No resampling grid. No interpolation.** Every real sample passes through
unchanged and in order; only `unix_ms` and `datetime` are derived. A dropped BLE
packet stays a gap between two real adjacent rows — it never becomes a synthetic
filled-in row.

**Why fit at all.** The phone stamps one `System.currentTimeMillis()` per BLE
packet and back-fills the 16 samples inside it at a nominal 20 ms, so raw
`unix_ms` carries arrival jitter the earring's own clock does not. Measured on
P10/L: 98.9% of `earring_ms` steps are exactly 20 ms and every deviation sits at
a packet boundary (phase 15 of 16), while the two clocks' difference drifts
**+112 ms/hour** — a real +31 ppm oscillator difference. The fit keeps the
earring's spacing and borrows only the phone's rate and offset.

The fit is `unix_ms ≈ slope · earring_ms + intercept`, **per contiguous
segment**, not once per file:

1. **Split at reboots** (`epochs.py`). A backward jump in `earring_ms` larger
   than `stage1.reset_threshold_ms` (5 s) is a device reboot resetting the clock
   near zero — ordinary BLE-reconnect reordering tops out around 1 s. Fitting one
   line across a reset would fit two overlapping ranges at once and corrupt every
   timestamp after it.
2. **Split at gaps** (`fit.segment_bounds`). Any forward gap over
   `stage1.fit_gap_ms` (5 s) ends a segment. One line cannot describe a span
   containing multi-hour BLE dropouts: on P10 the raw phone clock drifts from
   +15 ms in hour 0 to −105 ms in hour 7, so a single whole-file fit biases the
   in-study samples by ~26 ms.
3. **Refuse a slope you cannot identify** (`fit.fit_segment`). A segment must
   span `min_fit_span_ms` (60 s), hold `min_fit_samples` (500), and land within
   `max_slope_dev` (5%) of 1.0 — both clocks count real milliseconds, so it must.
   A short burst flushed after a dropout does not meet that bar; least squares
   over such bursts returned slopes of **0.000926, 7.57 and −175.99** on this
   dataset, which would put those samples hours from where they belong. 550k
   post-session rows were affected before this guard existed; no food-bout row
   ever was.
4. **Refused segments keep the reference slope** — the longest trusted segment's,
   else 1.0 — and fit only their offset, as the **median** residual. Median, not
   least squares: a dropout ends with the earring flushing its buffer, so a
   handful of samples carry an arrival timestamp far later than their true time
   (up to 406 s out on P8), and a least-squares intercept follows them.

Writes `P#_<device>_resampled.txt` / `P#_<device>_outside_resampled.txt`, 10
columns (`device` drops out — it is in the filename).

### 3. `filter` — optional PPG filter columns (`add_filter.py`)

Off unless `--filter` (or `--steps ... filter`) is given. Appends four columns to
a **new sibling file**, leaving the source untouched:

`ppg_ir_no_wander`, `ppg_green_no_wander`,
`ppg_ir_no_heartbeat_and_wander`, `ppg_green_no_heartbeat_and_wander`

Filtering runs over each session's **entire continuous signal**, not per window:
the 0.2 Hz high-pass has a 5 s period, so a 4 s analysis window barely contains
one cycle of it. But it must never bridge a real discontinuity, so samples are
split at any `unix_ms` gap over `stage1.fit_gap_ms` — the same threshold the
clock fit uses — and each segment is filtered independently and reassembled.

```bash
python -m pipeline.stage1_resample.add_filter        # all sessions
python -m pipeline.stage1_resample.add_filter 3 5 --family outside
```

> Re-running stage 1 does **not** refresh these siblings. Stage 2 compares
> modification times and falls back to the unfiltered file when the filtered one
> is older, rather than silently using data a previous pipeline produced.

## Output

```
data/processed_data/Study_data_P#/stage_1/
├── P#_<device>_data_and_log.txt                     # in-meal, labelled
├── P#_<device>_resampled.txt                        # in-meal, wall-clock
├── P#_<device>_outside_data.txt                     # tail, labelled
├── P#_<device>_outside_resampled.txt                # tail, wall-clock
├── P#_<device>_resampled_with_filter.txt            # --filter only
└── P#_<device>_outside_resampled_with_filter.txt    # --filter only
```

`*_resampled.txt` columns: `earring_ms, unix_ms, datetime, ppg_ir, ppg_green,
acc_x, acc_y, acc_z, temperature, label`.

## Files

| file | role |
|---|---|
| `combine.py` | in-meal labelling and trim |
| `outside.py` | outside labelling and trim, including the 1-hour rule |
| `parse.py` | read a `_data_and_log.txt` into numpy arrays |
| `epochs.py` | reboot detection, epoch splitting |
| `fit.py` | the linear fit, segment splitting, the slope guard, datetime formatting |
| `resample.py` | orchestrates the fit over epochs and segments |
| `ppg_filters.py` | zero-phase Butterworth wander/heartbeat removal |
| `add_filter.py` | the optional filter step |

## Config (`pipeline/config.py`, `stage1` namespace)

| Key | Meaning |
|---|---|
| `search_before_ms` | 30 s head kept before the first food — the calibration taps |
| `open_end_ms` | span an unclosed `start x` covers in the tail (1 h) |
| `fs` | nominal packet rate (50 Hz) |
| `reset_threshold_ms` | backward jump treated as a device reboot |
| `fit_gap_ms` | forward gap that ends a fit segment (and a filter segment) |
| `min_fit_span_ms`, `min_fit_samples` | before a segment's slope is believed |
| `max_slope_dev` | how far from 1.0 a believed slope may land |
| `filter_columns` | the four columns `add_filter` appends |

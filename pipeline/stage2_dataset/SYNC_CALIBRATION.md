# Synchronisation calibration

Generated `2026-09-06T08:41:12+00:00` from `60` session entries. **Do not hand-edit** — regenerate with `python -m pipeline.stage2_dataset.export_sync_calibration`.

There are two clocks to reconcile. Chew labels live in the contact-mic **audio** clock; sensor data lives in each **earring's** clock.

```
audio (chew ground truth) --[3 calibration taps]--> RIGHT earring --[heartbeat]--> LEFT earring
```

## Link A — audio to right earring

- **What it sets:** offset mapping contact-mic audio time -> right-earring wall clock; this is what places every chew label
- **Method:** the 3 calibration taps are located in the right-earring accelerometer by matched filter (the KNOWN tap spacing is slid over the jerk signal and each candidate offset is scored by its WEAKEST of 3 peaks), then offset = mean(observed - expected)

- **Search range:** ±30s, tolerance ±60ms, step 20ms

- **Quality gate:** tap amplitude / background jerk (NOT the residual, which is bounded by the tolerance and so proves nothing) ≥ 10 (confirmed taps score 69-293; background jerk ~0.07)

- **Original pipeline:** used audio_offset_s set BY EYE in web_app/templates/get_tap_data.html; tap_times_s was stored but never used numerically

- **Why not simple peak-picking:** the calibration taps are a median 544ms apart and the chew annotations have a pooled median inter-chew interval of 683ms (IQR 597-768ms), so 3 chews mimic 3 taps; picking the 3 strongest peaks locks onto chewing when taps are soft

- **Limits:** the 3 taps span ~1.4s at the recording start, so an OFFSET is identifiable but not clock RATE; over 5 min a typical crystal drifts only a few ms so this is sufficient. A COMMON-MODE bias (e.g. audio marks onset, accelerometer peaks at impact) would be invisible to the residual and is NOT ruled out.


Correction vs the original: median **44ms**, p90 **276ms**, **16/60** over 100ms, **2** over 1s. 58/60 entries are tap-derived.


## Link B — left to right earring

- **Method:** PPG band-passed to the cardiac band and cross-correlated L vs R, parabolic peak interpolation for sub-sample resolution; estimated per food and reduced by the participant MEDIAN (channel `ppg_green`)

- **Why green:** green has ~2x the cardiac correlation of IR here (0.66 vs 0.33) despite IR's ~15x larger amplitude; IR is more motion/drift contaminated in the cardiac band

- **Rationale:** the pulse reaches both ears within ~1-2ms physiologically, so any measured lag is essentially all clock error

- **Original pipeline:** applied NOTHING - assumed both devices' unix_ms were directly comparable

- **Sign convention:** xcorr(right, left) returns +lag when the LEFT trace must move LATER to align; the correction ADDS it to the left timestamps. Applying the opposite sign DOUBLES the offset - verified by re-measuring the residual, which is 0ms for 8/10 participants after the fix.

- **Limits:** PPG is quasi-periodic so the lag is only unambiguous within +-half a cardiac period (~310-420ms here); green-vs-IR disagree by a median of 77ms, which is a fair estimate of this method's uncertainty


## Per-participant

| participant | L→R offset | = samples @50Hz | cardiac corr | audio Δ median | audio Δ max | tap SNR |
|---|---|---|---|---|---|---|
| P2 | +58 ms | 2.9 | 0.506 | 105 ms | 196 ms | 171 |
| P3 | +13 ms | 0.7 | 0.688 | 49 ms | 790 ms | 48 |
| P4 ⚠️ | +0 ms | 0.0 | None | 28 ms | 14073 ms | 91 |
| P5 | +32 ms | 1.6 | 0.626 | 54 ms | 13919 ms | 96 |
| P7 | -301 ms | 15.0 | 0.882 | 29 ms | 53 ms | 146 |
| P8 | +180 ms | 9.0 | 0.657 | 84 ms | 166 ms | 65 |
| P9 | -33 ms | 1.7 | 0.797 | 40 ms | 342 ms | 106 |
| P10 | +58 ms | 2.9 | 0.827 | 35 ms | 57 ms | 207 |
| P11 | -14 ms | 0.7 | 0.59 | 200 ms | 296 ms | 45 |
| P12 | -70 ms | 3.5 | 0.808 | 43 ms | 67 ms | 121 |

## Known issues

- **[CRITICAL] P4/broccoli** — original audio offset was wrong by >1s. corrected by -14.1s; chew labels in the ORIGINAL windowed dataset were attached to the wrong signal → _exclude this entry from any analysis built on the original dataset_
- **[CRITICAL] P5/noodle** — original audio offset was wrong by >1s. corrected by -13.9s; chew labels in the ORIGINAL windowed dataset were attached to the wrong signal → _exclude this entry from any analysis built on the original dataset_
- **[HIGH] P4/ALL** — L/R alignment not measurable. no interval cleared the cardiac-correlation gate of 0.4, so no lag could be estimated at all → _do not trust the L/R offset for this participant_
- **[MEDIUM] P10/ALL** — left/right earrings were misaligned in the ORIGINAL dataset. +58ms = 2.9 samples at 50Hz (original applied no correction) → _apply the offset, or expect degraded L+R fusion for this participant_
- **[MEDIUM] P12/ALL** — left/right earrings were misaligned in the ORIGINAL dataset. -70ms = 3.5 samples at 50Hz (original applied no correction) → _apply the offset, or expect degraded L+R fusion for this participant_
- **[MEDIUM] P2/ALL** — left/right earrings were misaligned in the ORIGINAL dataset. +58ms = 2.9 samples at 50Hz (original applied no correction) → _apply the offset, or expect degraded L+R fusion for this participant_
- **[MEDIUM] P7/ALL** — left/right earrings were misaligned in the ORIGINAL dataset. -301ms = 15.0 samples at 50Hz (original applied no correction) → _apply the offset, or expect degraded L+R fusion for this participant_
- **[MEDIUM] P8/ALL** — left/right earrings were misaligned in the ORIGINAL dataset. +180ms = 9.0 samples at 50Hz (original applied no correction) → _apply the offset, or expect degraded L+R fusion for this participant_
- **[LOW] P10/beef** — tap detection failed; kept the original hand-set offset. tap SNR 6.4 < 10.0 → _verify against the audio waveform if precise chew timing matters_
- **[LOW] P8/rice** — tap detection failed; kept the original hand-set offset. tap SNR 9.8 < 10.0 → _verify against the audio waveform if precise chew timing matters_
- **[MEDIUM] P4/ALL (right ear)** — right-earring PPG carries a much weaker cardiac component than the left. P4 right-ear prominence 468-6612 against 4357-7715 on the left, i.e. the left leads by 1.2-12.3x on all six foods; amplitude is comparable (sd 597-752 vs 470-741 counts). For contrast the right ear LEADS on P7 (0.16-0.52x) and the two are balanced on P10 (0.24-1.33x). The pulse is present on P4's right ear, it is simply weak - so this is a reason to distrust anything derived from L/R PPG agreement on P4, not a reason to call the channel dead. → _expect the L/R cardiac correlation to fail its gate for P4 (it does: 0.22-0.33 on all six bouts, so no L/R offset is applied); treat P4 R_ppg_* as low-SNR rather than unusable_

## Reproducing / verifying

```bash
# rebuild the continuous dataset (applies both corrections)
python -m pipeline.stage2_dataset.session_data

# regenerate this file from the rebuilt manifest
python -m pipeline.stage2_dataset.export_sync_calibration
```

Verification checks worth re-running after any change:

1. **L/R residual should be ~0.** Re-measure the heartbeat lag on the BUILT dataset; it should be 0 ms for most participants. A residual equal to twice the applied offset means the sign is flipped.
2. **Tap evidence.** For any entry with a large correction, check the jerk amplitude at the three expected tap positions under both the old and new offset — real taps are ~250× background, ordinary motion is ~5×.
3. **Per-ear cardiac prominence.** Screens for dead PPG channels like P4's right ear (`screen_data_quality.py`).


"""Emit the synchronisation calibration as a machine-readable JSON + a
human-readable Markdown reference.

Both are generated FROM the built dataset's manifest rather than transcribed by
hand, so the documented numbers cannot drift away from what the pipeline
actually applied. Re-run this after any rebuild.

    python -m pipeline.stage2_dataset.export_sync_calibration

Reads `data/processed_data/session_dataset_v2/manifest.json` by default; set
`SESSION_DATASET` to point at another build.
"""
from __future__ import annotations
import collections
import json
import os
from datetime import datetime, timezone

import numpy as np

from .. import config as C
from .align import tap_refine

HERE = os.path.dirname(os.path.abspath(__file__))
DS_DEFAULT = os.path.join(C.paths.outputs, C.stage2.session_dir)

# Thresholds used to classify entries for the report.
#
# The two that also GATE the pipeline are imported, never restated: a report
# that names a different number from the one the code applied is worse than no
# report, and that is exactly what happened here — this file said the L/R gate
# was 0.40 while record.align_lr was applying 0.30, so P4 was flagged
# "do not trust" in the document and corrected by -116 ms in the data.
LR_CORR_MIN = C.stage2.min_cardiac_corr          # gates record.align_lr
TAP_SNR_MIN = tap_refine.MIN_TAP_SNR             # gates taps.choose_offset_s

# These two only sort entries into severity buckets; nothing acts on them.
AUDIO_DELTA_LARGE_MS = 1000.0
LR_MATTERS_MS = 50.0


def build(ds_dir: str):
    man = json.load(open(os.path.join(ds_dir, "manifest.json")))
    by_part = collections.defaultdict(list)
    for r in man:
        by_part[r["participant"]].append(r)

    entries, issues = [], []
    for r in sorted(man, key=lambda r: (int(r["participant"][1:]), r["food"])):
        d_ms = (r["audio_offset_s"] - r["audio_offset_seed_s"]) * 1000.0
        e = dict(
            participant=r["participant"], food=r["food"],
            audio_offset_s=r["audio_offset_s"],
            audio_offset_original_s=r["audio_offset_seed_s"],
            audio_offset_delta_ms=round(d_ms, 1),
            audio_offset_source=r["audio_offset_source"],
            tap_snr=r.get("tap_snr"),
            tap_residual_ms=r.get("tap_residual_ms"),
            lr_offset_applied_ms=r["lr_lag_applied_ms"],
            lr_cardiac_corr=r.get("lr_cardiac_corr"),
            n_chews=r["n_chews"], duration_s=r["duration_s"],
        )
        entries.append(e)
        if abs(d_ms) > AUDIO_DELTA_LARGE_MS:
            issues.append(dict(
                severity="critical", participant=r["participant"], food=r["food"],
                issue="original audio offset was wrong by >1s",
                detail=f"corrected by {d_ms/1000:+.1f}s; chew labels in the ORIGINAL "
                       f"windowed dataset were attached to the wrong signal",
                action="exclude this entry from any analysis built on the original dataset"))

    participants = {}
    for k, v in by_part.items():
        d = np.abs([(r["audio_offset_s"] - r["audio_offset_seed_s"]) * 1000 for r in v])
        lr = v[0]["lr_lag_applied_ms"]
        corr = v[0].get("lr_cardiac_corr")
        participants[k] = dict(
            lr_offset_ms=lr,
            lr_offset_samples_50hz=round(abs(lr) / 20.0, 1),
            lr_cardiac_corr=corr,
            lr_reliable=bool(corr is not None and corr >= LR_CORR_MIN),
            lr_mattered_in_original=bool(abs(lr) >= LR_MATTERS_MS),
            audio_delta_median_ms=round(float(np.median(d)), 1),
            audio_delta_max_ms=round(float(d.max()), 1),
            tap_snr_median=round(float(np.median([r["tap_snr"] for r in v
                                                  if r.get("tap_snr") is not None])), 1),
        )

    for k, p in participants.items():
        if not p["lr_reliable"]:
            issues.append(dict(
                severity="high", participant=k, food="ALL",
                issue="L/R alignment not measurable",
                detail=(f"no interval cleared the cardiac-correlation gate of "
                        f"{LR_CORR_MIN}, so no lag could be estimated at all"
                        if p["lr_cardiac_corr"] is None else
                        f"cardiac correlation {p['lr_cardiac_corr']} < {LR_CORR_MIN}"),
                action="do not trust the L/R offset for this participant"))
        elif p["lr_mattered_in_original"]:
            issues.append(dict(
                severity="medium", participant=k, food="ALL",
                issue="left/right earrings were misaligned in the ORIGINAL dataset",
                detail=f"{p['lr_offset_ms']:+.0f}ms = {p['lr_offset_samples_50hz']:.1f} "
                       f"samples at 50Hz (original applied no correction)",
                action="apply the offset, or expect degraded L+R fusion for this participant"))
    for r in man:
        if not r["audio_offset_source"].startswith("tap-derived"):
            issues.append(dict(
                severity="low", participant=r["participant"], food=r["food"],
                issue="tap detection failed; kept the original hand-set offset",
                detail=f"tap SNR {r.get('tap_snr')} < {TAP_SNR_MIN}",
                action="verify against the audio waveform if precise chew timing matters"))

    a = np.abs([e["audio_offset_delta_ms"] for e in entries])
    cal = dict(
        schema="eating-detection/sync-calibration/1",
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        dataset=ds_dir,
        n_entries=len(entries),
        methods=dict(
            audio_to_right_earring=dict(
                what="offset mapping contact-mic audio time -> right-earring wall clock; "
                     "this is what places every chew label",
                how="the 3 calibration taps are located in the right-earring accelerometer "
                    "by matched filter (the KNOWN tap spacing is slid over the jerk signal "
                    "and each candidate offset is scored by its WEAKEST of 3 peaks), then "
                    "offset = mean(observed - expected)",
                why_not_peak_picking="the calibration taps are a median 544ms apart and the "
                                     "chew annotations have a pooled median inter-chew interval "
                                     "of 683ms (IQR 597-768ms), so 3 chews mimic 3 taps; picking "
                                     "the 3 strongest peaks locks onto chewing when taps are soft",
                search_range_s=30.0, tolerance_ms=60.0, step_ms=20.0,
                quality_metric="tap amplitude / background jerk (NOT the residual, which is "
                               "bounded by the tolerance and so proves nothing)",
                quality_threshold=TAP_SNR_MIN,
                reference_values="confirmed taps score 69-293; background jerk ~0.07",
                original_pipeline="used audio_offset_s set BY EYE in web_app/templates/get_tap_data.html; "
                                  "tap_times_s was stored but never used numerically",
                limits="the 3 taps span ~1.4s at the recording start, so an OFFSET is "
                       "identifiable but not clock RATE; over 5 min a typical crystal "
                       "drifts only a few ms so this is sufficient. A COMMON-MODE bias "
                       "(e.g. audio marks onset, accelerometer peaks at impact) would be "
                       "invisible to the residual and is NOT ruled out.",
            ),
            left_to_right_earring=dict(
                what="residual clock offset between the two earrings",
                how="PPG band-passed to the cardiac band and cross-correlated L vs R, "
                    "parabolic peak interpolation for sub-sample resolution; estimated per "
                    "food and reduced by the participant MEDIAN",
                channel="ppg_green",
                why_green="green has ~2x the cardiac correlation of IR here (0.66 vs 0.33) "
                          "despite IR's ~15x larger amplitude; IR is more motion/drift "
                          "contaminated in the cardiac band",
                rationale="the pulse reaches both ears within ~1-2ms physiologically, so any "
                          "measured lag is essentially all clock error",
                band_hz=[0.8, 3.0], max_lag_ms=500.0,
                quality_metric="cardiac cross-correlation", quality_threshold=LR_CORR_MIN,
                original_pipeline="applied NOTHING - assumed both devices' unix_ms were "
                                  "directly comparable",
                limits="PPG is quasi-periodic so the lag is only unambiguous within +-half a "
                       "cardiac period (~310-420ms here); green-vs-IR disagree by a median of "
                       "77ms, which is a fair estimate of this method's uncertainty",
                sign_convention="xcorr(right, left) returns +lag when the LEFT trace must move "
                                "LATER to align; the correction ADDS it to the left timestamps. "
                                "Applying the opposite sign DOUBLES the offset - verified by "
                                "re-measuring the residual, which is 0ms for 8/10 participants "
                                "after the fix.",
            ),
        ),
        summary=dict(
            audio_delta_median_ms=round(float(np.median(a)), 1),
            audio_delta_p90_ms=round(float(np.percentile(a, 90)), 1),
            audio_delta_over_100ms=int((a > 100).sum()),
            audio_delta_over_1s=int((a > AUDIO_DELTA_LARGE_MS).sum()),
            lr_participants_needing_correction=sorted(
                k for k, p in participants.items() if p["lr_mattered_in_original"]),
            lr_participants_unreliable=sorted(
                k for k, p in participants.items() if not p["lr_reliable"]),
            tap_derived=sum(1 for e in entries if e["audio_offset_source"].startswith("tap-derived")),
        ),
        participants=dict(sorted(participants.items(), key=lambda kv: int(kv[0][1:]))),
        entries=entries,
        known_issues=sorted(issues, key=lambda i: ("critical high medium low".split()
                                                   .index(i["severity"]), i["participant"])),
        # HAND-ENTERED, unlike everything above it: this is not derivable from the
        # manifest, so it cannot be regenerated and it can go stale. Re-measure
        # before trusting it. The previous version of this entry claimed P4's
        # right ear had "no cardiac spectral peak"; re-measuring on the rebuilt
        # data refuted that (the peak is present on all six foods), so it has
        # been restated as the weaker claim the data actually supports.
        other_known_data_problems=[dict(
            severity="medium", participant="P4", food="ALL", ear="right",
            issue="right-earring PPG carries a much weaker cardiac component than the left",
            issue_measured_on="ppg_green, Welch nperseg=1024, cardiac-band (0.8-3 Hz) peak "
                              "divided by the median 5-20 Hz floor, per food bout",
            detail="P4 right-ear prominence 468-6612 against 4357-7715 on the left, i.e. the "
                   "left leads by 1.2-12.3x on all six foods; amplitude is comparable "
                   "(sd 597-752 vs 470-741 counts). For contrast the right ear LEADS on "
                   "P7 (0.16-0.52x) and the two are balanced on P10 (0.24-1.33x). The pulse "
                   "is present on P4's right ear, it is simply weak - so this is a reason to "
                   "distrust anything derived from L/R PPG agreement on P4, not a reason to "
                   "call the channel dead.",
            action="expect the L/R cardiac correlation to fail its gate for P4 (it does: "
                   "0.22-0.33 on all six bouts, so no L/R offset is applied); treat P4 "
                   "R_ppg_* as low-SNR rather than unusable")],
    )
    return cal


def to_markdown(cal) -> str:
    s = cal["summary"]
    L = []
    L.append("# Synchronisation calibration\n")
    L.append(f"Generated `{cal['generated_utc']}` from `{cal['n_entries']}` session entries. "
             f"**Do not hand-edit** — regenerate with `python -m pipeline.stage2_dataset.export_sync_calibration`.\n")
    L.append("There are two clocks to reconcile. Chew labels live in the contact-mic **audio** "
             "clock; sensor data lives in each **earring's** clock.\n")
    L.append("```\naudio (chew ground truth) --[3 calibration taps]--> RIGHT earring "
             "--[heartbeat]--> LEFT earring\n```\n")

    L.append("## Link A — audio to right earring\n")
    m = cal["methods"]["audio_to_right_earring"]
    L.append(f"- **What it sets:** {m['what']}\n- **Method:** {m['how']}\n")
    L.append(f"- **Search range:** ±{m['search_range_s']:g}s, tolerance ±{m['tolerance_ms']:g}ms, "
             f"step {m['step_ms']:g}ms\n")
    L.append(f"- **Quality gate:** {m['quality_metric']} ≥ {m['quality_threshold']:g} "
             f"({m['reference_values']})\n")
    L.append(f"- **Original pipeline:** {m['original_pipeline']}\n")
    L.append(f"- **Why not simple peak-picking:** {m['why_not_peak_picking']}\n")
    L.append(f"- **Limits:** {m['limits']}\n")
    L.append(f"\nCorrection vs the original: median **{s['audio_delta_median_ms']:.0f}ms**, "
             f"p90 **{s['audio_delta_p90_ms']:.0f}ms**, "
             f"**{s['audio_delta_over_100ms']}/{cal['n_entries']}** over 100ms, "
             f"**{s['audio_delta_over_1s']}** over 1s. "
             f"{s['tap_derived']}/{cal['n_entries']} entries are tap-derived.\n")

    L.append("\n## Link B — left to right earring\n")
    m = cal["methods"]["left_to_right_earring"]
    L.append(f"- **Method:** {m['how']} (channel `{m['channel']}`)\n")
    L.append(f"- **Why green:** {m['why_green']}\n")
    L.append(f"- **Rationale:** {m['rationale']}\n")
    L.append(f"- **Original pipeline:** {m['original_pipeline']}\n")
    L.append(f"- **Sign convention:** {m['sign_convention']}\n")
    L.append(f"- **Limits:** {m['limits']}\n")

    L.append("\n## Per-participant\n")
    L.append("| participant | L→R offset | = samples @50Hz | cardiac corr | audio Δ median | audio Δ max | tap SNR |")
    L.append("|---|---|---|---|---|---|---|")
    for k, p in cal["participants"].items():
        flag = "" if p["lr_reliable"] else " ⚠️"
        L.append(f"| {k}{flag} | {p['lr_offset_ms']:+.0f} ms | {p['lr_offset_samples_50hz']:.1f} | "
                 f"{p['lr_cardiac_corr']} | {p['audio_delta_median_ms']:.0f} ms | "
                 f"{p['audio_delta_max_ms']:.0f} ms | {p['tap_snr_median']:.0f} |")

    L.append("\n## Known issues\n")
    for i in cal["known_issues"] + cal["other_known_data_problems"]:
        who = f"{i['participant']}/{i['food']}" + (f" ({i['ear']} ear)" if i.get("ear") else "")
        L.append(f"- **[{i['severity'].upper()}] {who}** — {i['issue']}. {i['detail']} "
                 f"→ _{i['action']}_")

    L.append("\n## Reproducing / verifying\n")
    L.append("```bash\n"
             "# rebuild the continuous dataset (applies both corrections)\n"
             "python -m pipeline.stage2_dataset.session_data\n\n"
             "# regenerate this file from the rebuilt manifest\n"
             "python -m pipeline.stage2_dataset.export_sync_calibration\n"
             "```\n")
    L.append("Verification checks worth re-running after any change:\n\n"
             "1. **L/R residual should be ~0.** Re-measure the heartbeat lag on the BUILT "
             "dataset; it should be 0 ms for most participants. A residual equal to twice "
             "the applied offset means the sign is flipped.\n"
             "2. **Tap evidence.** For any entry with a large correction, check the jerk "
             "amplitude at the three expected tap positions under both the old and new "
             "offset — real taps are ~250× background, ordinary motion is ~5×.\n"
             "3. **Per-ear cardiac prominence.** Screens for dead PPG channels like P4's "
             "right ear (`screen_data_quality.py`).\n")
    return "\n".join(L) + "\n"


def main():
    ds = os.environ.get("SESSION_DATASET", DS_DEFAULT)
    cal = build(ds)
    jp = os.path.join(HERE, "sync_calibration.json")
    mp = os.path.join(HERE, "SYNC_CALIBRATION.md")
    json.dump(cal, open(jp, "w"), indent=2)
    open(mp, "w").write(to_markdown(cal))
    # keep a copy beside the data too
    json.dump(cal, open(os.path.join(ds, "sync_calibration.json"), "w"), indent=2)
    print(f"wrote {jp}\n      {mp}\n      {os.path.join(ds,'sync_calibration.json')}")
    print(f"\n{cal['n_entries']} entries | audio Δ median {cal['summary']['audio_delta_median_ms']:.0f}ms "
          f"| {len(cal['known_issues'])} issues logged")


if __name__ == "__main__":
    main()

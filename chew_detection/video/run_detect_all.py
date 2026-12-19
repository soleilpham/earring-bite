"""Stage 2+3 for every session that has landmarks:
  detect chews -> outputs/<session>/{signals.csv, chews.csv, bouts.csv, plot.png}
  align video audio to the study .wav and score against the chew labels
  -> outputs/summary.csv

Usage: .venv/bin/python run_detect_all.py [--no-eval]
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import detect_chews as D
from align_audio import find_offset, load_labels
from run_extract_all import DATA, OUT, list_videos

TOL_S = 0.15        # primary tolerance, same as the audio pipeline and the review app
TOL_ALT_S = 0.25    # also reported (the pre-audit facial tolerance)
OVERRIDES = os.path.join(HERE, "offset_overrides.json")
AUDIO_PREDS = os.path.join(HERE, "..", "audio", "outputs", "ensemble_best_preds.npz")   # wav-clock chew times
# Face-lost fill (2026-12-18, experiments/p5rice_revision): inside face-lost stretches (>= D.FILL_MIN_LOST_S) chews
# are taken from these sources, in order, each only where no chew exists yet (> D.FILL_MIN_SEP_S away).
#   "fallback:<name>" = a per-frame fallback signal outputs/<sid>/fallback_<name>.npz (t, sig, valid) -> D.fallback_chews
#   "audio"           = the audio ensemble chews (wav -> video time via the session offset)
# chews.csv / bouts.csv `source` (last column) says where each row came from (video, audio_fill, <name>_fill).
FILL_SOURCES = ["audio"]
_AUD = None


def fill_candidates(sess, src, off):
    global _AUD
    if src == "audio":
        if off is None or not os.path.exists(AUDIO_PREDS):
            return None
        if _AUD is None:
            _AUD = dict(np.load(AUDIO_PREDS, allow_pickle=True))
        return np.asarray(_AUD[sess], float) + off if sess in _AUD else None
    if src.startswith("fallback:"):
        p = os.path.join(OUT, sess, f"fallback_{src.split(':', 1)[1]}.npz")
        if not os.path.exists(p):
            return None
        d = np.load(p)
        return D.fallback_chews(d["t"], d["sig"], d["valid"].astype(bool), float(d["fps"]))
    raise ValueError(src)


def match(det, lab, tol=TOL_S):
    """Optimal one-to-one matching for a fixed tolerance window (two-pointer sweep over sorted
    times; the old greedy loop could miss a match in crowded cases). Returns n_true_positive."""
    det, lab = np.sort(np.asarray(det, float)), np.sort(np.asarray(lab, float))
    i = j = tp = 0
    while i < len(det) and j < len(lab):
        if lab[j] < det[i] - tol:
            j += 1
        elif det[i] < lab[j] - tol:
            i += 1
        else:
            tp += 1; i += 1; j += 1
    return tp


def offset_for(sess, video):
    """Video<->wav offset (video_time = wav_time + offset_s), cached in audio_offset.json.
    Automatic estimate from align_audio.find_offset, replaced by the audited value in
    offset_overrides.json when one exists; `sync` says how far it can be trusted."""
    cache = os.path.join(OUT, sess, "audio_offset.json")
    ov = json.load(open(OVERRIDES)) if os.path.exists(OVERRIDES) else {}
    if os.path.exists(cache):
        r = json.load(open(cache))
        if sess in ov and (r.get("offset_s"), r.get("sync"), r.get("tap"), r.get("sync_note")) != \
                (ov[sess]["offset_s"], ov[sess]["sync"], ov[sess].get("tap"), ov[sess].get("note", "")):
            # an override edited after the cache was written still wins
            r.update(offset_s=ov[sess]["offset_s"], sync=ov[sess]["sync"], sync_note=ov[sess].get("note", ""),
                     tap=ov[sess].get("tap"))
            json.dump(r, open(cache, "w"), indent=1, default=float)
    else:
        p, food = sess.split("_")
        wav = os.path.join(DATA, f"Study_data_{p}", f"{sess}.wav")
        if not os.path.exists(wav):
            return None
        r = find_offset(video, wav)
        r["offset_auto_s"] = r["offset_s"]
        r["sync"] = "auto_reliable" if r.get("reliable") else "auto_unreliable"
        if sess in ov:
            r["offset_s"], r["sync"], r["sync_note"] = ov[sess]["offset_s"], ov[sess]["sync"], ov[sess].get("note", "")
            r["tap"] = ov[sess].get("tap")
        json.dump(r, open(cache, "w"), indent=1, default=float)
    return r


def plot(sess, sig, chews, bouts, labels_v, path):
    fig, ax = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
    t = sig.t.values
    ax[0].plot(t, sig.chin_nasion, lw=0.6, color="#4a6fa5", label="chin-nasion / IOD")
    a2 = ax[0].twinx()
    a2.plot(t, sig.jaw_open, lw=0.6, color="#c2703d", label="jawOpen blendshape")
    ax[0].set_ylabel("chin-nasion"); a2.set_ylabel("jawOpen")
    ax[0].set_title(f"{sess}: {len(chews)} chews detected"
                    + (f", {len(labels_v)} audio-labelled" if labels_v is not None else ""))
    ax[1].plot(t, sig.jaw, lw=0.7, color="#333", label="jaw signal (band-passed)")
    ax[1].fill_between(t, sig.jaw.min(), sig.jaw.max(), where=sig.chewing.astype(bool),
                       color="#8fc98f", alpha=0.25, label="chewing bout")
    ax[1].plot(chews.t, np.interp(chews.t, t, sig.jaw.values), "v", color="#d62728", ms=5, label="detected chew")
    if labels_v is not None:
        ax[1].plot(labels_v, np.full(len(labels_v), sig.jaw.min()), "|", color="#1f77b4", ms=10,
                   label="audio label")
    for b in bouts.attrs.get("bites", []):
        ax[1].axvline(b, color="#9467bd", lw=0.8, ls="--")
    ax[1].set_xlabel("video time (s)"); ax[1].legend(loc="upper right", fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def process(sess, video, do_eval=True, do_plot=True):
    npz = os.path.join(OUT, sess, "landmarks.npz")
    sig, chews, bouts = D.detect(npz)
    od = os.path.join(OUT, sess)
    off_fill = offset_for(sess, video) if do_eval else None
    # no fill where the video<->wav sync is not trusted
    off_fill = off_fill.get("offset_s") if off_fill and off_fill.get("sync") not in ("ambiguous", "auto_unreliable") else None
    fps = float(np.load(npz)["fps"])
    chews, bouts = D.fill_face_lost(chews, bouts, sig.t.values, sig.face_found.values, fps, [], "video")  # adds `source`
    for src in FILL_SOURCES:
        cand = fill_candidates(sess, src, off_fill)
        if cand is not None:
            chews, bouts = D.fill_face_lost(chews, bouts, sig.t.values, sig.face_found.values, fps, cand,
                                            "audio_fill" if src == "audio" else src.split(":", 1)[1] + "_fill")
    row = dict(session=sess, video=os.path.relpath(video, HERE), duration_s=float(sig.t.iloc[-1]),
               face_found=float(sig.face_found.mean()), n_chews=len(chews), n_bites=len(bouts.attrs["bites"]),
               n_bouts=len(bouts), chew_time_s=float(sig.chewing.sum() / (len(sig) / sig.t.iloc[-1])),
               median_rate_hz=float(np.nanmedian(chews.rate_hz)) if len(chews) > 1 else np.nan)
    labels_v = None
    if do_eval:
        p, _ = sess.split("_")
        txt = os.path.join(DATA, f"Study_data_{p}", f"{sess}.txt")
        off = offset_for(sess, video)
        if off and off.get("offset_s") is None:
            row.update(sync=off.get("sync", ""), tap=off.get("tap") or "")   # no_overlap: video and wav are different takes
        elif off and os.path.exists(txt):
            import wave
            wav = os.path.join(DATA, f"Study_data_{p}", f"{sess}.wav")
            with wave.open(wav) as w:
                wav_dur = w.getnframes() / w.getframerate()
            lab = load_labels(txt)                      # key-repeat labels dropped
            lo, hi = max(0.0, off["offset_s"]), min(sig.t.iloc[-1], off["offset_s"] + wav_dur)
            labels_v = lab + off["offset_s"]
            labels_v = labels_v[(labels_v >= lo) & (labels_v <= hi)]
            det = chews.t.values[(chews.t.values >= lo) & (chews.t.values <= hi)]   # only where both exist
            tp = match(det, labels_v)
            tp2 = match(det, labels_v, TOL_ALT_S)
            row.update(offset_s=off["offset_s"], sync=off.get("sync", ""), tap=off.get("tap") or "", align_z=off.get("xcorr_z", np.nan),
                       n_labels=len(labels_v), n_det_scored=len(det), tp=tp,
                       precision=tp / max(1, len(det)), recall=tp / max(1, len(labels_v)),
                       count_err=len(det) - len(labels_v))
            row["f1"] = 2 * row["precision"] * row["recall"] / max(1e-9, row["precision"] + row["recall"])
            row["f1_025"] = 2 * tp2 / max(1, len(det) + len(labels_v))
    row["n_filled"] = int((chews.source != "video").sum())   # appended last: older summary.csv readers unaffected
    sig.to_csv(os.path.join(od, "signals.csv"), index=False, float_format="%.5f")
    chews.to_csv(os.path.join(od, "chews.csv"), index=False, float_format="%.4f")
    b = bouts.copy(); b.to_csv(os.path.join(od, "bouts.csv"), index=False, float_format="%.3f")
    pd.DataFrame(dict(t=bouts.attrs["bites"])).to_csv(os.path.join(od, "bites.csv"), index=False, float_format="%.4f")
    if do_plot:
        plot(sess, sig, chews, bouts, labels_v, os.path.join(od, "plot.png"))
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    vids = list_videos()
    rows = []
    for sess, video in sorted(vids.items()):
        if not os.path.exists(os.path.join(OUT, sess, "landmarks.npz")):
            print("no landmarks yet:", sess); continue
        r = process(sess, video, do_eval=not a.no_eval)
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "video"}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.4f")
    if "tp" in df:
        e = df.dropna(subset=["tp"])
        def pooled(x, tag):
            P = x.tp.sum() / x.n_det_scored.sum(); R = x.tp.sum() / x.n_labels.sum()
            print(f"{tag:46s} {len(x):3d} sessions  P {P:.3f} R {R:.3f} F1@0.15 {2*P*R/(P+R):.3f}  "
                  f"median |count err| {np.median(np.abs(x.count_err) / x.n_labels):.1%}")
        print()
        pooled(e, "all sessions with labels")
        ok = e[~e.sync.isin(["ambiguous", "auto_unreliable"])]
        pooled(ok, "sync not ambiguous")
        pooled(ok[ok.sync != "corrected_video"], "sync not video-recovered")
        pooled(ok[(ok.sync != "corrected_video") & (ok.face_found >= 0.8)], "  ... and face found >= 80%")
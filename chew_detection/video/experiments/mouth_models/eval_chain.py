"""Mouth signals -> chews inside MediaPipe face-lost stretches; scored against key presses and the audio ensemble.

Region scored per session: MediaPipe-lost runs >= LOST_MIN_S, inside the span covered by the .wav.
Variants:
  current      chews.csv of the current detector (outputs/<sid>) falling in the region
  audio        audio-ensemble chews (ensemble_best_preds.npz) in the region ("audio fill")
  m:<sig>      mouth chain on signal <sig> (geo, jo, comb, width, flow, comb_w)
  hyb:<sig>    mouth chain where the mouth is tracked (valid segment), audio chews in the rest of the region
Chain (as detect_chews): band-pass 0.7-2.5 Hz (order 1) per valid segment, robust z, / 20 s RMS; peaks >= 0.33 s
apart with prominence >= PROM_K x 3 s RMS; rhythm gate (2 s autocorrelation > RTH, >= 1.5 s); chew = trough - 0.08 s.
PROM_K, RTH and the signal are chosen leave-one-participant-out (pooled F1 at +-0.15 s on the other participants).
Outputs: results/eval_sessions.csv, results/eval_lopo.txt, results/eval_grid.csv
"""
import os
import sys
import wave

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mm_common import DATA, OUT, RES, VID, audio_video, labels_video, lost_runs, match, offset, prf  # noqa: E402
from signals import bandpass_valid, mouth_signals, valid_segments  # noqa: E402

sys.path.insert(0, VID)
import detect_chews as D  # noqa: E402

LOST_MIN_S = 1.0
TAG = os.environ.get("MM_TAG", "")
RAW = ["geo", "jo", "width", "flow", "chin_ul", "chin_corners", "chin_roi", "chin_y"]
SIGS = RAW + ["comb", "comb_w", "comb_cc"]
PROM_KS = [0.3, 0.45, 0.6, 0.8]
RTHS = [0.0, 0.2, 0.3, 0.375]
BAD_SYNC = {"ambiguous", "auto_unreliable", "corrected_video"}


def wav_span(sid):
    p = sid.split("_")[0]
    with wave.open(os.path.join(DATA, f"Study_data_{p}", sid + ".wav")) as w:
        dur = w.getnframes() / w.getframerate()
    o = offset(sid)
    return o, o + dur


_RH = {}


def chain(y, t, fps, prom_k, rth):
    from scipy import signal
    from scipy.ndimage import uniform_filter1d
    fin = np.isfinite(y)
    y0 = np.where(fin, y, 0.0)
    rms = np.sqrt(np.maximum(uniform_filter1d(y0 ** 2, max(3, int(3 * fps))), 0))
    if rth > 0:
        key = (id(y), len(y))
        if key not in _RH:
            _RH.clear() if len(_RH) > 64 else None
            _RH[key] = (y, D.rhythmicity(y0, fps, 2.0))
        act = (_RH[key][1] > rth) & fin
        segs = D._segments(act, t, 1.5)
        act = np.zeros(len(t), bool)
        for i, j in segs:
            act[i:j] = True
    else:
        act = fin
    pk, pr = signal.find_peaks(y0, distance=max(1, int(0.33 * fps)), prominence=0)
    keep = (pr["prominences"] >= prom_k * rms[pk]) & act[pk]
    pk = pk[keep]
    if not len(pk):
        return np.array([])
    tr = D.trough_frame(y0, pk, fps)
    return t[tr] - D.CHEW_SHIFT_S


def build(sid, sub="track", whole=False):
    s = mouth_signals(sid, sub)
    t, fps = s["t"], s["fps"]
    if not s["tracked"].any():
        return None
    segs = valid_segments(s["valid"], fps)
    bp = {k: bandpass_valid(s[k], s["valid"], fps, segs) for k in RAW}
    m = np.isfinite(bp["geo"]) & np.isfinite(bp["width"])
    sgn = np.sign(np.corrcoef(bp["width"][m], bp["jo"][m])[0, 1]) if m.sum() > 100 else 1.0
    bp["width"] = bp["width"] * sgn
    bp["comb"] = (bp["geo"] + bp["jo"]) / 2
    bp["comb_w"] = (bp["geo"] + bp["jo"] + bp["width"]) / 3
    bp["comb_cc"] = (bp["chin_ul"] + bp["chin_corners"] + bp["chin_roi"]) / 3
    inseg = np.zeros(len(t), bool)
    for i, j in segs:
        inseg[i:j] = True
    region = np.zeros(len(t), bool)
    if whole:
        region[:] = True
    else:
        for i, j in lost_runs(s["mp_found"], t, LOST_MIN_S):
            region[i:j] = True
    a, b = wav_span(sid)
    region &= (t >= a) & (t <= b)
    # check vs the MediaPipe jaw where both exist (tracking margins)
    sig = pd.read_csv(os.path.join(OUT, sid, "signals.csv"), usecols=["jaw", "face_found"])
    both = s["mp_found"] & np.isfinite(bp["comb"]) & np.isfinite(sig.jaw.values[:len(t)]) & (sig.face_found.values[:len(t)] == 1)
    corr = {k: (np.corrcoef(bp[k][both], sig.jaw.values[:len(t)][both])[0, 1] if both.sum() > 150 else np.nan)
            for k in SIGS}
    return dict(t=t, fps=fps, bp=bp, region=region, inseg=inseg, valid=s["valid"], corr=corr, n_both=int(both.sum()),
                width_sign=sgn)


def in_region(times, t, region):
    if times is None or not len(times):
        return np.array([])
    i = np.clip(np.searchsorted(t, times), 0, len(t) - 1)
    return np.asarray(times)[region[i]]


def score(det, ref, aud):
    r = {}
    for tol, k in ((0.15, "15"), (0.25, "25")):
        tp = match(det, ref, tol)
        r["tp" + k] = tp
    r["tpa"] = match(det, aud, 0.15) if aud is not None else 0
    r["nd"], r["nl"], r["na"] = len(det), len(ref), (len(aud) if aud is not None else 0)
    return r


def main():
    summ = pd.read_csv(os.path.join(OUT, "summary.csv")).set_index("session")
    sids = [l.strip() for l in open(os.path.join(RES, "sessions.txt")) if l.strip()]
    rows, grid = [], []
    for sid in sids:
        if summ.loc[sid, "sync"] in BAD_SYNC or not os.path.exists(os.path.join(RES, "track", f"{sid}.npz")):
            continue
        B = build(sid)
        if B is None or B["region"].sum() == 0:
            continue
        t, region, fps = B["t"], B["region"], B["fps"]
        lab = in_region(labels_video(sid), t, region)
        aud_all = audio_video(sid)
        aud = in_region(aud_all, t, region)
        cur = in_region(pd.read_csv(os.path.join(OUT, sid, "chews.csv")).t.values, t, region)
        mouth_region = region & B["inseg"]
        base = dict(sid=sid, pid=sid.split("_")[0], region_s=region.sum() / fps,
                    mouth_cov=mouth_region.sum() / max(region.sum(), 1), width_sign=B["width_sign"], n_both=B["n_both"],
                    **{f"corr_{k}": v for k, v in B["corr"].items()})
        rows.append(dict(base, variant="current", **score(cur, lab, aud)))
        rows.append(dict(base, variant="audio", **score(aud, lab, aud)))
        # mouth-tracked part only (where mouth chews would be used)
        lab_m = in_region(lab, t, mouth_region)
        aud_m = in_region(aud, t, mouth_region)
        rows.append(dict(base, variant="audio@mouth", **score(aud_m, lab_m, aud_m)))
        aud_rest = in_region(aud, t, region & ~B["inseg"])
        for sg in SIGS:
            for pk_ in PROM_KS:
                for rt in RTHS:
                    ch = in_region(chain(B["bp"][sg], t, fps, pk_, rt), t, mouth_region)
                    v = f"{sg}|{pk_}|{rt}"
                    grid.append(dict(base, variant="m:" + v, **score(ch, lab, aud)))
                    grid.append(dict(base, variant="m@mouth:" + v, **score(ch, lab_m, aud_m)))
                    grid.append(dict(base, variant="hyb:" + v, **score(np.sort(np.r_[ch, aud_rest]), lab, aud)))
        print(sid, f"region {region.sum() / fps:.0f}s mouth {base['mouth_cov']:.2f} labels {len(lab)} corr_comb {B['corr']['comb']:.2f}",
              flush=True)
    df = pd.DataFrame(rows + grid)
    df.to_csv(os.path.join(RES, "eval_grid" + TAG + ".csv"), index=False)
    lopo(df)


def pooled(d):
    nd, nl, tp, tp25, tpa, na = (d[c].sum() for c in ("nd", "nl", "tp15", "tp25", "tpa", "na"))
    return dict(F1=prf(nd, nl, tp)[2], F1_25=prf(nd, nl, tp25)[2], P=prf(nd, nl, tp)[0], R=prf(nd, nl, tp)[1],
                cnt=(nd - nl) / max(nl, 1), F1_aud=prf(nd, na, tpa)[2], nd=nd, nl=nl)


def lopo(df):
    lines = []
    pids = sorted(df.pid.unique())
    for fam, ref in (("m:", "audio"), ("m@mouth:", "audio@mouth"), ("hyb:", "audio")):
        cand = sorted(v for v in df.variant.unique() if v.startswith(fam))
        held, choices = [], []
        for p in pids:
            tr = df[df.pid != p]
            best = max(cand, key=lambda v: pooled(tr[tr.variant == v])["F1"])
            choices.append(best)
            held.append(df[(df.pid == p) & (df.variant == best)])
        H = pd.concat(held)
        R = df[df.variant == ref]
        C = df[df.variant == "current"]
        lines.append(f"== family {fam} (held-out, LOPO over {len(pids)} participants); choices: "
                     f"{pd.Series(choices).value_counts().to_dict()}")
        for name, d in ((fam + "LOPO", H), (ref, R), ("current", C)):
            p = pooled(d)
            lines.append(f"  {name:16s} F1 {p['F1']:.3f} F1@.25 {p['F1_25']:.3f} P {p['P']:.3f} R {p['R']:.3f} "
                         f"cnt {p['cnt']:+.3f} F1vsAudio {p['F1_aud']:.3f} nd {p['nd']} nl {p['nl']}")
        per = []
        for sid in H.sid.unique():
            a, b = pooled(H[H.sid == sid]), pooled(R[R.sid == sid])
            per.append(f"{sid}:{a['F1']:.2f}/{b['F1']:.2f}")
        lines.append("  per session LOPO/ref F1: " + " ".join(per))
    # in-sample best of each signal (for the table)
    lines.append("== in-sample best per signal (all participants pooled; optimistic)")
    for fam in ("m:", "m@mouth:", "hyb:"):
        for sg in SIGS:
            cand = [v for v in df.variant.unique() if v.startswith(fam + sg + "|")]
            if not cand:
                continue
            best = max(cand, key=lambda v: pooled(df[df.variant == v])["F1"])
            p = pooled(df[df.variant == best])
            lines.append(f"  {best:28s} F1 {p['F1']:.3f} F1@.25 {p['F1_25']:.3f} cnt {p['cnt']:+.3f} F1vsAudio {p['F1_aud']:.3f}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(RES, "eval_lopo" + TAG + ".txt"), "w").write(txt + "\n")
    base = df[df.variant == "audio"][["sid", "region_s", "mouth_cov", "n_both"] + [c for c in df.columns if c.startswith("corr_")]]
    base.to_csv(os.path.join(RES, "eval_sessions" + TAG + ".csv"), index=False)


if __name__ == "__main__":
    main()

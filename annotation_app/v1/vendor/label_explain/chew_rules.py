"""Interpretable, non-ML chew detector for the earring contact-mic (repo .venv).

Physics it encodes (cycle2/audio_shape; label_explain/feature_auc.py, label_categories.py):
  a chew = a 100-150 ms click cluster: 30-250 Hz rumble rises, a 1-8 kHz crack ~10 ms later, FAST decay (best single
  cue, AUC 0.80), then a 100-250 ms dip with the teeth closed; one burst per jaw cycle; cycles repeat at a personal
  period (~0.55-0.8 s) in bouts of ~20 chews; a second, weaker click may follow 130-300 ms later; loudness is set by
  the person (so every level is relative to the recording itself); taps are very loud, speech/handling are long.

RULES (one line each; CAPS = fixed from the physics / earlier analyses, [grid] = chosen on the other participants):
 R1 envelope   L = 30-250 Hz energy (20 ms RMS, 100 frames/s, dB). Detection copy Ls = L smoothed with a Gaussian of
               SM = 60 ms sigma (one click cluster -> one hump); background = running median of Ls over 1 s.
 R2 candidate  every local max of Ls - background that is >= 1 dB and >= 100 ms from a higher one.
 R3 shape      on the unsmoothed envelope (highest point within +-60 ms): fall within the next 250 ms = decay.
               evidence s = min(level above background, decay - 4 dB): a chew stands out AND dies away fast
               (>= 4 dB within 250 ms); a sustained sound has level but no decay.
 R4 rejection  drop a candidate whose -6 dB width >= LONG = 0.5 s (speech / handling / swallow) or whose sample peak
               is >= TAP = 40 dB above the recording median (earring tap / clatter; real chews' 99th pct = 39 dB).
 R5 adaptivity r = s / K, K = median s of the recording's top-25% candidates = label-free 'typical chew level'
               (quiet chewers and loud chewers get the same relative thresholds).
 R6 seeds      candidates with r >= HI [grid] are unmistakable bursts.
 R7 cycle      one detection per jaw cycle: of two detections closer than CYC = 0.6 x local period keep the stronger
               (absorbs the second click and the click cluster).
 R8 period     local period T(t) = median interval between seeds within +-4 s (intervals 0.35-1.2 s only, >= 3 of
               them), else the recording's median seed interval (default 0.68 s = study median).
 R9 gap fill   between consecutive detections a, b with 1.5 T < b - a < 4.5 T (missed cycles inside a bout) split the
               gap into k = round((b-a)/T) equal cycles; at each expected time accept the strongest candidate within
               +-PH = 0.25 T if r >= LO [grid] (weak but in phase).
 R10 bout edge from the first / last detection of each bout step one period outward and accept the strongest candidate
               with r >= LO in [0.75 T, 1.25 T] before, or [0.75 T, 1.40 T] after (the chews before a swallow are
               7-10% slower); repeat until nothing qualifies.
 R11 isolation a detection with no other within 2.2 T on either side is not in a bout: keep it only if r >= 1.5 HI.
 R12 timing    report t + LAG, LAG = 0.05 s (key-press convention: labels lag the burst by 45-65 ms); physical = t.
Variant 'tempo DP' (also deterministic, no learning): replace R6-R11 by the exact best subset of candidates under
   sum log(r/TH) - LAM (log(interval / T))^2 per in-bout step - 3 per bout break, interval >= 0.2 s (TH, LAM [grid]).
Only HI, LO (or TH, LAM) are chosen, on the OTHER participants (the 7 participant-pair folds of cnn_detector.py),
by pooled label F1 at +-0.15 s.  SM, the 1 s median and the 4 dB decay were set while designing the rules on pooled
data (SM = 60 ms equals the DSP's 120 ms Gaussian width that its own per-fold search picked).
Outputs: outputs/rule_preds.npz (greedy rules, held out), outputs/rule_dp_preds.npz, tables/rule_results.txt,
figs/rule_example.png.  Usage: python chew_rules.py
"""
import os, sys, itertools, numpy as np
from collections import Counter
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d, median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envlib import env, C, HERE

SM, LONG, TAP, CYC, PH, LAG, DEC_W, DEC_MIN = 6.0, 0.5, 40.0, 0.6, 0.25, 0.05, 25, 4.0
GRID_GREEDY = [(hi, lo) for hi in (0.3, 0.4, 0.5, 0.6, 0.7) for lo in (0.05, 0.1, 0.15, 0.2, 0.3) if lo < hi]
GRID_DP = [(th, lam) for th in (0.12, 0.18, 0.25, 0.35) for lam in (3.0, 8.0, 15.0, 30.0)]
PIDS = [f"P{i}" for i in range(1, 15)]
FOLDS = [PIDS[i::7] for i in range(7)]


# ----------------------------------------------------------------------------- R1-R5 candidates + evidence
def candidates(rid):
    e = env(rid)
    Lf = gaussian_filter1d(e["L"], 1.5); n = len(Lf)                     # fine envelope (shape)
    Ls = gaussian_filter1d(e["L"], SM)                                   # R1 detection envelope
    dL = Ls - median_filter(Ls, 101, mode="nearest")
    pk = find_peaks(dL, height=1.0, distance=10)[0]                      # R2
    pk = pk[(pk > 30) & (pk < n - 31)]
    fp = np.array([p - 6 + int(np.argmax(Lf[p - 6:p + 7])) for p in pk], int)
    dec = np.array([Lf[p] - Lf[p + 1:p + 1 + DEC_W].min() for p in fp])  # R3
    width = np.empty(len(fp))
    for i, p in enumerate(fp):
        thr = Lf[p] - 6; a = p
        while a > 0 and Lf[a] > thr and p - a < 60: a -= 1
        b = p
        while b < n - 1 and Lf[b] > thr and b - p < 60: b += 1
        width[i] = (b - a) / 100
    loud = np.array([e["pk"][max(0, p - 8):p + 9].max() for p in fp]) - np.median(e["pk"])
    ok = (width < LONG) & (loud < TAP)                                   # R4
    s = np.minimum(dL[pk], np.clip(dec - DEC_MIN, 0, None))[ok]
    K = np.median(np.sort(s)[-max(1, len(s) // 4):]) if len(s) else 1.0  # R5
    return fp[ok] / 100.0, s / max(K, 1e-6)


# ----------------------------------------------------------------------------- R6-R11 rhythm model
def local_period(t, seeds):                                              # R8
    d = np.diff(seeds); d = d[(d > 0.35) & (d < 1.2)]
    T = np.full(len(t), np.median(d) if len(d) >= 3 else 0.68)
    for i, tt in enumerate(t):
        s = seeds[(seeds > tt - 4) & (seeds < tt + 4)]; dd = np.diff(s); dd = dd[(dd > 0.35) & (dd < 1.2)]
        if len(dd) >= 3: T[i] = np.median(dd)
    return T


def one_per_cycle(t, r, seeds):                                          # R7
    if len(t) == 0: return np.zeros(0, int)
    T = local_period(t, seeds); taken = np.zeros(len(t), bool); keep = []
    for i in np.argsort(-r):
        if not taken[i]: keep.append(i); taken |= np.abs(t - t[i]) < CYC * T[i]
    return np.sort(np.array(keep, int))


def detect(t, r, hi, lo):
    m = r >= hi                                                          # R6
    k = one_per_cycle(t[m], r[m], t[m]); S = t[m][k]
    if len(S) == 0: return S
    det = dict(zip(S.tolist(), r[m][k].tolist())); weak = r >= lo

    def best_in(a, b):
        mm = weak & (t >= a) & (t <= b) & ~np.isin(t, list(det))
        if not mm.any(): return None
        j = np.where(mm)[0][np.argmax(r[mm])]; return t[j], r[j]

    Tg = local_period((S[:-1] + S[1:]) / 2, S)
    for (a, b), T in zip(zip(S[:-1], S[1:]), Tg):                        # R9
        g = b - a
        if 1.5 * T < g < 4.5 * T:
            kk = int(round(g / T))
            for j in range(1, kk):
                x = a + j * g / kk; f = best_in(x - PH * T, x + PH * T)
                if f: det[f[0]] = f[1]
    D = np.array(sorted(det)); Tn = local_period(D, S)                    # R10
    starts = np.r_[True, np.diff(D) > 2.2 * Tn[1:]]; ends = np.r_[np.diff(D) > 2.2 * Tn[:-1], True]
    for x, T in zip(D[starts], Tn[starts]):
        while (f := best_in(x - 1.25 * T, x - 0.75 * T)): det[f[0]] = f[1]; x = f[0]
    for x, T in zip(D[ends], Tn[ends]):
        while (f := best_in(x + 0.75 * T, x + 1.40 * T)): det[f[0]] = f[1]; x = f[0]
    D = np.array(sorted(det)); R = np.array([det[x] for x in D])
    k = one_per_cycle(D, R, S); D, R = D[k], R[k]                         # R7 again
    if len(D) == 0: return D
    Tn = local_period(D, S); gp = np.r_[np.inf, np.diff(D)]; gn = np.r_[np.diff(D), np.inf]
    iso = (gp > 2.2 * Tn) & (gn > 2.2 * Tn)                              # R11
    return D[~iso | (R >= 1.5 * hi)]


def detect_dp(t, r, th, lam, beta=3.0, dmin=0.2, gap=2.6):
    """tempo DP variant: exact best subset (Viterbi over candidates)."""
    n = len(t)
    if n == 0: return t
    T = local_period(t, t[r >= 0.5]); g = np.log(np.clip(r, 1e-3, None) / th)
    best = np.full(n, -np.inf); back = np.full(n, -1); run_max = np.full(n, -np.inf); run_arg = np.full(n, -1)
    for j in range(n):
        b, bi = g[j], -1
        kb = np.searchsorted(t, t[j] - gap * T[j], "right") - 1
        if kb >= 0 and run_max[kb] - beta + g[j] > b: b, bi = run_max[kb] - beta + g[j], run_arg[kb]
        k0, k1 = kb + 1, np.searchsorted(t, t[j] - dmin, "right")
        if k1 > k0:
            c = best[k0:k1] - lam * np.log((t[j] - t[k0:k1]) / T[j]) ** 2 + g[j]; mm = int(np.argmax(c))
            if c[mm] > b: b, bi = c[mm], k0 + mm
            m2 = k0 + int(np.argmax(best[k0:k1]))
            if best[m2] - beta + g[j] > b: b, bi = best[m2] - beta + g[j], m2
        best[j], back[j] = b, bi
        if j == 0 or best[j] > run_max[j - 1]: run_max[j], run_arg[j] = best[j], j
        else: run_max[j], run_arg[j] = run_max[j - 1], run_arg[j - 1]
    sel = np.zeros(n, bool); j = int(run_arg[-1]) if run_max[-1] > 0 else -1
    while j >= 0: sel[j] = True; j = back[j]
    return t[sel]


# ----------------------------------------------------------------------------- tuning (other participants only)
def fast_match(p, lab, tol=0.15):
    if len(p) == 0: return np.array([0, 0, len(lab)])
    j = np.clip(np.searchsorted(lab, p), 1, len(lab) - 1)
    j = np.where(np.abs(lab[j - 1] - p) <= np.abs(lab[j] - p), j - 1, j)
    hit = np.abs(lab[j] - p) <= tol; tp = len(np.unique(j[hit]))
    return np.array([tp, len(p) - tp, len(lab) - tp])


def _one(rid):
    t, r = candidates(rid); lab = C.load_labels_dur(rid)[1]
    pg = {k: detect(t, r, *k) + LAG for k in GRID_GREEDY}
    pd = {k: detect_dp(t, r, *k) + LAG for k in GRID_DP}
    return rid, {("g",) + k: (fast_match(v, lab), v) for k, v in pg.items()} | {("dp",) + k: (fast_match(v, lab), v) for k, v in pd.items()}


def nested(tab, recs, kind):
    preds, chosen = {}, {}
    keys = [k for k in next(iter(tab.values())) if k[0] == kind]
    for te in FOLDS:
        tot = {k: np.sum([tab[r][k][0] for r, p in recs if p not in te], 0) for k in keys}
        f1 = {k: 2 * v[0] / max(2 * v[0] + v[1] + v[2], 1) for k, v in tot.items()}
        kb = max(f1, key=f1.get); chosen["+".join(te)] = (kb, round(f1[kb], 4))
        for r, p in recs:
            if p in te: preds[r] = tab[r][kb][1]
    return preds, chosen


def category_recall(pr, R, LB):
    """share of labels of each category that a detector hits (+-0.15 s, one-to-one per recording)."""
    hit = np.zeros(len(LB["t"]), bool)
    for rid in np.unique(LB["rid"]):
        ii = np.where(LB["rid"] == rid)[0]; lab = LB["t"][ii]; p = np.sort(np.asarray(pr.get(rid, []), float))
        if len(p) == 0: continue
        pairs = sorted((abs(lab[j] - x), i, j) for i, x in enumerate(p)
                       for j in range(np.searchsorted(lab, x - 0.15), np.searchsorted(lab, x + 0.15, "right")))
        up, ut = set(), set()
        for _, i, j in pairs:
            if i in up or j in ut: continue
            up.add(i); ut.add(j); hit[ii[j]] = True
    return {c: hit[R["cat"] == c].mean() for c in np.unique(R["cat"])}


def fp_kinds(pr, LB):
    """unmatched detections: inside a labelled bout (< 1.5 s from a label) or outside."""
    inb = out = 0
    for rid, p in pr.items():
        lab = LB["t"][LB["rid"] == rid]; p = np.sort(p)
        _, _, _, _ = C.match(p, lab)
        if len(lab) == 0: out += len(p); continue
        d = np.min(np.abs(p[:, None] - lab[None]), 1)
        un = d > 0.15
        inb += int((un & (d < 1.5)).sum()); out += int((un & (d >= 1.5)).sum())
    return inb, out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    # NOTE: the __main__ re-run needs chew pipeline audit/cycle2/audio_shape/evallib.py, which is not vendored
    # (the review app only imports the detector functions and constants above).
    import evallib as E
    recs = C.recordings()
    with ProcessPoolExecutor(3) as ex:
        tab = dict(ex.map(_one, [r for r, _ in recs]))
    pg, cg = nested(tab, recs, "g"); pdp, cdp = nested(tab, recs, "dp")
    os.makedirs(f"{HERE}/outputs", exist_ok=True)
    np.savez(f"{HERE}/outputs/rule_preds.npz", **pg); np.savez(f"{HERE}/outputs/rule_dp_preds.npz", **pdp)
    OUT = C.OUT
    ref = {"DSP + post": dict(np.load(f"{OUT}/dsp_preds.npz")), "CNN noaug_long": dict(np.load(f"{OUT}/cnn_preds_noaug_long.npz")),
           "ensemble": dict(np.load(f"{OUT}/ensemble_best_preds.npz"))}
    allp = {"RULES (greedy, held out)": pg, "RULES + tempo DP": pdp} | ref
    L = ["chosen per held-out pair (setting, pooled F1 on the other 12 participants):"]
    for f in cg: L.append(f"   {f:8s} greedy (HI, LO) {cg[f][0][1:]} {cg[f][1]}   |  DP (TH, LAM) {cdp[f][0][1:]} {cdp[f][1]}")
    res = [E.full_eval(v, k) for k, v in allp.items()]
    L.append("\n| method | P | R | F1 | count err | 10 s MAE | video P | video R | video F1 | video count err | P7 F1 / video F1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        L.append(f"| {r['name']} | {r['precision']:.3f} | {r['recall']:.3f} | **{r['f1']:.3f}** | {100*r['count_err']:.1f}% | {r['win10_mae']:.2f} | "
                 f"{r['vP']:.3f} | {r['vR']:.3f} | {r['vF1']:.3f} | {100*r['vcount_err']:.1f}% | {r['per_pid_f1']['P7']:.3f} / {r['v_pid'].get('P7', np.nan):.3f} |")
    L.append("\nper participant: label F1 (video F1)")
    L.append("pid  " + "".join(f"{r['name'][:18]:>20s}" for r in res))
    for p in PIDS: L.append(f"{p:4s} " + "".join(f"{r['per_pid_f1'][p]:11.3f} ({r['v_pid'].get(p, np.nan):.3f})" for r in res))
    L.append("\nper fold label F1 (" + ", ".join("+".join(f) for f in FOLDS) + ")")
    for nm, pr in allp.items():
        L.append(f"   {nm:26s} " + " ".join(f"{C.evaluate({k: v for k, v in pr.items() if k.split('_')[0] in f})['f1']:.3f}" for f in FOLDS))
    # ablation (setting = most common greedy choice, all participants; insight only)
    kb = Counter(v[0] for v in cg.values()).most_common(1)[0][0]; hi, lo = kb[1:]
    CA = {r: candidates(r) for r, _ in recs}
    L.append(f"\nablation at HI={hi}, LO={lo} (all participants, insight only):")
    abl = {"R1-R5 peaks r>=HI, 0.35 s refractory": lambda t, r: (lambda x: x[np.r_[True, np.diff(x) > 0.35]] if len(x) else x)(t[r >= hi]),
           "+ R7 one per cycle (adaptive)": lambda t, r: t[r >= hi][one_per_cycle(t[r >= hi], r[r >= hi], t[r >= hi])],
           "+ R9-R11 gap fill, bout edges, isolation": lambda t, r: detect(t, r, hi, lo)}
    for nm, f in abl.items():
        L.append("   " + E.line(E.full_eval({rr: f(*CA[rr]) + LAG for rr, _ in recs}, nm)))
    # where the rules lose: recall per label category, false-positive location
    R = dict(np.load(f"{HERE}/cache/label_cat.npz", allow_pickle=True)); LB = dict(np.load(f"{HERE}/cache/labels.npz"))
    cats = ["a_clear", "a_busy", "d_double", "b_weak_rhy", "b_weak_off", "c_none_vid", "c_none_novid", "c_none_unk", "e_tap", "e_long", "f_timing"]
    L.append("\nlabel recall by label category (why the rules lose):\n   " + f"{'method':26s}" + "".join(f"{c[:10]:>11s}" for c in cats))
    for nm, pr in allp.items():
        cr = category_recall(pr, R, LB); L.append(f"   {nm:26s}" + "".join(f"{cr.get(c, np.nan):11.3f}" for c in cats))
    L.append("\nunmatched detections: inside labelled bouts (< 1.5 s from a label) / outside")
    for nm, pr in allp.items():
        a, b = fp_kinds(pr, LB); L.append(f"   {nm:26s} {a:6d} / {b:6d}")
    open(f"{HERE}/tables/rule_results.txt", "w").write("\n".join(L)); print("\n".join(L))
    # example figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(4, 1, figsize=(16, 11))
    for ax, rid in zip(axs, ["P11_cabbage", "P12_rice", "P7_rice", "P3_beef"]):
        lab = C.load_labels_dur(rid)[1]; t0 = lab[len(lab) // 2] - 4; e = env(rid)
        k0, k1 = int(t0 * 100), int((t0 + 8) * 100); tk = np.arange(k0, k1) / 100
        Ls = gaussian_filter1d(e["L"], SM); dL = Ls - median_filter(Ls, 101, mode="nearest")
        ax.plot(tk, gaussian_filter1d(e["L"], 1.5)[k0:k1] - median_filter(Ls, 101, mode="nearest")[k0:k1], color="0.7", lw=0.7, label="30-250 Hz (fine)")
        ax.plot(tk, dL[k0:k1], color="C0", lw=1.2, label="detection envelope")
        for x in lab[(lab > t0) & (lab < t0 + 8)]: ax.axvline(x, color="g", lw=1)
        for nm, pr, col, y in (("rules", pg, "r", 1.0), ("CNN", ref["CNN noaug_long"], "m", 0.92), ("ensemble", ref["ensemble"], "k", 0.84)):
            p = pr[rid]; p = p[(p > t0) & (p < t0 + 8)]
            ax.plot(p, np.full(len(p), ax.get_ylim()[1] * y), "v", color=col, label=nm)
        ax.set_title(f"{rid}: green = labels; markers = detections (key-press time)", fontsize=9); ax.set_xlim(t0, t0 + 8)
    axs[0].legend(fontsize=7, ncol=5); plt.tight_layout(); plt.savefig(f"{HERE}/figs/rule_example.png", dpi=85)

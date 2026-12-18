"""Interpretable, non-ML chew detector for the earring contact-mic (repo .venv) -- the "Rules, no ML" row of README.md.

Physics it encodes (from the 2026-12 audit of the chew sound shape and of the labels):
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
Variant 'tempo DP' (also deterministic, no learning; the stored "rules" predictions): replace R6-R11 by the exact best
   subset of candidates under sum log(r/TH) - LAM (log(interval / T))^2 per in-bout step - 3 per bout break,
   interval >= 0.2 s (TH, LAM [grid]).
Only HI, LO (or TH, LAM) are chosen, on the OTHER participants (the 7 participant-pair folds of cnn_detector.py),
by pooled label F1 at +-0.15 s.  SM, the 1 s median and the 4 dB decay were set while designing the rules on pooled
data (SM = 60 ms equals the DSP's 120 ms Gaussian width that its own per-fold search picked).
Envelopes come from envlib.py (env_cache/).  Usage: python chew_rules.py
  -> outputs/rule_dp_preds.npz (tempo DP, the README row) and outputs/rule_preds.npz (greedy R6-R11), held out.
"""
import os, sys, itertools, numpy as np
from collections import Counter
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d, median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envlib import env, build, C, HERE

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


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    recs = C.recordings()
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(build, [r for r, _ in recs]))                        # envelopes (cached)
        tab = dict(ex.map(_one, [r for r, _ in recs]))
    pg, cg = nested(tab, recs, "g"); pdp, cdp = nested(tab, recs, "dp")
    os.makedirs(f"{HERE}/outputs", exist_ok=True)
    np.savez(f"{HERE}/outputs/rule_preds.npz", **pg); np.savez(f"{HERE}/outputs/rule_dp_preds.npz", **pdp)
    print("chosen per held-out pair (setting, pooled F1 on the other 12 participants):")
    for f in cg: print(f"   {f:8s} greedy (HI, LO) {cg[f][0][1:]} {cg[f][1]}   |  DP (TH, LAM) {cdp[f][0][1:]} {cdp[f][1]}")
    for nm, pr in (("RULES (greedy, held out)", pg), ("RULES + tempo DP", pdp)):
        print(C.fmt(C.evaluate(pr, name=nm)))

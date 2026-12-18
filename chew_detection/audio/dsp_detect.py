"""Step 3: classic signal-processing chew detector, tuned leave-one-participant-out.

For every detection function (DF) from dsp_features.py and every peak-picking setting
  normalisation  : 'z'   per-recording robust z-score (median / IQR) -> gain-invariant
                   'abs' no normalisation, absolute threshold on log10 level (only for
                         the raw-gain and peak-normalised envelopes: shows what
                         'normalize the volume' buys when the threshold is fixed)
  smoothing      : Gaussian, width 0 / 50 / 120 / 180 ms (sigma = width/2)
  adaptive       : threshold above a rolling median of 1 s or 3 s, or none
  min_dist       : 0.30 / 0.35 / 0.40 / 0.45 s refractory period between chews
  threshold      : grid
we record (tp, fp, fn) per recording. Then for each held-out participant the setting with
the best pooled F1 on the other 13 participants is chosen and scored on the held-out one.
Predicted peaks are shifted +SHIFT s because the energy burst precedes the label.
(A 'rhythm gate' post-filter was tried and scored the same, 0.671 vs 0.670; removed.)
"""
import json, os, itertools, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d, median_filter, gaussian_filter1d, maximum_filter1d
from common import recordings, pick_peaks, match, evaluate, fmt, FEATS, OUT, TOL, FPS, HOP, load

SHIFT = 0.05
# Post-processing (audit cycle2/audio_fpfn): chosen per fold on the other participants, after the DF / setting.
#   loud : drop a peak whose 10 ms sample-peak level (max over +-80 ms) is >= loud dB above the recording
#          median (earring taps / handling / clipped clatter; real chews: 99th pct 39 dB)
#   adapt: per-recording threshold = max(th, adapt x median height of the recording's peaks above th)
#          (relative threshold: stops a quiet background from firing at th and keeps th low for weak coupling)
POST_GRID = list(itertools.product([None, 35.0, 40.0, 45.0, 50.0], [None, 0.3, 0.4, 0.5, 0.6], [0.1, 0.15, 0.2]))
SMOOTH = [0.0, 0.05, 0.12, 0.18]   # Gaussian width; sigma = width/2 (audit 2026-11-23)
ADAPT = [None, 1.0, 3.0]
MIND = [0.30, 0.35, 0.40, 0.45]
TH_Z = list(np.round(np.arange(0.0, 3.01, 0.1), 2))
TH_ABS = list(np.round(np.arange(-4.0, -0.49, 0.25), 2))
TH_ABS_ADAPT = list(np.round(np.arange(0.0, 1.01, 0.1), 2))


def fast_match(p, lab, tol=TOL):
    """Vectorised approximation of common.match used only inside the tuning sweep:
    each prediction is assigned to its nearest label; tp = labels hit at least once
    within tol.  (Differs from the exact greedy matching only when two predictions share
    a nearest label while another label is free -- rare at min_dist >= 0.3 s.)"""
    if len(p) == 0: return 0, 0, len(lab)
    j = np.clip(np.searchsorted(lab, p), 1, len(lab) - 1)
    j = np.where(np.abs(lab[j - 1] - p) <= np.abs(lab[j] - p), j - 1, j)
    hit = np.abs(lab[j] - p) <= tol
    tp = len(np.unique(j[hit]))
    return tp, len(p) - tp, len(lab) - tp


def df_names():
    z = np.load(os.path.join(FEATS, recordings()[0][0] + "_dsp.npz"))
    names = [k for k in z.files]
    return names + ["combo_low_high", "combo_all_bands"]


def get_df(z, name):
    rn = lambda s: (s - np.median(s)) / (np.subtract(*np.percentile(s, [75, 25])) + 1e-9)
    if name == "combo_low_high":
        return np.mean([rn(z[k]) for k in ("b30_150_logrms", "b2k_4k_logrms", "b3k_8k_logrms")], 0), True
    if name == "combo_all_bands":
        return np.mean([rn(z[k]) for k in z.files if k.endswith("_logrms") and "30_8k" not in k], 0), True
    return z[name], False


def settings_for(name):
    out = []
    modes = ["z"] + (["abs"] if name.endswith("_logrms") or name.endswith("_logrms_peak") else [])
    for mode, sm, ad, md in itertools.product(modes, SMOOTH, ADAPT, MIND):
        ths = TH_Z if mode == "z" else (TH_ABS if ad is None else TH_ABS_ADAPT)
        for th in ths:
            out.append((mode, sm, ad, md, float(th)))
    return out


def score_recording(args):
    rid, labels, names = args
    z = np.load(os.path.join(FEATS, rid + "_dsp.npz"))
    res = {}
    for name in names:
        s, prenormed = get_df(z, name)
        s = s.astype(np.float64)
        sz = s if prenormed else (s - np.median(s)) / (np.subtract(*np.percentile(s, [75, 25])) + 1e-9)
        pre = {}
        for st in settings_for(name):
            mode, sm, ad, md, th = st
            if (mode, sm, ad) not in pre:   # smoothing + rolling-median once per combo
                b = sz if mode == "z" else s
                if sm > 0: b = gaussian_filter1d(b, sm * FPS / 2.0)   # must match common.pick_peaks
                if ad: b = b - median_filter(b, size=int(ad * FPS) | 1, mode="nearest")
                pre[(mode, sm, ad)] = b
            p = find_peaks(pre[(mode, sm, ad)], height=th, distance=int(md * FPS))[0] / FPS + SHIFT
            res[(name,) + st] = fast_match(p, labels, TOL)
    return rid, res


def loso(table, rec_pid):
    """table: {rid: {key: (tp,fp,fn)}} -> per-held-out-pid chosen key."""
    keys = list(next(iter(table.values())).keys())
    pids = sorted(set(rec_pid.values()))
    tot = {p: np.zeros((len(keys), 3)) for p in pids}
    for rid, d in table.items():
        tot[rec_pid[rid]] += np.array([d[k] for k in keys])
    allsum = sum(tot.values())
    chosen = {}
    for p in pids:
        tr = allsum - tot[p]
        f1 = 2 * tr[:, 0] / np.maximum(2 * tr[:, 0] + tr[:, 1] + tr[:, 2], 1)
        chosen[p] = keys[int(np.argmax(f1))]
    return chosen, keys, allsum


def loud_db(rid, n):
    """per-frame (FPS) sample-peak level, max over +-80 ms, in dB above the recording median."""
    x = np.abs(load(rid)[0])
    xp = np.pad(x, (HOP // 2, max(0, n * HOP - len(x)) + HOP), mode="constant")[:n * HOP]
    db = 20 * np.log10(xp.reshape(n, HOP).max(1) + 1e-6)
    return maximum_filter1d(db, 17) - np.median(db)


def detection_function(rid, key):
    name, mode, sm, ad, md, th = key
    z = np.load(os.path.join(FEATS, rid + "_dsp.npz"))
    s, prenormed = get_df(z, name)
    s = s.astype(np.float64)
    if mode == "z" and not prenormed:
        s = (s - np.median(s)) / (np.subtract(*np.percentile(s, [75, 25])) + 1e-9)
    if sm > 0: s = gaussian_filter1d(s, sm * FPS / 2.0)          # = common.pick_peaks
    if ad: s = s - median_filter(s, size=int(ad * FPS) | 1, mode="nearest")
    return s


def post_peaks(s, loud, md, post):
    """peaks of the (smoothed, median-removed) DF with the post-processing (loud_lim, adapt, th)."""
    lim, c, th = post
    pk = find_peaks(s, height=th, distance=int(md * FPS))[0]
    if c is not None and len(pk):
        pk = find_peaks(s, height=max(th, c * np.median(s[pk])), distance=int(md * FPS))[0]
    if lim is not None:
        pk = pk[loud[pk] < lim]
    return pk / FPS + SHIFT


def predict(rid, key, post=None):
    name, mode, sm, ad, md, th = key
    s = detection_function(rid, key)
    if post is None:
        return find_peaks(s, height=th, distance=max(1, int(md * FPS)))[0] / FPS + SHIFT
    return post_peaks(s, loud_db(rid, len(s)), md, post)


def choose_post(chosen, recs, rec_pid, labels):
    """per held-out participant: (loud, adapt, th) maximising pooled F1 on the other participants."""
    pids = sorted(set(rec_pid.values()))
    tab = {}
    for rid, _ in recs:
        k = chosen[rec_pid[rid]]; s = detection_function(rid, k); L = loud_db(rid, len(s))
        tab[rid] = np.array([fast_match(post_peaks(s, L, k[4], p), labels[rid], TOL) for p in POST_GRID])
    out = {}
    for P in pids:
        tot = sum(v for r, v in tab.items() if rec_pid[r] != P)
        f1 = 2 * tot[:, 0] / np.maximum(2 * tot[:, 0] + tot[:, 1] + tot[:, 2], 1)
        out[P] = POST_GRID[int(np.argmax(f1))]
    return out


if __name__ == "__main__":
    from common import load_labels_dur
    recs = recordings(); rec_pid = dict(recs)
    names = df_names()
    summary = []
    per_df_rows = []
    jobs = [(rid, load_labels_dur(rid)[1], names) for rid, _ in recs]
    table = {}
    with ProcessPoolExecutor(5) as ex:
        for rid, r in ex.map(score_recording, sorted(jobs, key=lambda j: -len(j[1]))):
            table[rid] = r
    # per-DF LOSO (best setting of each DF chosen on training pids)
    for name in names:
        sub = {rid: {k: v for k, v in d.items() if k[0] == name} for rid, d in table.items()}
        for mode in ("z", "abs"):
            sub2 = {rid: {k: v for k, v in d.items() if k[1] == mode} for rid, d in sub.items()}
            if not next(iter(sub2.values())): continue
            chosen, _, _ = loso(sub2, rec_pid)
            preds = {rid: predict(rid, chosen[rec_pid[rid]]) for rid, _ in recs}
            r = evaluate(preds, name=f"{name}[{mode}]")
            r["chosen_example"] = [str(v) for v in chosen["P1"]]
            per_df_rows.append(r); print(fmt(r), flush=True)
    # overall: the DF *and* setting chosen per fold
    chosen, keys, allsum = loso(table, rec_pid)
    preds = {rid: predict(rid, chosen[rec_pid[rid]]) for rid, _ in recs}
    r = evaluate(preds, name="DSP best-of-all LOSO")
    r["chosen_per_fold"] = {p: [str(v) for v in k] for p, k in chosen.items()}
    summary.append(r); print("==>", fmt(r), flush=True)
    # post-processing (loud rejector + recording-relative threshold), chosen per fold on the other participants
    labels = {rid: load_labels_dur(rid)[1] for rid, _ in recs}
    post = choose_post(chosen, recs, rec_pid, labels)
    preds_post = {rid: predict(rid, chosen[rec_pid[rid]], post[rec_pid[rid]]) for rid, _ in recs}
    r2 = evaluate(preds_post, name="DSP + loud/adapt post LOSO")
    r2["post_per_fold"] = {p: [str(v) for v in k] for p, k in post.items()}
    summary.append(r2); print("==>", fmt(r2), flush=True)
    np.savez(os.path.join(OUT, "dsp_preds_nopost.npz"), **preds)
    preds = preds_post
    np.savez(os.path.join(OUT, "dsp_preds.npz"), **preds)
    per_df_rows.sort(key=lambda r: -r["f1"])
    json.dump({"overall": summary, "per_df": per_df_rows}, open(os.path.join(OUT, "dsp_results.json"), "w"), indent=1)
    print("\nTop 15 single DFs (LOSO):")
    for r in per_df_rows[:15]: print(fmt(r))

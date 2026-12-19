"""Score every method participant-held-out and write results/*.csv + figures/*.png.

Methods: rule (frozen chews.csv snapshot), TCN variants (LOPO scores), GBM, and ensembles
(TCN heatmap averaged with a Gaussian heatmap of the rule chews).  Ensemble thresholds are chosen
for each test participant on the OTHER participants' out-of-fold scores.
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import features as FE, common as C

S = FE.sids(); META = {s: FE.session_meta(s) for s in S}
PIDS = sorted({FE.pid(s) for s in S}, key=lambda p: int(p[1:]))
EVAL = [s for s in S if META[s]["offset"] is not None and META[s]["sync"] not in FE.BAD_SYNC and len(META[s]["keys"])]
T = {s: FE.get(s)["t"] for s in S}
FOUND = {s: FE.get(s)["found"] for s in S}
ANN = FE.load_annotations()
PHASE, NPH = FE.estimate_phase(ANN, META)
RES = os.path.join(HERE, "results"); FIG = os.path.join(HERE, "figures")


def peaks_all(scores, th_by_pid):
    return {s: C.pick_peaks(scores[s], T[s], *th_by_pid[FE.pid(s)])[0] for s in scores}


def pooled(preds, ss, ref="keys", tol=C.TOL):
    tp = nd = nl = 0
    for s in ss:
        m = META[s]; p = np.asarray(preds[s]); p = p[(p >= m["span"][0]) & (p <= m["span"][1])]
        tp += C.match(p, m[ref], tol); nd += len(p); nl += len(m[ref])
    return C.prf(tp, nd, nl)


def lopo_threshold(scores, ss):
    """th per participant chosen on the other participants' out-of-fold scores."""
    grid = [(th, md) for md in (0.25, 0.3, 0.35) for th in np.arange(0.1, 0.71, 0.05)]
    cache = {g: {s: C.pick_peaks(scores[s], T[s], *g)[0] for s in ss} for g in grid}
    per = {}
    for p in PIDS:
        oth = [s for s in ss if FE.pid(s) != p]
        per[p] = max(grid, key=lambda g: pooled(cache[g], oth)[2])
    return per


METHODS = {}
METHODS["rule_old"] = {s: FE.rule_chews(s) for s in S}          # snapshot taken before the 2026-12-18 regen


def _new(s, src=None):
    p = os.path.join(FE.OUT, s, "chews.csv")
    if not os.path.exists(p):
        return np.array([])
    d = pd.read_csv(p)
    if src and "source" in d:
        d = d[d.source == src]
    return d.t.values


METHODS["rule_new"] = {s: _new(s) for s in S}                      # H1 + audio fill (current outputs/)
METHODS["rule_new_video"] = {s: _new(s, "video") for s in S}       # its video chews only
AUDIO_FILL = {s: _new(s, "audio_fill") for s in S}
SCORES = {}
VPHASE = {}
for v in sorted(os.listdir(RES)):
    f = os.path.join(RES, v, "cv_scores.npz")
    if os.path.isdir(os.path.join(RES, v)) and os.path.exists(f):
        sc = dict(np.load(f)); info = json.load(open(os.path.join(RES, v, "cv_info.json")))
        if set(sc) != set(S):
            continue
        thp = {fo["test"][0]: (fo["th"], fo["md"]) for fo in info["folds"] for _ in [0]}
        thp = {p: (fo["th"], fo["md"]) for fo in info["folds"] for p in fo["test"]}
        SCORES[v] = sc
        VPHASE[v] = info.get("phase", PHASE)
        METHODS[v] = peaks_all(sc, thp)
g = os.path.join(RES, "gbm", "cv_cands.json")
if os.path.exists(g):
    gj = json.load(open(g))
    METHODS["gbm"] = {s: C.nms(np.array(gj[s]["t"]), np.array(gj[s]["p"]), gj[s]["th"], gj[s]["gap"]) for s in S if s in gj}
# ensembles: TCN heatmap averaged with a rule-chew heatmap
ENS_TH = {}
RULE_H = {s: C.gauss_target(T[s], METHODS["rule_old"][s], 0.067) for s in S}
for v in list(SCORES):
    if v.startswith("tcn"):
        ens = {s: 0.5 * SCORES[v][s] + 0.5 * RULE_H[s] for s in S}
        lt = lopo_threshold(ens, EVAL)
        METHODS[v + "+rule_avg"] = peaks_all(ens, lt)
        ENS_TH[v] = (float(np.median([x[0] for x in lt.values()])), float(np.median([x[1] for x in lt.values()])))
        SCORES[v + "+rule_avg"] = ens

for v in ("tcn", "tcn_ann"):        # model + the new detector's audio-fill chews where the model is silent
    if v in METHODS:
        METHODS[v + "+audio_fill"] = {s: np.sort(np.r_[METHODS[v][s], [a for a in AUDIO_FILL[s]
                                      if not len(METHODS[v][s]) or np.min(np.abs(METHODS[v][s] - a)) > 0.3]]) for s in S}
json.dump(ENS_TH, open(os.path.join(RES, "ens_thresholds.json"), "w"), indent=1)
# ------------------------------------------------------------------ pooled table
rows = []
sets = {"eval82 (sync ok)": EVAL, "eval81 (excl. corrected_video)": [s for s in EVAL if META[s]["sync"] != "corrected_video"]}
for name, pr in METHODS.items():
    for sn, ss in sets.items():
        P, R, F = pooled(pr, ss); F25 = pooled(pr, ss, tol=C.TOL2)[2]
        au = [s for s in ss if len(META[s]["audio"])]
        Fa = pooled(pr, au, ref="audio")[2]
        ce = [abs(len([x for x in pr[s] if META[s]["span"][0] <= x <= META[s]["span"][1]]) - len(META[s]["keys"])) / len(META[s]["keys"]) for s in ss]
        rows.append(dict(method=name, set=sn, n=len(ss), P=P, R=R, F1_015=F, F1_025=F25,
                         med_abs_count_err=np.median(ce), F1_vs_audio_015=Fa))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(RES, "pooled.csv"), index=False, float_format="%.3f")
print(tab[tab.set.str.startswith("eval82")].to_string(index=False, float_format="%.3f"))
print(tab[tab.set.str.startswith("eval81")][["method", "F1_015"]].to_string(index=False, float_format="%.3f"))

# ------------------------------------------------------------------ per participant
pp = []
for p in PIDS:
    ss = [s for s in EVAL if FE.pid(s) == p]
    r = dict(participant=p, n_sessions=len(ss))
    for name, pr in METHODS.items():
        r[name] = pooled(pr, ss)[2]
    pp.append(r)
pp = pd.DataFrame(pp); pp.to_csv(os.path.join(RES, "per_participant_f1.csv"), index=False, float_format="%.3f")
print(pp.to_string(index=False, float_format="%.3f"))
ps = []
for s in EVAL:
    r = dict(session=s, sync=META[s]["sync"], n_keys=len(META[s]["keys"]), face_found=FOUND[s].mean())
    for name, pr in METHODS.items():
        r[name] = pooled(pr, [s])[2]
    ps.append(r)
pd.DataFrame(ps).to_csv(os.path.join(RES, "per_session_f1.csv"), index=False, float_format="%.3f")

# ------------------------------------------------------------------ face-lost frames
def lost_mask(s, x):
    t, f = T[s], FOUND[s].astype(float)
    k = np.convolve(f, np.ones(15) / 15, "same")      # +-0.25 s
    return np.interp(x, t, k) < 0.5


fl = []
for name, pr in METHODS.items():
    tpl = nl = ndl = tpd = 0
    for s in EVAL:
        m = META[s]; lo, hi = m["span"]
        p = np.asarray(pr[s]); p = p[(p >= lo) & (p <= hi)]
        kl = m["keys"][lost_mask(s, m["keys"])]; pl = p[lost_mask(s, p)] if len(p) else p
        nl += len(kl); ndl += len(pl)
        tpl += C.match(p, kl); tpd += C.match(pl, m["keys"])
    fl.append(dict(method=name, keys_in_face_lost=nl, recall_there=tpl / max(1, nl), preds_in_face_lost=ndl,
                   precision_there=tpd / max(1, ndl)))
fl = pd.DataFrame(fl); fl.to_csv(os.path.join(RES, "face_lost.csv"), index=False, float_format="%.3f")
print(fl.to_string(index=False, float_format="%.3f"))

# ------------------------------------------------------------------ residual lag (key - prediction)
lag = []
for name in METHODS:
    for p in PIDS:
        d = [k - x for s in EVAL if FE.pid(s) == p for x, k in C.match_pairs(METHODS[name][s], META[s]["keys"], C.TOL2)]
        lag.append(dict(method=name, participant=p, median_lag_s=np.median(d) if d else np.nan, n=len(d)))
pd.DataFrame(lag).to_csv(os.path.join(RES, "residual_lag.csv"), index=False, float_format="%.3f")

# ------------------------------------------------------------------ gold check
gold_rows = []
for sid, lst in ANN.items():
    for a in lst:
      for wtag, wins in (("full", a["windows"]), ("0-55", [(lo, min(hi, 55.0)) for lo, hi in a["windows"]])):
        g = a["chews"][FE.in_windows(a["chews"], wins)]
        for name, pr, conv in [(n, q, c) for n, q in METHODS.items() for c in ("shift", "snap")]:
            if conv == "shift":
                p = np.asarray(pr[sid]) - VPHASE.get(name.split("+")[0], PHASE)   # key -> reviewer convention
            else:
                p = FE.to_reviewer(sid, pr[sid], PHASE)[0]  # snapped to jaw peak + 50 ms
            p = p[FE.in_windows(p, wins)]
            for tol in (C.TOL, C.TOL2):
                tp = C.match(p, g, tol); P, R, F = C.prf(tp, len(p), len(g))
                gold_rows.append(dict(session=sid, by=a["by"], windows=str(wins), win=wtag, method=name, conv=conv, tol=tol,
                                      n_gold=len(g), n_pred=len(p), tp=tp, P=P, R=R, F1=F,
                                      preds_8_11s=int(((p >= 8) & (p <= 11.5)).sum()),
                                      preds_15_9_16_6s=int(((p >= 15.9) & (p <= 16.6)).sum()),
                                      fp_times=" ".join(f"{x:.2f}" for x in p if not any(abs(x - y) <= tol for y in g))))
        # figure
        lo, hi = a["windows"][0]
        show = [m for m in METHODS if m in ("rule_old", "rule_new", "tcn", "gbm")]
        fig, ax = plt.subplots(len(show) + 1, 1, figsize=(15, 1.3 * (len(show) + 1) + 1), sharex=True)
        sig = pd.read_csv(os.path.join(FE.OUT, sid, "signals.csv"))
        mm = (sig.t >= lo) & (sig.t <= hi)
        ax[0].plot(sig.t[mm], sig.jaw[mm], color="0.3", lw=1); ax[0].set_ylabel("jaw wave", fontsize=8)
        k = META[sid]["keys"]; k = k[(k >= lo) & (k <= hi)]
        for i, m in enumerate(show, 1):
            if m in SCORES:
                tt = T[sid]; w = (tt >= lo) & (tt <= hi)
                ax[i].plot(tt[w] - PHASE, SCORES[m][sid][w], color="tab:purple", lw=1)
            p = FE.to_reviewer(sid, METHODS[m][sid], PHASE)[0]; p = p[(p >= lo) & (p <= hi)]
            ax[i].vlines(p, 0, 1, color="tab:blue", lw=2, label="pred (reviewer conv.)")
            ax[i].set_ylabel(m, fontsize=8); ax[i].set_ylim(0, 1.05)
        for x in ax:
            for gg in a["chews"][FE.in_windows(a["chews"], a["windows"])]: x.axvline(gg, color="tab:green", lw=1.2, alpha=0.8)
            for kk in k: x.axvline(kk, color="tab:red", lw=0.8, ls="--", alpha=0.6)
        ax[0].set_title(f"{sid} gold ({a['by']}, {lo:.0f}-{hi:.0f}s): green=reviewer chew, red dashed=key press, "
                        f"blue=prediction snapped to jaw peak+50ms; purple=model heatmap (fold without {FE.pid(sid)})")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, f"gold_{sid}_{a['by']}.png"), dpi=110); plt.close(fig)
gd = pd.DataFrame(gold_rows); gd.to_csv(os.path.join(RES, "gold_check.csv"), index=False, float_format="%.3f")
print(f"\nphase (key - reviewer) = {PHASE:+.3f} s from {NPH} chews")
print(gd.drop(columns=["windows"]).to_string(index=False, float_format="%.3f"))

# ------------------------------------------------------------------ per-participant figure
show = [m for m in ["rule_old", "rule_new_video", "rule_new", "gbm", "tcn", "tcn+audio_fill"] if m in pp]
fig, ax = plt.subplots(figsize=(13, 4))
w = 0.8 / len(show)
for i, m in enumerate(show):
    ax.bar(np.arange(len(pp)) + i * w, pp[m], w, label=m)
ax.set_xticks(np.arange(len(pp)) + 0.4 - w / 2); ax.set_xticklabels(pp.participant)
ax.set_ylim(0.4, 1); ax.set_ylabel("F1 vs key presses @ +-0.15 s"); ax.legend(ncol=len(show), fontsize=8)
ax.set_title("Participant-held-out F1 (LOPO), 82 sync-ok sessions"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "per_participant_f1.png"), dpi=120); plt.close(fig)

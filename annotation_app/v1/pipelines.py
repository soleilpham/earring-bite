"""Step-by-step audio detector pipelines for the review app (repo .venv; read-only on the detectors).

Every pipeline returns its intermediate signals ("lanes"), a chew count after each step (waterfall) and the final
chews, for a parameter set; with the default parameters (the ones the held-out run chose for this participant) the
final chews equal the stored predictions exactly (checked by check_defaults()).

  dsp       chew_detection/audio/dsp_detect.py: detection function (30-150 Hz band -> TKEO, from features/<sid>_dsp.npz)
            -> robust z -> Gaussian smoothing -> 1 s rolling-median subtraction -> threshold + min-distance peaks
            -> recording-relative threshold -> loud-tap filter -> + 50 ms
  rules     vendor/label_explain/chew_rules.py (tempo-DP variant = stored "rules"):
            30-250 Hz envelope -> 60 ms smoothing - 1 s median background -> candidate peaks -> evidence
            min(level, decay - 4 dB) -> long-sound / tap rejection -> r = evidence / typical -> tempo DP (TH, LAM) -> + 50 ms
  cnn / ensemble   chew_detection/audio/ensemble.py: member score curves -> weighted average -> threshold + min distance
Times are wav seconds; lanes are at 100 frames/s from wav time 0.
"""
import json, os, re, sys
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # repo root (annotation_app/v1 -> ..)
AUD = os.path.join(ROOT, "chew_detection", "audio")
LX = os.path.join(HERE, "vendor", "label_explain")   # vendored from chew pipeline audit/cycle2/label_explain
sys.path.insert(0, AUD)
sys.path.insert(0, LX)
import common as AC          # noqa: E402
import dsp_detect as DD      # noqa: E402
import chew_rules as CR      # noqa: E402
from envlib import env       # noqa: E402

FPS = AC.FPS
OUT = os.path.join(AUD, "outputs")
ENS_SRC = {"cnn": f"{OUT}/cnn_scores_noaug_long.npz", "cnn_dsp": f"{OUT}/cnn_scores_dsp_long.npz",
           "gbm": f"{AUD}/gbm_cache/scores_short+long_w3.npz", "cnn_s1": f"{OUT}/cnn_scores_noaug_long_s1.npz",
           "cnn_s2": f"{OUT}/cnn_scores_noaug_long_s2.npz", "cnn_s3": f"{OUT}/cnn_scores_noaug_long_s3.npz"}
STORED = {"dsp": (f"{OUT}/dsp_preds.npz", None), "ensemble": (f"{OUT}/ensemble_best_preds.npz", None),
          "cnn": (f"{OUT}/cnn_preds_noaug_long.npz", None), "rules": (None, os.path.join(LX, "gui", "{sid}_rule_preds.npy"))}


def _pid(sid):
    return sid.split("_")[0]


# ----------------------------------------------------------------------------- defaults chosen per held-out fold
_J = {}


def _json(p):
    if p not in _J:
        _J[p] = json.load(open(p))
    return _J[p]


def defaults(kind, sid):
    p = _pid(sid)
    if kind == "dsp":
        o = _json(f"{OUT}/dsp_results.json")["overall"]
        name, mode, sm, ad, md, th = o[0]["chosen_per_fold"][p]
        loud, adapt, th2 = o[1]["post_per_fold"][p]
        return dict(df=name, sm_on=float(sm) > 0, sm=float(sm), med_on=ad not in ("None", None), med=float(ad) if ad not in ("None", None) else 1.0,
                    md=float(md), th=float(th2), adapt_on=adapt not in ("None", None), adapt=float(adapt) if adapt not in ("None", None) else 0.4,
                    loud_on=loud not in ("None", None), loud=float(loud) if loud not in ("None", None) else 40.0)
    if kind == "rules":
        txt = open(os.path.join(LX, "tables", "rule_results.txt")).read()
        th, lam = 0.18, 15.0
        for line in txt.splitlines():
            m = re.match(r"\s+(P\d+)\+(P\d+)\s+greedy.*DP \(TH, LAM\) \(([\d.]+), ([\d.]+)\)", line)
            if m and p in (m.group(1), m.group(2)):
                th, lam = float(m.group(3)), float(m.group(4))
        return dict(long_on=True, long=CR.LONG, tap_on=True, tap=CR.TAP, dec_min=CR.DEC_MIN, th=th, lam=lam)
    if kind == "ensemble":
        pk = _json(f"{OUT}/ensemble_results.json")[-1]["picks"][p]
        d = dict(th=round(float(pk["th"]), 4), md=float(pk["min_dist"]))
        for k in ENS_SRC:
            d["w_" + k] = float(pk["config"].get(k, 0.0))
        return d
    if kind == "cnn":
        for f in _json(f"{OUT}/cnn_results.json")["noaug_long"]["folds"]:
            if p in f["test"]:
                return dict(th=round(float(f["th"]), 4), md=float(f["min_dist"]))
    raise KeyError(kind)


# ----------------------------------------------------------------------------- parameter specs (UI)
def spec(kind):
    """steps: [{id, name, meaning, params: [{key, label, min, max, step, switch?}]}]"""
    if kind == "dsp":
        return [
            dict(id="df", name="band 30–150 Hz → TKEO", meaning="energy operator on the low band: spikes at sharp onsets (precomputed detection function), robust z-scored"),
            dict(id="smooth", name="Gaussian smoothing", meaning="merges one click cluster into one hump", params=[dict(key="sm", label="width (s)", min=0.02, max=0.4, step=0.01, switch="sm_on")]),
            dict(id="median", name="rolling-median subtraction", meaning="removes the slowly varying background level", params=[dict(key="med", label="window (s)", min=0.3, max=4, step=0.1, switch="med_on")]),
            dict(id="peaks", name="threshold + min distance", meaning="peaks above the threshold, at least the min distance apart", params=[dict(key="th", label="threshold (z)", min=0, max=3, step=0.05), dict(key="md", label="min distance (s)", min=0.15, max=0.8, step=0.01)]),
            dict(id="adapt", name="recording-relative threshold", meaning="raises the threshold to a fraction of this recording's median peak height", params=[dict(key="adapt", label="fraction", min=0.1, max=1.0, step=0.05, switch="adapt_on")]),
            dict(id="loud", name="loud-tap filter", meaning="drops peaks whose sample peak is this many dB above the recording median (earring taps)", params=[dict(key="loud", label="limit (dB)", min=20, max=60, step=1, switch="loud_on")]),
            dict(id="final", name="final chews (+50 ms)", meaning="peak time + 50 ms = key-press convention"),
        ]
    if kind == "rules":
        return [
            dict(id="env", name="30–250 Hz envelope", meaning="rumble level (dB), 20 ms RMS"),
            dict(id="bg", name="smoothing − 1 s background", meaning="60 ms smoothed envelope minus its 1 s running median"),
            dict(id="cand", name="candidates + evidence", meaning="peaks ≥ 1 dB; evidence = min(level, decay in 250 ms − DEC_MIN): a chew stands out and dies away fast", params=[dict(key="dec_min", label="decay offset (dB)", min=0, max=12, step=0.5)]),
            dict(id="reject", name="long-sound / tap rejection", meaning="drop candidates wider than LONG (speech, handling) or louder than TAP dB above median (taps)", params=[dict(key="long", label="max width (s)", min=0.15, max=1.2, step=0.05, switch="long_on"), dict(key="tap", label="tap limit (dB)", min=20, max=60, step=1, switch="tap_on")]),
            dict(id="rel", name="r = evidence / typical", meaning="relative to the median of the recording's top-25 % candidates"),
            dict(id="dp", name="tempo DP", meaning="best chew sequence: sum log(r/TH) − LAM·(log interval/period)² − 3 per bout break", params=[dict(key="th", label="TH", min=0.05, max=0.6, step=0.01), dict(key="lam", label="LAM", min=0, max=40, step=1)]),
            dict(id="final", name="final chews (+50 ms)", meaning="key-press convention"),
        ]
    steps = [dict(id="members", name="member score curves", meaning="out-of-fold scores of each model (0–1)",
                  params=[dict(key="w_" + k, label=k + " weight", min=0, max=2, step=0.25) for k in (ENS_SRC if kind == "ensemble" else [])])]
    steps += [dict(id="avg", name="weighted average" if kind == "ensemble" else "CNN score", meaning="the score the peaks are picked on"),
              dict(id="peaks", name="threshold + min distance", meaning="peaks above the threshold, at least the min distance apart", params=[dict(key="th", label="threshold", min=0.05, max=0.9, step=0.01), dict(key="md", label="min distance (s)", min=0.15, max=0.8, step=0.01)]),
              dict(id="final", name="final chews", meaning="peak times")]
    return steps


# ----------------------------------------------------------------------------- runs
_CACHE = {}


def _cached(key, fn):
    if key not in _CACHE:
        if len(_CACHE) > 64:
            _CACHE.clear()
        _CACHE[key] = fn()
    return _CACHE[key]


def run(kind, sid, params=None):
    d = defaults(kind, sid)
    p = dict(d); p.update({k: v for k, v in (params or {}).items() if k in d})
    out = dict(kind=kind, defaults=d, params=p, steps=spec(kind), lanes=[], counts=[])
    L = out["lanes"]
    lane = lambda id_, step, name, v, color, **kw: L.append(dict(id=id_, step=step, name=name, v=np.asarray(v, np.float32), color=color, **kw))
    if kind == "dsp":
        z = np.load(os.path.join(AC.FEATS, sid + "_dsp.npz"))
        s0 = z[d["df"]].astype(np.float64)
        s = (s0 - np.median(s0)) / (np.subtract(*np.percentile(s0, [75, 25])) + 1e-9)
        lane("df", "df", "1 · TKEO of 30–150 Hz (z)", s, "#7ee0ff")
        if p["sm_on"] and p["sm"] > 0:
            s = gaussian_filter1d(s, p["sm"] * FPS / 2.0)
        lane("smooth", "smooth", "2 · smoothed", s, "#b8e986")
        if p["med_on"]:
            s = s - median_filter(s, size=int(p["med"] * FPS) | 1, mode="nearest")
        lane("median", "median", "3 · minus rolling median (detection function)", s, "#ffb347", hline=p["th"])
        md = max(1, int(p["md"] * FPS))
        pk = find_peaks(s, height=p["th"], distance=md)[0]
        out["counts"].append(["peaks", len(pk)])
        cand = pk.copy()
        if p["adapt_on"] and len(pk):
            pk = find_peaks(s, height=max(p["th"], p["adapt"] * np.median(s[pk])), distance=md)[0]
        out["counts"].append(["relative", len(pk)])
        rej_adapt = np.setdiff1d(cand, pk)
        loud = _cached(("loud", sid, len(s)), lambda: DD.loud_db(sid, len(s)))
        keep = pk
        if p["loud_on"]:
            keep = pk[loud[pk] < p["loud"]]
        out["counts"].append(["tap filter", len(keep)])
        L.append(dict(id="peaks", step="peaks", name="4–6 · peaks: kept (tall) / removed by relative threshold (grey) / by tap filter (red)", kind="marks",
                      kept=(keep / FPS).tolist(), rejA=(rej_adapt / FPS).tolist(), rejB=(np.setdiff1d(pk, keep) / FPS).tolist()))
        lane("loud", "loud", "6 · sample-peak level above median (dB)", loud, "#ff6b6b", hline=p["loud"] if p["loud_on"] else None)
        chews = keep / FPS + DD.SHIFT
    elif kind == "rules":
        e = env(sid)
        Lf = gaussian_filter1d(e["L"], 1.5); n = len(Lf)
        Ls = gaussian_filter1d(e["L"], CR.SM); bg = median_filter(Ls, 101, mode="nearest"); dL = Ls - bg
        lane("env", "env", "1 · 30–250 Hz envelope (dB)", Lf, "#ffb347")
        lane("bg", "bg", "2 · smoothed − 1 s background (dB)", dL, "#7ee0ff", hline=1.0)
        pk = find_peaks(dL, height=1.0, distance=10)[0]
        pk = pk[(pk > 30) & (pk < n - 31)]
        fp = np.array([q - 6 + int(np.argmax(Lf[q - 6:q + 7])) for q in pk], int)
        dec = np.array([Lf[q] - Lf[q + 1:q + 1 + CR.DEC_W].min() for q in fp])
        width = np.empty(len(fp))
        for i, q in enumerate(fp):
            thr = Lf[q] - 6; a = q
            while a > 0 and Lf[a] > thr and q - a < 60: a -= 1
            b = q
            while b < n - 1 and Lf[b] > thr and b - q < 60: b += 1
            width[i] = (b - a) / 100
        loud = np.array([e["pk"][max(0, q - 8):q + 9].max() for q in fp]) - np.median(e["pk"])
        ok = np.ones(len(fp), bool)
        if p["long_on"]: ok &= width < p["long"]
        if p["tap_on"]: ok &= loud < p["tap"]
        s = np.minimum(dL[pk], np.clip(dec - p["dec_min"], 0, None))[ok]
        K = np.median(np.sort(s)[-max(1, len(s) // 4):]) if len(s) else 1.0
        t, r = fp[ok] / 100.0, s / max(K, 1e-6)
        out["counts"] += [["candidates", int(len(fp))], ["long/tap", int(ok.sum())]]
        L.append(dict(id="cand", step="cand", name="3–5 · candidates: height = r (evidence / typical); grey = rejected long / tap", kind="stems",
                      t=t.tolist(), r=np.round(r, 3).tolist(), rej=(fp[~ok] / 100.0).tolist(), hline=p["th"]))
        sel = CR.detect_dp(t, r, p["th"], p["lam"])
        out["counts"].append(["DP", int(len(sel))])
        chews = sel + CR.LAG
    else:
        ws = {k: p.get("w_" + k, 0.0) for k in ENS_SRC} if kind == "ensemble" else {"cnn": 1.0}
        S = {k: _cached(("score", k, sid), lambda k=k: np.load(ENS_SRC[k])[sid].astype(np.float32)) for k, w in ws.items() if w > 0}
        cols = ["#4ec3ff", "#c78bff", "#ffb347", "#7ee0ff", "#b8e986", "#f78fb3"]
        for i, (k, v) in enumerate(S.items()):
            lane("m_" + k, "members", f"1 · member {k} (w {ws[k]:g})", v, cols[i % len(cols)])
        if S:
            nn = min(len(v) for v in S.values())
            sc = sum(ws[k] * v[:nn].astype(np.float32) for k, v in S.items()) / sum(ws[k] for k in S)
        else:
            sc = np.zeros(1, np.float32)
        lane("avg", "avg", "2 · weighted average" if kind == "ensemble" else "2 · CNN score", sc, "#ffffff", hline=p["th"])
        pk = find_peaks(sc, height=p["th"], distance=int(p["md"] * FPS))[0]
        out["counts"] += [["peaks", int(len(pk))]]
        chews = pk / FPS
    out["is_default"] = all(p[k] == d[k] for k in d)
    out["recomputed_equals_stored"] = None
    ref = stored(kind, sid)
    if out["is_default"] and ref is not None:
        # with the defaults the stored predictions are used (identical for dsp / rules / ensemble; the CNN's saved
        # float16 scores move 1-4 tied peaks by 10-80 ms, so its recompute is close but not bit-exact)
        out["recomputed_equals_stored"] = bool(len(ref) == len(chews) and np.allclose(np.sort(chews), ref, atol=2e-3))
        chews = ref
    out["chews"] = np.round(np.sort(np.asarray(chews, float)), 4).tolist()
    return out


def stored(kind, sid):
    a, b = STORED[kind]
    if a:
        z = np.load(a)
        return np.sort(z[sid].astype(float)) if sid in z.files else None
    pth = b.format(sid=sid)
    return np.sort(np.load(pth).astype(float)) if os.path.exists(pth) else None


def check_defaults(sid, kinds=("dsp", "rules", "cnn", "ensemble")):
    res = {}
    for k in kinds:
        ref = stored(k, sid)
        res[k] = run(k, sid)["recomputed_equals_stored"]
    return res


if __name__ == "__main__":
    for sid in sys.argv[1:]:
        print(sid, check_defaults(sid), flush=True)

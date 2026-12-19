"""Where does the reviewer place chews relative to jaw-wave features? (gold windows only)

For every gold chew (and, for comparison, every key press and rule chew in the same windows) the
signed offset (event_time - chew_time) to the nearest event of each kind within +-0.4 s.
The feature with the smallest spread (IQR / MAD) is the one being marked.
Writes results/phase_analysis.csv and figures/phase_<sid>.png.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import features as FE


def events(sid):
    s = pd.read_csv(os.path.join(FE.OUT, sid, "signals.csv"))
    t = s.t.values; fps = 1 / np.median(np.diff(t))
    d = np.load(os.path.join(FE.OUT, sid, "landmarks.npz"))
    n = min(len(t), len(d["found"])); t = t[:n]
    pts = d["pts"][:n, :, :2].astype(float); pts[..., 0] *= float(d["width"]) / float(d["height"])
    I = FE.I
    b, a = butter(2, [0.7 / (fps / 2), 4.0 / (fps / 2)], "band")
    def bp(x): return filtfilt(b, a, np.nan_to_num(x))
    sig = {
        "jaw(rule)": np.nan_to_num(s.jaw.values[:n]),
        "chin_nasion": bp(np.linalg.norm(pts[:, I["chin"]] - pts[:, I["nasion"]], axis=1)),
        "jawOpen": bp(d["jaw_open"][:n]),
        "lip_gap_in": bp(np.linalg.norm(pts[:, I["lip_up_in"]] - pts[:, I["lip_lo_in"]], axis=1)),
        "mouth_width": bp(np.linalg.norm(pts[:, I["mouth_l"]] - pts[:, I["mouth_r"]], axis=1)),
    }
    ev = {}
    dist = int(0.25 * fps)
    for k, x in sig.items():
        pk, _ = find_peaks(x, distance=dist); tr, _ = find_peaks(-x, distance=dist)
        v = np.gradient(x)
        vp, _ = find_peaks(v, distance=dist); vn, _ = find_peaks(-v, distance=dist)
        ev[f"{k}: peak"] = t[pk]; ev[f"{k}: trough"] = t[tr]
        ev[f"{k}: max rise vel"] = t[vp]; ev[f"{k}: max fall vel"] = t[vn]
    return t, sig, ev


def offs(ref, evt, w=0.4):
    o = []
    for r in ref:
        j = np.argmin(np.abs(evt - r)) if len(evt) else None
        o.append(evt[j] - r if j is not None and abs(evt[j] - r) <= w else np.nan)
    return np.array(o)


rows = []
ann = FE.load_annotations()
for sid, lst in ann.items():
    meta = FE.session_meta(sid)
    t, sig, ev = events(sid)
    for a in lst:
        wins = a["windows"]
        refs = {"gold(" + a["by"] + ")": a["chews"][FE.in_windows(a["chews"], wins)],
                "key press": meta["keys"][FE.in_windows(meta["keys"], wins)],
                "rule chew t": FE.rule_chews(sid)[FE.in_windows(FE.rule_chews(sid), wins)]}
        for rn, rt in refs.items():
            for en, et in ev.items():
                o = offs(rt, et)
                ok = o[np.isfinite(o)]
                if len(ok) < 3:
                    continue
                rows.append(dict(sid=sid, by=a["by"], ref=rn, n=len(rt), event=en, found=len(ok),
                                 median_s=np.median(ok), iqr_s=np.subtract(*np.percentile(ok, [75, 25])),
                                 mad_s=1.4826 * np.median(np.abs(ok - np.median(ok)))))
        # figure
        lo, hi = wins[0]
        m = (t >= lo) & (t <= hi)
        fig, ax = plt.subplots(len(sig), 1, figsize=(15, 9), sharex=True)
        for i, (k, x) in enumerate(sig.items()):
            ax[i].plot(t[m], x[m], lw=1, color="0.3"); ax[i].set_ylabel(k, fontsize=8)
            for g in refs["gold(" + a["by"] + ")"]: ax[i].axvline(g, color="tab:green", lw=1.2)
            for k2 in refs["key press"]: ax[i].axvline(k2, color="tab:red", lw=0.8, ls="--")
            for r in refs["rule chew t"]: ax[i].axvline(r, color="tab:blue", lw=0.8, ls=":")
        ax[0].set_title(f"{sid} {a['by']} reviewed {lo:.1f}-{hi:.1f}s  green=reviewer chew, red dashed=key press, blue dotted=rule chew")
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", f"phase_{sid}_{a['by']}.png"), dpi=110); plt.close(fig)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "results", "phase_analysis.csv"), index=False, float_format="%.3f")
pd.set_option("display.width", 200)
for r, g in df.groupby("ref"):
    print("\n==", r); print(g.sort_values("mad_s").head(10)[["event", "found", "n", "median_s", "iqr_s", "mad_s"]].to_string(index=False))

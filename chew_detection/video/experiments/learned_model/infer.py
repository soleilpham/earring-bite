"""Run a saved learned model and write chews.csv-compatible files.

  python infer.py --model models/tcn_snap_ann.pt [--sessions P5_rice P6_beef] [--ens_rule]
Writes preds/<model>/<sid>_chews.csv with the chews.csv columns
  chew, frame, t (key-press convention, like detect_chews), open_t (jaw opening peak used for the
  reviewer time, or NaN), trough_t (next jaw trough), burst_t (= trough_t - 0.12), prominence (model
  score), rate_hz
plus t_reviewer (jaw peak + 50 ms, the annotation-app convention; t - phase where no peak) and score.
"""
import argparse, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np, pandas as pd, torch
from scipy.signal import find_peaks

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import features as FE, common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--sessions", nargs="*")
ap.add_argument("--ens_rule", action="store_true", help="average the heatmap with a rule-chew heatmap (0.5/0.5)")
ap.add_argument("--th", type=float, default=None)
ap.add_argument("--audio_fill", action="store_true",
                help="add the rule detector's audio_fill chews (outputs/<sid>/chews.csv source=audio_fill) "
                     "where the model has none within 0.3 s; marked source=audio_fill")
a = ap.parse_args()
torch.set_num_threads(3)
ck = torch.load(a.model, map_location="cpu", weights_only=False)
net = C.Net(ck["nin"], ck["ch"]); net.load_state_dict(ck["state"]); net.eval()
th = a.th if a.th is not None else ck.get("th_ens" if a.ens_rule else "th", ck["th"])
md = ck.get("md_ens" if a.ens_rule else "md", ck["md"])
name = os.path.basename(a.model)[:-3] + ("+rule_avg" if a.ens_rule else "") + ("+audio_fill" if a.audio_fill else "")
od = os.path.join(HERE, "preds", name); os.makedirs(od, exist_ok=True)
for sid in (a.sessions or FE.sids()):
    f = FE.get(sid, rule=ck["rule"], extra=ck["extra"])
    with torch.no_grad():
        sc = torch.sigmoid(net(torch.from_numpy(f["X"][None])))[0].numpy()
    if a.ens_rule:
        sc = 0.5 * sc + 0.5 * C.gauss_target(f["t"], FE.rule_chews(sid), 0.067)
    t, s = C.pick_peaks(sc, f["t"], th, md)
    rev, snapped = FE.to_reviewer(sid, t, ck["phase"])
    sig = pd.read_csv(os.path.join(FE.OUT, sid, "signals.csv"))
    jt = sig.t.values; tr, _ = find_peaks(-np.nan_to_num(sig.jaw.values), distance=6)
    trough = []
    for x in t:
        c = jt[tr][(jt[tr] >= x - 0.1) & (jt[tr] <= x + 0.35)]
        trough.append(c[0] if len(c) else np.nan)
    trough = np.array(trough)
    df = pd.DataFrame(dict(chew=np.arange(1, len(t) + 1), frame=np.searchsorted(f["t"], t), t=t,
                           open_t=np.where(snapped, rev - FE.PEAK_PLUS, np.nan), trough_t=trough,
                           burst_t=trough - 0.12, prominence=s,
                           rate_hz=np.r_[np.nan, 1 / np.diff(t)] if len(t) else [],
                           t_reviewer=rev, score=s))
    df["source"] = "video_model"
    if a.audio_fill:
        rc = os.path.join(FE.OUT, sid, "chews.csv")
        r = pd.read_csv(rc) if os.path.exists(rc) else pd.DataFrame()
        if "source" in r:
            r = r[r.source == "audio_fill"]
            r = r[np.array([not len(t) or np.min(np.abs(t - x)) > 0.3 for x in r.t.values], bool)].copy()
            r["t_reviewer"] = r.t - ck["phase"]; r["score"] = np.nan; r["source"] = "audio_fill"
            df = pd.concat([df, r[df.columns.intersection(r.columns)]], ignore_index=True).sort_values("t")
            df["chew"] = np.arange(1, len(df) + 1)
            df["rate_hz"] = np.r_[np.nan, 1 / np.diff(df.t.values)] if len(df) else []
    df.to_csv(os.path.join(od, f"{sid}_chews.csv"), index=False, float_format="%.4f")
    print(sid, len(df), "chews")

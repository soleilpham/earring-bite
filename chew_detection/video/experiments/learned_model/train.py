"""Train the learned video chew detector (dilated TCN over per-frame landmark features).

Targets: key presses (video time, inside the video/wav span, key repeats dropped) as a Gaussian
heatmap (sigma --sigma s). The model predicts in the KEY-PRESS convention (like chews.csv `t`).
With --use-annotations, inside each reviewed window of annotation_app/v2/annotations/<sid>/<WHO>.json
the key targets are REPLACED by the reviewer's chews shifted by the estimated phase
(key press - reviewer chew, ~+0.18 s) and weighted --gold_w; everything else in the window is a
negative.  Sessions with sync ambiguous / auto_unreliable are never trained on.

  python train.py --variant tcn --cv            # participant-held-out CV (LOPO), saves scores
  python train.py --variant tcn --final         # train on everything, save models/<variant>.pt
  python train.py --variant tcn_rule --rule ... # + rule-detector channels (stacking)
  python train.py --variant tcn_ann --use-annotations --final
"""
import argparse, json, os, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features as FE
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="tcn")
ap.add_argument("--rule", action="store_true")
ap.add_argument("--extra", default=None)
ap.add_argument("--use-annotations", dest="ann", action="store_true")
ap.add_argument("--gold_w", type=float, default=3.0)
ap.add_argument("--cv", action="store_true")
ap.add_argument("--final", action="store_true")
ap.add_argument("--folds", type=int, default=14)
ap.add_argument("--only_fold", default=None, help="comma list of participants to run as test (debug)")
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--crop", type=int, default=360)
ap.add_argument("--sigma", type=float, default=0.067)
ap.add_argument("--ch", type=int, default=64)
ap.add_argument("--lagcorr", action="store_true", help="shift each participant's keys by their lag vs the jaw trough")
ap.add_argument("--snap", action="store_true",
                help="snap key-press targets to the jaw opening peak (+50 ms, reviewer convention) + a global constant")
ap.add_argument("--cv_from", default=None, help="variant whose CV thresholds the final model uses")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=250)
args = ap.parse_args()

torch.set_num_threads(3)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)

T0 = time.time()
S = FE.sids()
META = {s: FE.session_meta(s) for s in S}
ANN = FE.load_annotations() if args.ann else {}
PHASE, NPH = FE.estimate_phase(FE.load_annotations(), META)
D = {}
for s in S:
    f = FE.get(s, rule=args.rule, extra=args.extra)
    m = META[s]
    t = f["t"]
    w = np.zeros(len(t), np.float32)
    trainable = m["offset"] is not None and m["sync"] not in FE.BAD_SYNC and len(m["keys"]) > 0
    if trainable:
        w[(t >= m["span"][0]) & (t <= m["span"][1])] = 1.0
    D[s] = dict(t=t, X=f["X"], keys=m["keys"], w=w, trainable=trainable, found=f["found"], names=f["names"])

if args.lagcorr:   # per-participant median (key - rule trough), re-centred on the global median
    import pandas as pd
    lag = {}
    for s in S:
        if not D[s]["trainable"]:
            continue
        tr = pd.read_csv(os.path.join(FE.BASE, s + ".csv")).trough_t.values
        pr = C.match_pairs(tr, D[s]["keys"], 0.3)
        lag.setdefault(FE.pid(s), []).extend([b - a for a, b in pr])
    lag = {p: float(np.median(v)) for p, v in lag.items()}
    g = float(np.median(list(lag.values())))
    print("per-participant key-trough lag:", {p: round(v, 3) for p, v in lag.items()}, "global", round(g, 3))
    for s in S:
        if D[s]["trainable"]:
            D[s]["keys"] = D[s]["keys"] - (lag[FE.pid(s)] - g)

if args.snap:   # consistent placement: every key target moved onto its jaw opening peak (+50 ms), then + const
    snapped = {}
    dd = []
    for s in S:
        if D[s]["trainable"]:
            r, m = FE.to_reviewer(s, D[s]["keys"], PHASE)
            snapped[s] = (r, m); dd += list((D[s]["keys"] - r)[m])
    CONST = float(np.median(dd))
    for s, (r, m) in snapped.items():
        D[s]["keys"] = np.where(m, r + CONST, D[s]["keys"])
    print(f"snap: {np.mean([m.mean() for r, m in snapped.values()]):.2f} of keys snapped, key - (peak+50ms) median {CONST:+.3f} s")
    PHASE = CONST      # key convention = reviewer convention + CONST for this model
for s in S:
    d = D[s]
    y = C.gauss_target(d["t"], d["keys"], args.sigma)
    for a in ANN.get(s, []):
        for (lo, hi) in a["windows"]:
            m = (d["t"] >= lo) & (d["t"] <= hi)
            g = a["chews"][(a["chews"] >= lo) & (a["chews"] <= hi)] + PHASE
            y[m] = C.gauss_target(d["t"], g, args.sigma)[m]
            d["w"][m] = args.gold_w
    d["y"] = y
NIN = D[S[0]]["X"].shape[1]
print(f"{len(S)} sessions, {NIN} features, phase(key - reviewer) = {PHASE:+.3f} s from {NPH} gold chews, "
      f"annotations used: {[(k, a['by'], a['windows']) for k, v in ANN.items() for a in v]}  [{time.time()-T0:.0f}s]", flush=True)
FOUND_COL = D[S[0]]["names"].index("found")


def batch(rids):
    lens = np.array([len(D[r]["t"]) for r in rids], float)
    xb, yb, wb = [], [], []
    while len(xb) < args.bs:
        r = rids[rng.choice(len(rids), p=lens / lens.sum())]
        d = D[r]; T = len(d["t"])
        a = int(rng.integers(0, max(1, T - args.crop)))
        w = d["w"][a:a + args.crop]
        if w.sum() < 30 or len(w) < args.crop:
            continue
        X = d["X"][a:a + args.crop].copy()
        # augmentation: amplitude jitter, channel dropout, simulated face loss
        X[:, :FOUND_COL] *= rng.uniform(0.7, 1.3)
        X[:, :FOUND_COL] *= (rng.random(FOUND_COL) > 0.1)
        if rng.random() < 0.3:
            L = int(rng.integers(10, 90)); b = int(rng.integers(0, max(1, len(X) - L)))
            X[b:b + L, :FOUND_COL + 1] = 0
        xb.append(X); yb.append(d["y"][a:a + args.crop]); wb.append(w)
    f = lambda z: torch.from_numpy(np.stack(z).astype(np.float32)).to(dev)
    return f(xb), f(yb), f(wb)


@torch.no_grad()
def predict(model, s):
    model.eval()
    x = torch.from_numpy(D[s]["X"][None]).to(dev)
    return torch.sigmoid(model(x))[0].float().cpu().numpy()


def score_sessions(preds, sessions, ref="keys"):
    tp = nd = nl = 0
    for s in sessions:
        m = META[s]; lo, hi = m["span"]
        p = preds[s]; p = p[(p >= lo) & (p <= hi)]
        tp += C.match(p, m[ref]); nd += len(p); nl += len(m[ref])
    return C.prf(tp, nd, nl)


def tune(scores, sessions):
    best = (-1, None)
    for md in (0.25, 0.3, 0.35):
        for th in np.arange(0.1, 0.71, 0.05):
            pr = {s: C.pick_peaks(scores[s], D[s]["t"], th, md)[0] for s in sessions}
            f1 = score_sessions(pr, sessions)[2]
            if f1 > best[0]:
                best = (f1, (float(th), md))
    return best


def fit(train_s, val_s, tag):
    model = C.Net(NIN, args.ch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.steps, pct_start=0.1)
    best = (-1, None, None)
    for step in range(1, args.steps + 1):
        model.train()
        xb, yb, wb = batch(train_s)
        lo = model(xb)
        l = F.binary_cross_entropy_with_logits(lo, yb, weight=wb * (1 + 2 * yb), reduction="sum") / wb.sum()
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if val_s and (step % args.eval_every == 0 or step == args.steps):
            sc = {s: predict(model, s) for s in val_s}
            f1, par = tune(sc, val_s)
            if f1 > best[0]:
                best = (f1, par, {k: v.detach().clone() for k, v in model.state_dict().items()})
            print(f"  {tag} step {step} loss {l.item():.4f} valF1 {f1:.3f} {par} [{time.time()-T0:.0f}s]", flush=True)
    if val_s:
        model.load_state_dict(best[2])
    return model, best[0], best[1]


RES = os.path.join(HERE, "results", args.variant)
os.makedirs(RES, exist_ok=True)
pids = sorted({FE.pid(s) for s in S}, key=lambda p: int(p[1:]))
trainable = [s for s in S if D[s]["trainable"]]

if args.cv:
    folds = [[p] for p in pids] if args.folds == 14 else [pids[i::args.folds] for i in range(args.folds)]
    if args.only_fold:
        folds = [args.only_fold.split(",")]
    scores, info = {}, []
    for fi, test in enumerate(folds):
        # validation (early stop + peak threshold): 2 training participants with a well-tracked face
        good = [p for p in pids if p not in test and np.mean([D[s]["found"].mean() for s in S if FE.pid(s) == p]) > 0.9]
        val = [good[(2 * fi) % len(good)], good[(2 * fi + 1) % len(good)]]
        tr_s = [s for s in trainable if FE.pid(s) not in test + val]
        va_s = [s for s in trainable if FE.pid(s) in val]
        t1 = time.time()
        model, vf1, (th, md) = fit(tr_s, va_s, f"fold{fi} test={test} val={val}")
        for s in S:
            if FE.pid(s) in test:
                scores[s] = predict(model, s)
        torch.save(dict(state=model.state_dict(), nin=NIN, ch=args.ch, th=th, md=md, names=D[S[0]]["names"],
                        rule=args.rule, extra=args.extra, phase=PHASE, test=test),
                   os.path.join(RES, f"fold_{'_'.join(test)}.pt"))
        te = [s for s in trainable if FE.pid(s) in test]
        pr = {s: C.pick_peaks(scores[s], D[s]["t"], th, md)[0] for s in te}
        P, R, F1 = score_sessions(pr, te)
        info.append(dict(test=test, val=val, th=th, md=md, val_f1=vf1, test_f1=F1, sec=time.time() - t1))
        print(f"fold {fi} {test}: th {th:.2f} md {md} val {vf1:.3f} TEST P {P:.3f} R {R:.3f} F1 {F1:.3f} "
              f"({time.time()-t1:.0f}s)", flush=True)
    np.savez_compressed(os.path.join(RES, "cv_scores.npz"), **scores)
    json.dump(dict(args=vars(args), phase=PHASE, folds=info), open(os.path.join(RES, "cv_info.json"), "w"), indent=1)

if args.final:
    t1 = time.time()
    ci = os.path.join(HERE, "results", args.cv_from or args.variant, "cv_info.json")
    model, _, _ = fit(trainable, [], "final")
    if os.path.exists(ci):   # peak threshold / min distance: median over the CV folds
        fo = json.load(open(ci))["folds"]
        th, md = float(np.median([f["th"] for f in fo])), float(np.median([f["md"] for f in fo]))
    else:
        th, md = 0.35, 0.3
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    ej = os.path.join(HERE, "results", "ens_thresholds.json")
    ens = json.load(open(ej)).get(args.cv_from or args.variant) if os.path.exists(ej) else None
    torch.save(dict(state=model.state_dict(), nin=NIN, ch=args.ch, th=th, md=md,
                    th_ens=ens[0] if ens else th, md_ens=ens[1] if ens else md, names=D[S[0]]["names"],
                    rule=args.rule, extra=args.extra, phase=PHASE,
                    annotations=[(k, a["by"], a["windows"]) for k, v in ANN.items() for a in v]),
               os.path.join(HERE, "models", f"{args.variant}.pt"))
    print(f"final model saved: models/{args.variant}.pt  th {th:.2f} md {md}  train time {time.time()-t1:.0f}s "
          f"(total incl. data {time.time()-T0:.0f}s)")

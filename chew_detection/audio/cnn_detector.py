"""Deep-learning chew detector: 2-D conv front-end over log-mel + dilated 1-D TCN -> per-frame heatmap.

Scored participant-disjoint (LOSO-style).  Fold scheme: --folds 14 (true LOSO) or 7 (pairs of
participants held out).  Inside every fold one *training* participant is held out as validation
for early stopping and for choosing the peak threshold / min_dist -- the test participants are
never touched until final scoring.

Usage:
  python cnn_detector.py --variant aug --aug 1 --folds 7
  python cnn_detector.py --variant noaug --aug 0 --folds 7
  python cnn_detector.py --variant aug_dsp --aug 1 --dsp 1 --folds 7
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import common as C


ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="aug")
ap.add_argument("--aug", type=int, default=1)
ap.add_argument("--dsp", type=int, default=0)
ap.add_argument("--folds", type=int, default=7)
ap.add_argument("--steps", type=int, default=1800)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--crop", type=int, default=600)    # frames (6 s)
ap.add_argument("--sigma", type=float, default=3.0)  # frames
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--front", default="1d")   # 1d: mel bins as channels (fast); 2d: conv over freq
args = ap.parse_args()
torch.set_num_threads(args.threads)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)

DSP_KEYS = ["b30_150_agc", "b60_250_agc", "b100_400_agc", "b250_1k_agc", "b1k_3k_agc",
            "b2k_4k_agc", "b3k_8k_agc", "b30_8k_agc", "mel_flux", "mel_whitened_sum",
            "mel_whitened_low", "mel_whitened_high"]

# ----------------------------------------------------------------------------- data
recs = C.recordings()
D = {}
for rid, pid in recs:
    M = C.logmel(rid).astype(np.float32)
    med = np.median(M, 0, keepdims=True)
    q1, q3 = np.percentile(M, [25, 75], axis=0, keepdims=True)
    _, lab = C.load_labels_dur(rid)
    T = len(M)
    y = np.zeros(T, np.float32)
    fr = C.labels_to_frames(lab, T)
    k = np.arange(-int(4 * args.sigma), int(4 * args.sigma) + 1)
    g = np.exp(-0.5 * (k / args.sigma) ** 2)
    for f in fr:
        lo, hi = max(0, f + k[0]), min(T, f + k[-1] + 1)
        y[lo:hi] = np.maximum(y[lo:hi], g[lo - f - k[0]:hi - f - k[0]])
    extra = None
    if args.dsp:
        d = np.load(os.path.join(C.FEATS, f"{rid}_dsp.npz"))
        X = np.stack([d[k_][:T] for k_ in DSP_KEYS], 1).astype(np.float32)
        extra = C.robust_norm(X).clip(-10, 10)
    D[rid] = dict(M=M, med=med, iqr=(q3 - q1 + 1e-6), y=y, pid=pid, lab=lab, extra=extra)
pids = sorted({p for _, p in recs}, key=lambda s: int(s[1:]))
print(f"loaded {len(D)} recordings, device {dev}", flush=True)


def make_input(rid, a=None, b=None, aug=False):
    d = D[rid]
    M = d["M"][a:b].copy()
    if aug:
        # random broadband gain + spectral tilt (amplification before log)
        M += rng.uniform(-0.6, 0.6) + rng.uniform(-0.3, 0.3) * np.linspace(-1, 1, 64)[None]
        # mix noise: stationary coloured noise or a crop of non-chew audio from another recording
        if rng.random() < 0.5:
            level = d["med"][0] + rng.uniform(-1.0, 0.5)
            if rng.random() < 0.5:
                noise = level[None] + 0.2 * rng.standard_normal(M.shape)
            else:
                r2 = rids_train[rng.integers(len(rids_train))]
                M2 = D[r2]["M"]; s = rng.integers(0, max(1, len(M2) - len(M)))
                seg = M2[s:s + len(M)]
                if len(seg) < len(M):
                    seg = np.pad(seg, ((0, len(M) - len(seg)), (0, 0)), mode="edge")
                noise = seg - D[r2]["med"] + level[None] - 0.0
            M = np.logaddexp(M * np.log(10), noise * np.log(10)) / np.log(10)
    X = ((M - d["med"]) / d["iqr"]).clip(-10, 10)
    if aug:  # SpecAugment masks
        for _ in range(2):
            w = rng.integers(0, 9); f0 = rng.integers(0, 64 - w); X[:, f0:f0 + w] = 0
        for _ in range(2):
            w = rng.integers(0, 30); t0 = rng.integers(0, max(1, len(X) - w)); X[t0:t0 + w] = 0
    if args.dsp:
        X = np.concatenate([X, d["extra"][a:b]], 1)
    return X.astype(np.float32)


# ----------------------------------------------------------------------------- model
class TCNBlock(nn.Module):
    def __init__(s, c, dil, p=0.1):
        super().__init__()
        s.c1 = nn.Conv1d(c, c, 3, padding=dil, dilation=dil); s.n1 = nn.BatchNorm1d(c)
        s.c2 = nn.Conv1d(c, c, 1); s.n2 = nn.BatchNorm1d(c); s.dp = nn.Dropout(p)
    def forward(s, x):
        h = F.gelu(s.n1(s.c1(x)))
        h = s.n2(s.c2(s.dp(h)))
        return F.gelu(x + h)


class Net(nn.Module):
    def __init__(s, n_extra=0, ch=64):
        super().__init__()
        def cb(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(),
                                 nn.MaxPool2d((1, 2)))
        if args.front == "2d":
            s.front = nn.Sequential(cb(1, 16), cb(16, 32), cb(32, 32))   # 64 -> 8 mel bins
            s.proj = nn.Conv1d(32 * 8 + n_extra, ch, 1)
        else:
            s.front = nn.Sequential(nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.GELU())
            s.proj = nn.Conv1d(96 + n_extra, ch, 1)
        dils = [1, 2, 4, 8, 16, 32, 64]  # RF ~ +-1.3 s (2.6 s window)
        s.tcn = nn.Sequential(*[TCNBlock(ch, d) for d in dils])
        s.head = nn.Conv1d(ch, 1, 1)
        s.n_extra = n_extra
    def forward(s, x):  # x (B,T,F)
        mel, ex = x[..., :64], x[..., 64:]
        if args.front == "2d":
            h = s.front(mel.unsqueeze(1))                 # B,32,T,8
            B, Cc, T, Fq = h.shape
            h = h.permute(0, 1, 3, 2).reshape(B, Cc * Fq, T)
        else:
            h = s.front(mel.transpose(1, 2))
        if s.n_extra:
            h = torch.cat([h, ex.transpose(1, 2)], 1)
        return s.head(s.tcn(F.gelu(s.proj(h)))).squeeze(1)


@torch.no_grad()
def predict(model, rid):
    model.eval()
    X = torch.from_numpy(make_input(rid)).to(dev)[None]
    return torch.sigmoid(model(X))[0].float().cpu().numpy()


def tune(scores, rids):
    best = (-1, None)
    for md in (0.25, 0.3, 0.35, 0.4):
        for th in np.arange(0.1, 0.81, 0.05):
            r = C.evaluate({rid: C.pick_peaks(scores[rid], th, md) for rid in rids})
            if r["f1"] > best[0]:
                best = (r["f1"], (float(th), md))
    return best


# ----------------------------------------------------------------------------- folds
if args.folds == 14:
    folds = [[p] for p in pids]
else:
    folds = [pids[i::args.folds] for i in range(args.folds)]
all_preds, all_scores, fold_info, t0 = {}, {}, [], time.time()
for fi, test in enumerate(folds):
    rest = [p for p in pids if p not in test]
    val = [rest[fi % len(rest)]]
    tr = [p for p in rest if p not in val]
    rids_train = [r for r, p in recs if p in tr]
    rids_val = [r for r, p in recs if p in val]
    rids_test = [r for r, p in recs if p in test]
    lens = np.array([len(D[r]["y"]) for r in rids_train], float)
    model = Net(n_extra=len(DSP_KEYS) if args.dsp else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.steps, pct_start=0.1)
    best_f1, best_state, best_par = -1, None, None
    for step in range(1, args.steps + 1):
        model.train()
        xb, yb = [], []
        for ri in rng.choice(len(rids_train), args.bs, p=lens / lens.sum()):
            r = rids_train[ri]; T = len(D[r]["y"])
            a = rng.integers(0, T - args.crop)
            xb.append(make_input(r, a, a + args.crop, aug=bool(args.aug)))
            yb.append(D[r]["y"][a:a + args.crop])
        xb = torch.from_numpy(np.stack(xb)).to(dev); yb = torch.from_numpy(np.stack(yb)).to(dev)
        logit = model(xb)
        loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=torch.tensor(3.0, device=dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            sc = {r: predict(model, r) for r in rids_val}
            f1, par = tune(sc, rids_val)
            if f1 > best_f1:
                best_f1, best_par = f1, par
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  fold {fi} test={test} val={val} step {step} loss {loss.item():.4f} "
                  f"valF1 {f1:.3f} {par}  [{time.time()-t0:.0f}s]", flush=True)
    model.load_state_dict(best_state)
    th, md = best_par
    fold_scores = {r: predict(model, r) for r in rids_test}
    all_scores.update(fold_scores)
    fold_preds = {r: C.pick_peaks(fold_scores[r], th, md) for r in rids_test}
    all_preds.update(fold_preds)
    r = C.evaluate(fold_preds, name=f"fold{fi} {'+'.join(test)}")
    fold_info.append(dict(test=test, val=val, th=th, min_dist=md, val_f1=best_f1, test_f1=r["f1"]))
    print(C.fmt(r), f"  [{time.time()-t0:.0f}s]", flush=True)

res = C.evaluate(all_preds, verbose=True, name=f"cnn_{args.variant}")
res["folds"] = fold_info
res["config"] = vars(args) | dict(fold_scheme=f"{args.folds} participant-disjoint folds", minutes=(time.time() - t0) / 60)
os.makedirs(C.OUT, exist_ok=True)
np.savez(os.path.join(C.OUT, f"cnn_preds_{args.variant}.npz"), **all_preds)
np.savez_compressed(os.path.join(C.OUT, f"cnn_scores_{args.variant}.npz"), **{k: v.astype(np.float16) for k, v in all_scores.items()})
p = os.path.join(C.OUT, "cnn_results.json")
allr = json.load(open(p)) if os.path.exists(p) else {}
allr[args.variant] = res
json.dump(allr, open(p, "w"), indent=1)
print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)

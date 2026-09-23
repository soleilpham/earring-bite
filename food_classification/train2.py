"""LOSO train/eval on the rebuilt data2/model2 stack. Replaces train.py.

WHAT THIS FIXES relative to train.py (numbers refer to AUDIT.md):

  (1)  THE TIMING-ONLY CONTROL IS NOT OPTIONAL. Every run fits a 2-feature
       logistic regression (elapsed seconds + food ordinal, zero physiology) on
       the SAME folds and reports the margin. A model that cannot beat "how far
       into the session is this" has not demonstrated a food signal, and this
       repo has been fooled by that confound before.
  (9)/(28) BLOCK-LEVEL METRICS. ~20 tiles from one block share participant,
       food, session, earring and placement. Tile-level macro-F1 treats them as
       20 independent samples. Every result now reports BOTH, and the
       block-level number is the honest one.
  (10) FOLD SIZES ARE REPORTED. Tiles per participant range 144..528 (3.67x),
       so a per-fold mean weights a small fold like a large one. Per-fold n is
       printed and stored, and a sample-weighted mean is reported alongside.
  (14)/(22) LEDGER KEY COMPLETENESS. batch_size, dropout, jepa_lr, readout,
       normalize, seg_ms_list, tile_stride and use_dt all change results and
       are all in the key and in report()'s filter.
  (15) HEAD PARITY. Pretrained and from-scratch runs use the SAME
       `SeqClassifier` head, so the comparison isolates initialization.
  (27) A fixed epoch budget is still used (no val split at this sample size),
       but the loss curve is stored so a diverged fold is visible.
  (30) The burst table is walked ONCE.

Usage:
  python3 chewgram_2dcnn/train2.py --mode baseline   --target group --n-chews 14
  python3 chewgram_2dcnn/train2.py --mode multiscale --target group --n-chews 14
  python3 chewgram_2dcnn/train2.py --mode jepa       --target group --n-chews 14
  python3 chewgram_2dcnn/train2.py --mode features   --target group --n-chews 14
  python3 chewgram_2dcnn/train2.py --mode baseline   --target group --report
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from fp import config as C
from fp import evaluate
from fp import ledger as L
from fp import session
from fp.chewgram import DEVICE

import data2 as D
import encoders as _E
import model2 as M

LEDGER_NAME = "chewgram_2dcnn_v2"


import context as CTX
import imageops as IMG
import pairing as PAIR
import presig as PRE


def get_blocks(dataset: str = "v1"):
    """The block source. `v1` is session_dataset.txt via the cached Blocks;
    `v2` is session_dataset_v2, the L/R time-aligned re-processing.

    BlocksV2 is a deliberate same-interface adapter -- data2 touches only
    channels/chews/device/food/n/participant/t_start, and it has all seven -- so
    this is a swap of the source, not a second pipeline. Everything downstream
    (tiling, views, normalisation, the model, the ledger) is untouched, which is
    the only way the two datasets produce comparable numbers.
    """
    if dataset == "v2":
        from data_v2_loader import BlocksV2      # _HERE is on sys.path already
        return BlocksV2()
    if not os.path.isfile(session.cache_path()):
        if not os.path.isfile(session.session_path()):
            raise SystemExit(f"[cg2d-v2] no {session.SESSION_FILE} at {session.session_path()}")
        print("[cg2d-v2] building block cache once...", flush=True)
        session.build_cache()
    return session.Blocks()


_2D_FRONTS = ("2d_fusion", "cwt", "mtf", "rp",
              # 2026-08-26: the time-frequency fronts and the two-geometry
              # fusion. Listed here because `_front_opts` gates on this tuple,
              # and a front absent from it silently receives NO options --
              # which for `spec` would mean ignoring --spec-kinds entirely.
              "stft", "mel", "spec", "multigeom")


def _front_opts(args, mix_state=None):
    """Constructor options for the 2-D fronts; empty for every other front.

    Kept empty for `cnn`/`minirocket`/`scattering`/`gaf` so their signatures --
    and therefore their behaviour and their existing ledger rows -- are
    untouched by these additions.
    """
    if args.front not in _2D_FRONTS:
        return None
    opts = {"cbam": args.cbam, "backbone": args.backbone, "mix": mix_state}
    # getattr, not attribute access: _front_opts is called with hand-built
    # namespaces by test_2d_fronts.py and by the stage validators, and making
    # every such caller learn about each new flag is how a helper turns into a
    # tripwire. test_2d_fronts.py broke on exactly that.
    if getattr(args, "rep_upsample", 0):
        opts["upsample"] = args.rep_upsample
    if args.front in ("cwt", "spec", "multigeom"):
        opts["n_scales"] = args.cwt_scales
    if args.front in ("2d_fusion", "multigeom") and args.reps:
        opts["reps"] = tuple(args.reps)
    if args.front in ("stft", "mel", "spec", "multigeom"):
        opts["spec_kinds"] = tuple(getattr(args, "spec_kinds", ("stft",)))
        opts["n_fft"] = getattr(args, "n_fft", 32)
        opts["n_bands"] = getattr(args, "n_bands", 16)
    # The image stage. Passed only when non-default, for the same reason
    # `unit_key` gates its extras: `_pipeline` returns None for the default
    # triple, so the module built is bit-identical to the pre-2026-08-26 one.
    if getattr(args, "image_ops", ""):
        opts["image_ops"] = args.image_ops
    if getattr(args, "image_combine", "concat") != "concat":
        opts["image_combine"] = args.image_combine
    if getattr(args, "image_size", 0):
        opts["image_size"] = args.image_size
    return opts


def effective_reps(args):
    """The representation tuple a 2d_fusion run actually stacks; None otherwise.
    Recorded in the ledger so `--reps gaf mtf` cannot be confused with all three."""
    if args.front != "2d_fusion":
        return None
    return tuple(args.reps) if args.reps else ("gaf", "mtf", "rp")


def _class_weight(y, n):
    c = np.bincount(y, minlength=n).astype(np.float64)
    return (len(y) / (n * np.maximum(c, 1))).astype(np.float32)


def _fit_timing_control(Xt, y, tr, te, n_classes, rec=None, rule="mean"):
    """Zero-physiology baseline, scored AT THE SAME LEVEL AS THE MODEL.

    `Xt` is one row per BLOCK (block duration, chew rate, inter-chew intervals),
    so the raw score is block-level. `rec` (the recording id of each block)
    pools those predictions into recordings the same way `level_metrics` pools
    the model's, and the RECORDING-level figure is what is returned.

    This matters more than it looks. The model's headline is recording-level;
    comparing it against a block-level control subtracts a number computed on
    1392 units from one computed on 120, and the difference is not a margin,
    it is two different experiments. A control must move with every change to
    the level definition, or the margin silently stops meaning anything.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if tr.sum() == 0 or te.sum() == 0 or len(np.unique(y[tr])) < 2:
        return None
    sc = StandardScaler().fit(Xt[tr])
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xt[tr]), y[tr])
    prob = m.predict_proba(sc.transform(Xt[te]))
    # LogisticRegression drops classes absent from the training split, so its
    # columns are m.classes_, not 0..n-1. Scatter them back or the argmax
    # indexes the wrong class the moment a fold is missing a food.
    full = np.zeros((prob.shape[0], n_classes), dtype=np.float64)
    full[:, m.classes_.astype(int)] = prob
    if rec is None:
        return evaluate.classification_metrics(
            y[te], full.argmax(axis=1), n_classes)["macro_f1"]
    ur, lr = _pool_logits(full, rec[te], rule)
    yr = _first_label(y[te], rec[te], ur)
    return evaluate.classification_metrics(yr, lr.argmax(axis=1), n_classes)["macro_f1"]


def timing_control(Xt, y, part, n_classes, rec=None, rule="mean"):
    """LOSO macro-F1 of the zero-physiology baseline on these exact folds,
    pooled to RECORDING level when `rec` is given -- see _fit_timing_control."""
    out = {}
    for h in sorted(set(part.tolist())):
        tr, te = part != h, part == h
        f1 = _fit_timing_control(Xt, y, tr, te, n_classes, rec, rule)
        if f1 is not None:
            out[h] = f1
    return out


def kfold_timing_control(Xt, y, fold_masks, n_classes):
    """Same control, computed on the block-grouped-not-LOSO folds instead."""
    out = {}
    for fi, te in enumerate(fold_masks):
        f1 = _fit_timing_control(Xt, y, ~te, te, n_classes)
        if f1 is not None:
            out[f"kfold{fi}"] = f1
    return out


def _val_count(r) -> int:
    """Configured validation-participant COUNT for a record.

    Records written before 2026-08-14 stored the participant LIST under
    `val_participants`, because the per-fold result dict and the config dict
    shared that key and the result dict won. The key hash always used the int,
    so no two configurations were ever confused -- but a filter comparing the
    stored value to an int would silently match nothing. Read both shapes.
    """
    v = r.get("val_participants", 0)
    return len(v) if isinstance(v, list) else int(v or 0)


def _assert_loso(samples, tr, te, held):
    tp = {samples[i]["participant"] for i in np.where(tr)[0]}
    ep = {samples[i]["participant"] for i in np.where(te)[0]}
    assert ep == {held}, f"test contains {ep}, expected {held}"
    assert held not in tp, f"{held} leaked into train"
    _assert_block_disjoint(samples, tr, te)


def _assert_block_disjoint(samples, tr, te):
    tb = {samples[i]["block"] for i in np.where(tr)[0]}
    eb = {samples[i]["block"] for i in np.where(te)[0]}
    assert not (tb & eb), "a block appears in both splits"


def _fit(net, y, args, n_classes, fwd, params=None, dom_y=None, val_fn=None,
         valid=None, y_chew=None):
    """`val_fn()` -> validation macro-F1, evaluated once per epoch.

    When given, the FULL epoch budget is still run and the best-scoring
    checkpoint is restored at the end (rather than breaking out early),
    unless --early-stop-patience is set. Two reasons: OneCycleLR's schedule is
    defined over `max_epochs`, so breaking early leaves the model at a
    mid-cycle learning rate it was never meant to finish on; and running to the
    end yields the whole validation curve, which is what answers "how many
    epochs should this be" instead of assuming it.

    `dom_y` (participant index per training row) switches on the DANN
    objective: `fwd(b)` must then return (class_logits, domain_logits) and the
    loss becomes task + domain. The gradient-reversal strength is ramped with
    the standard DANN schedule rather than held at full strength, which is
    otherwise unstable early on -- the adversary wins before the encoder has
    learned anything worth protecting.
    """
    ps = params if params is not None else [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=args.lr, weight_decay=1e-4)
    # PER-CHEW MODE. `valid` (N_blocks, T) switches the objective from one
    # cross-entropy per block to one per CHEW: fwd(b) returns (B, T, C), the
    # padded chews are dropped, and each block's label is broadcast across the
    # chews it actually contains. The class weight is then computed on the
    # per-chew frequencies, not the per-block ones -- blocks are not equal in
    # length, so weighting by block count would under-weight the classes whose
    # bursts happen to run long.
    V = torch.from_numpy(np.asarray(valid, dtype=bool)) if valid is not None else None
    w = torch.tensor(_class_weight(y_chew if y_chew is not None else y, n_classes),
                     dtype=torch.float32, device=args.device_torch)
    lf = nn.CrossEntropyLoss(weight=w)
    Y = torch.from_numpy(y.astype(np.int64))
    DY = torch.from_numpy(dom_y.astype(np.int64)) if dom_y is not None else None
    dom_lf = nn.CrossEntropyLoss() if dom_y is not None else None
    steps = max(1, -(-len(Y) // args.batch_size))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, steps_per_epoch=steps,
                                              epochs=args.max_epochs,
                                              pct_start=getattr(args, "warmup", 0.3))
    curve, val_curve = [], []
    best_v, best_ep, best_state, bad = -float("inf"), 0, None, 0
    total = max(1, steps * args.max_epochs - 1)
    step_i = 0
    net.train()
    # FREEZE-THEN-UNFREEZE. Hold the pretrained encoder fixed while the randomly
    # initialised head finds its footing, then release it. Unfreezing on the
    # boundary rather than per-step so the epoch a run switches at is exactly the
    # number recorded in the ledger.
    _fe = getattr(args, "freeze_epochs", 0)
    if _fe:
        net.encoder.requires_grad_(False)
        net.encoder.eval()
    for _epoch_i in range(args.max_epochs):
        if _fe and _epoch_i == _fe:
            net.encoder.requires_grad_(True)
            net.encoder.train()
            print(f"[cg2d-v2] unfroze the encoder at epoch {_fe}", flush=True)
        perm = torch.randperm(len(Y)); ep = []
        for s in range(0, len(perm), args.batch_size):
            b = perm[s:s + args.batch_size]
            opt.zero_grad()
            if DY is None:
                logits = fwd(b)
                yb = Y[b].to(args.device_torch)
                if V is not None and logits.dim() == 3:
                    vb = V[b].to(logits.device)
                    if not bool(vb.any()):
                        continue          # an all-padded batch has no loss
                    yb = yb.unsqueeze(1).expand(-1, logits.shape[1])[vb]
                    logits = logits[vb]
                # Mixup/CutMix mixed the INPUT inside the front-end; the label
                # side of that mix has to happen here, or the model is trained
                # against targets its input no longer matches. The front writes
                # (perm, lam) on every forward and clears them when it does not
                # mix, so `lam is None` is the honest "no mixing happened".
                ms = getattr(net, "mix_state", None)
                if ms is not None and ms.lam is not None:
                    loss = (ms.lam * lf(logits, yb)
                            + (1.0 - ms.lam) * lf(logits, yb[ms.perm]))
                else:
                    loss = lf(logits, yb)
            else:
                # Set lambda BEFORE the forward pass -- the GRL reads it during
                # forward and stashes it on the autograd context.
                p = step_i / total
                net.grl_lambda = (args.grl_lambda * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)
                                  if args.grl_schedule else args.grl_lambda)
                logits, dom_logits = fwd(b)
                loss = (lf(logits, Y[b].to(args.device_torch))
                        + dom_lf(dom_logits, DY[b].to(args.device_torch)))
            loss.backward()
            nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step(); sch.step(); ep.append(float(loss.detach()))
            step_i += 1
        curve.append(round(float(np.mean(ep)), 4))
        if val_fn is not None:
            v = float(val_fn())
            val_curve.append(round(v, 4))
            if v > best_v + 1e-9:
                best_v, best_ep = v, len(curve)
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if args.early_stop_patience and bad >= args.early_stop_patience:
                    break
            net.train()          # val_fn switched the module to eval()
            # ...which also un-did the freeze's eval() on the encoder. Without
            # this the "frozen" encoder's BatchNorm running stats resume
            # updating after the first validation pass -- audit finding 18,
            # rediscovered one layer up.
            if _fe and _epoch_i < _fe:
                net.encoder.eval()
            elif isinstance(net.encoder, M.LateFusionSeqEncoder) and \
                    getattr(net.encoder, "_primary_frozen", False):
                net.encoder.branches[0].eval()
    if best_state is not None:
        net.load_state_dict(best_state)
    return curve, val_curve, best_ep


def _make_val_fn(net, f_va, va_mask, y=None, samples=None, n_classes=None, bs=64,
                 vote_rule="mean"):
    """Per-epoch validation scorer, or None when no validation split exists.

    Scores BLOCK-level macro-F1, not tile-level: block-level is the metric this
    package treats as honest, and selecting a checkpoint on tile-level would
    optimise for the ~20x-inflated view the audit exists to correct.

    `vote_rule` IS A PARAMETER, not a reach for the enclosing `args`. It was
    written as `args.vote_rule`, which this function has never had in scope --
    a straight NameError that nothing caught because --val-participants
    defaults to 0, so the validation path only executes when early stopping is
    requested, and nothing had requested it until the stage-8 grid did. Both
    T1/earlystop configurations died on it after 20 epochs of pretraining.
    """
    if f_va is None:
        return None
    n = int(va_mask.sum())
    yv_block = y[va_mask]
    va_samples = [s for s, k in zip(samples, va_mask) if k]

    def _score():
        lg3 = _logits(net, n, bs, f_va)
        vv = np.array([[k < s["n_chews"] for k in range(lg3.shape[1])]
                       for s in va_samples], dtype=bool)
        rows, cols, bid, rid, _p = D.tile_frame(va_samples, vv)
        lg = lg3[rows, cols]
        yv = np.repeat(yv_block, vv.sum(axis=1))
        # RECORDING level, not block level. Recordings are the independent unit
        # under the revised hierarchy, so selecting a checkpoint on block-level
        # macro-F1 would optimise against a metric with ~11x-inflated n -- the
        # same mistake the old tile-level selection made one level down.
        _t, _b, rec = level_metrics(yv, lg, bid, rid, n_classes, vote_rule)
        return rec["macro_f1"]

    return _score


def _pool_logits(logits: np.ndarray, gids: np.ndarray, rule: str = "mean"):
    """Alias for `data2.pool_logits` -- ONE implementation of the four vote
    rules, shared with `data2.block_pool`.

    It was a second copy until 2026-08-26, and the two disagreed on `trimmed`
    for groups of 2-5 items. See `data2.pool_logits` for what differed and why
    that convention won.
    """
    return D.pool_logits(logits, gids, rule)


def _first_label(y: np.ndarray, gids: np.ndarray, uniq: np.ndarray) -> np.ndarray:
    """The label of each group. Every member of a block, and every block of a
    recording, carries the same label by construction, so the first is the
    label -- asserted rather than assumed."""
    out = np.empty(len(uniq), dtype=np.int64)
    for i, g in enumerate(uniq):
        lab = y[gids == g]
        if lab.size and not bool((lab == lab[0]).all()):
            raise AssertionError(f"group {g} mixes labels {set(lab.tolist())}; "
                                 "a block or recording must be single-label")
        out[i] = lab[0]
    return out


def level_metrics(y_chew, lg_chew, bid, rid, n_classes, rule="mean"):
    """The three levels this package reports, in nesting order.

      tile       one prediction per CHEW              (no pooling)
      block      chews pooled into their block        (burst, or --block-chews)
      recording  blocks pooled into their recording   (participant x food x ear)

    RECORDING IS THE HONEST n. Blocks within a recording share participant,
    food, session and earring, and chews within a block share far more than
    that; tile and block counts are RESOLUTION, not independent evidence. The
    recording level is what a claim about generalization has to be made on, so
    it is computed here rather than left to the reader to reconstruct.
    """
    tile = evaluate.classification_metrics(y_chew, lg_chew.argmax(axis=1), n_classes)
    ub, lb = _pool_logits(lg_chew, bid, rule)
    yb = _first_label(y_chew, bid, ub)
    block = evaluate.classification_metrics(yb, lb.argmax(axis=1), n_classes)
    # block -> recording, using each block's own recording id
    rec_of_block = np.array([rid[bid == g][0] for g in ub])
    ur, lr = _pool_logits(lb, rec_of_block, rule)
    yr = _first_label(yb, rec_of_block, ur)
    recording = evaluate.classification_metrics(yr, lr.argmax(axis=1), n_classes)
    return tile, block, recording


@torch.no_grad()
def _logits(net, n, bs, fwd):
    net.eval()
    o = [fwd(torch.arange(s, min(s + bs, n))).cpu().numpy() for s in range(0, n, bs)]
    return np.concatenate(o) if o else np.empty((0, 1), dtype=np.float32)


TILE_LOGIT_DIR = os.environ.get(
    "CG2D_TILE_LOGITS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "tile_logits"))


def _needs_logits(key: str) -> bool:
    """True when a finished fold must be re-run purely to capture its logits.

    Off unless CG2D_REQUIRE_LOGITS=1, so ordinary resume is unchanged and no
    existing sweep suddenly reruns thousands of completed folds.
    """
    if os.environ.get("CG2D_REQUIRE_LOGITS", "") != "1":
        return False
    return not os.path.exists(os.path.join(TILE_LOGIT_DIR, f"{key}.npz"))


EMBED_DIR = os.environ.get(
    "CG2D_EMBEDDINGS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "embeddings"))


def _needs_embeddings(key: str) -> bool:
    """True when a finished fold must be re-run purely to capture its embeddings.

    The `_needs_logits` rule, one artefact over. `fewshot/` runs its whole
    battery off the dumped per-chew embeddings, so a configuration whose ledger
    rows already exist -- the stage-8 reference above all -- would otherwise
    resume straight past every fold and leave the battery with no substrate.
    Opt-in (CG2D_REQUIRE_EMBEDDINGS=1) for the same reason: the cost is
    re-running finished work.
    """
    if os.environ.get("CG2D_REQUIRE_EMBEDDINGS", "") != "1":
        return False
    return not os.path.exists(os.path.join(EMBED_DIR, f"{key}.npz"))


def _save_embeddings(args, feats, held, net, fwd_tokens, n, te_samples, vte, y_block):
    """Persist the held-out participant's PER-TOKEN ENCODER EMBEDDINGS.

    OFF unless CG2D_DUMP_EMBEDDINGS=1, because it writes tens of MB per fold and
    nothing in the training path needs it.

    What it is for: `ctxstats.py` asks whether a short segment sits inside the
    distribution of the whole session, and the most informative version of that
    question is asked in the MODEL'S OWN representation rather than in
    hand-built spectral features -- "does the trained encoder consider this
    8-second stretch typical of this meal". Answering it needs the layer before
    the classifier, which exists only inside a fold and vanishes when the fold
    returns.

    The embeddings are the held-out participant's, i.e. of data the encoder
    never trained on. Dumping the TRAINING participants' embeddings instead
    would measure memorisation and would look far more structured, which is
    precisely why it is not what is written here.
    """
    if os.environ.get("CG2D_DUMP_EMBEDDINGS", "") != "1" or fwd_tokens is None:
        return
    try:
        import numpy as _np
        os.makedirs(EMBED_DIR, exist_ok=True)
        k = unit_key(args, feats, held)
        net.eval()
        with torch.no_grad():
            chunks = [fwd_tokens(torch.arange(s, min(s + args.batch_size, n))).cpu().numpy()
                      for s in range(0, n, args.batch_size)]
        if not chunks:
            return
        emb = _np.concatenate(chunks)                     # (N_blocks, T, feat_dim)
        rows, cols = _np.nonzero(_np.asarray(vte, dtype=bool))
        _np.savez_compressed(
            os.path.join(EMBED_DIR, f"{k}.npz"),
            emb=emb[rows, cols].astype(_np.float32),      # one row per REAL token
            block_id=_np.array([te_samples[r]["block_id"] for r in rows], dtype=_np.int64),
            recording=_np.array([te_samples[r]["recording"] for r in rows], dtype=_np.int64),
            token=cols.astype(_np.int32),
            t0=_np.array([float(te_samples[r]["chew_times"][min(c, len(te_samples[r]["chew_times"]) - 1)])
                          for r, c in zip(rows, cols)], dtype=_np.float64),
            y=_np.repeat(y_block, _np.asarray(vte, dtype=bool).sum(axis=1)).astype(_np.int64),
            participant=_np.array([held] * len(rows)),
            food=_np.array([te_samples[r]["food"] for r in rows]),
            device=_np.array([te_samples[r]["device"] for r in rows]))
    except Exception as e:                                # noqa: BLE001
        print(f"[cg2d-v2] embedding dump failed for {held}: {e}", flush=True)


def _save_fewshot_source(args, feats, held, net, fwd_tokens, n, tr_samples, vtr, y_block,
                         cap: int = 24000):
    """The TRAINING participants' per-chew embeddings, in this fold's encoder space.

    OFF unless CG2D_DUMP_SOURCE=1. Companion to `_save_embeddings`, which writes
    the held-out side; the two npz files are the source and target halves of one
    domain pair and are only comparable because they come from the same fold's
    weights.

    `_save_embeddings` warns that dumping the training participants' embeddings
    "would measure memorisation". That warning is about using them as EVIDENCE --
    a training participant's embedding is separable because the encoder fitted
    it. It is not a reason to withhold them from a domain-ADAPTATION method,
    whose whole job is to compare the source distribution it was fitted on
    against the target distribution it was not: CORAL needs the source mean and
    covariance, a prototype refiner needs the source class centroids, and there
    is nowhere else to get either. Anything scored off this file is a statistic
    of the training set, never a held-out number.

    Subsampled to `cap` rows with a fixed RNG -- the full training side is ~42k
    chews x feat_dim per fold, and the class-conditional first and second
    moments this exists for converge long before that.
    """
    if os.environ.get("CG2D_DUMP_SOURCE", "") != "1" or fwd_tokens is None:
        return
    try:
        import numpy as _np
        os.makedirs(EMBED_DIR, exist_ok=True)
        k = unit_key(args, feats, held)
        net.eval()
        with torch.no_grad():
            chunks = [fwd_tokens(torch.arange(s, min(s + args.batch_size, n))).cpu().numpy()
                      for s in range(0, n, args.batch_size)]
        if not chunks:
            return
        emb = _np.concatenate(chunks)                       # (N_blocks, T, feat_dim)
        v = _np.asarray(vtr, dtype=bool)
        rows, cols = _np.nonzero(v)
        y = _np.repeat(y_block, v.sum(axis=1))
        if len(rows) > cap:                                 # class-stratified, not uniform
            rng = _np.random.default_rng(args.seed)
            take = _np.concatenate([rng.permutation(_np.nonzero(y == c)[0])[:max(1, cap // max(1, len(_np.unique(y))))]
                                    for c in _np.unique(y)])
            take.sort()
            rows, cols, y = rows[take], cols[take], y[take]
        _np.savez_compressed(
            os.path.join(EMBED_DIR, f"{k}.source.npz"),
            emb=emb[rows, cols].astype(_np.float32),
            y=y.astype(_np.int64),
            recording=_np.array([tr_samples[r]["recording"] for r in rows], dtype=_np.int64),
            participant=_np.array([tr_samples[r]["participant"] for r in rows]),
            device=_np.array([tr_samples[r]["device"] for r in rows]),
            held_out=str(held))
        # THE HEAD, as plain arrays. With it, `emb -> logits` is reproducible in
        # numpy alone (dropout is identity at eval), so every adaptation that
        # rewrites an embedding and asks what the ORIGINAL classifier now says
        # runs offline without torch and without this fold's weights.
        head = {}
        for i, m in enumerate(net.head):
            if hasattr(m, "weight"):
                head[f"head{i}_w"] = m.weight.detach().cpu().numpy().astype(_np.float32)
                head[f"head{i}_b"] = m.bias.detach().cpu().numpy().astype(_np.float32)
        if head:
            _np.savez_compressed(os.path.join(EMBED_DIR, f"{k}.head.npz"), **head)
        if os.environ.get("CG2D_DUMP_CKPT", "") == "1":
            # The WHOLE module, not a state_dict: rebuilding the encoder needs
            # run_fold's construction path (front, fusion, readout, scale), and a
            # fine-tuning arm that reconstructs it by hand is one refactor away
            # from fine-tuning a different model than the one that was scored.
            torch.save(net, os.path.join(EMBED_DIR, f"{k}.net.pt"))
    except Exception as e:                                  # noqa: BLE001
        print(f"[cg2d-v2] source embedding dump failed for {held}: {e}", flush=True)


def _save_tile_logits(args, feats, held, logits, y_true, block_ids):
    """Persist one fold's per-tile logits so BLOCK POOLING CAN BE RESCORED
    WITHOUT RETRAINING.

    The vote rule and any tiles-per-block subsampling are pure functions of
    (logits, y_true, block_ids) -- they touch nothing upstream of the trained
    model. Recomputing them by re-running the fold costs a full training run to
    reproduce numbers that are already determined; the sweep over 4 vote rules
    x 5 tile caps is 20x the GPU for zero new information. Saved here instead,
    at ~70 KB/fold, and rescored offline by `rescore_blocks.py`.

    Keyed by the SAME unit_key as the ledger row, so a rescored result can
    always be matched back to the configuration that produced it. Failure to
    write is non-fatal: this is a convenience artefact, not the experiment.
    """
    try:
        os.makedirs(TILE_LOGIT_DIR, exist_ok=True)
        k = unit_key(args, feats, held)
        # `k` identifies ONE FOLD -- unit_key hashes held_out, so grouping the
        # ten folds of a configuration by it would yield ten one-fold groups
        # that never reach a full LOSO set. `cfg_key` is the same key with the
        # participant slot held constant, which is what a rescorer groups on.
        cfg = unit_key(args, feats, "__ALL_FOLDS__")
        np.savez_compressed(
            os.path.join(TILE_LOGIT_DIR, f"{k}.npz"),
            logits=np.asarray(logits, dtype=np.float32),
            y_true=np.asarray(y_true, dtype=np.int16),
            block_ids=np.asarray(block_ids, dtype=np.int32),
            key=k, cfg_key=cfg, participant=str(held), vote_rule=str(args.vote_rule))
    except Exception as e:                                   # noqa: BLE001
        print(f"[cg2d-v2] WARN could not save tile logits for {held}: {e}", flush=True)


def _meta_episodic(net, V, Mk, Dt, valid, y_blk, part, args, n_classes, dev):
    """Episodic (ProtoNet) fine-tuning where SUPPORT AND QUERY ARE DIFFERENT PEOPLE.

    The deployment this package studies builds class prototypes from a new
    person's chews and classifies the rest of that person's chews against them.
    Ordinary cross-entropy training never once asks the encoder to do that, and
    an episodic objective drawn from within a participant would ask for the
    wrong thing: one recording per (participant, food) means an episode whose
    support and query share a participant is an episode about recognising a
    RECORDING, which is precisely the shortcut the whole study is trying to
    avoid rewarding.

    So every episode splits the training participants in two. Support blocks
    come from one half, query blocks from the other, and the loss is the
    negative log-likelihood of the query chews under prototypes built from
    people the query has never met. That is the objective whose test-time
    behaviour is `methods.m_proto_l2`, optimised directly.

    Prototypes and distances live in the encoder's PER-CHEW token space, the
    same space `_save_embeddings` dumps, so a gain here is a gain the offline
    battery can see. The classifier head is left alone -- it is not used by a
    prototype rule, and training it against a metric loss would leave the
    fold's `base` row measuring something other than the fold's base model.
    """
    people = sorted(set(part.tolist()))
    if len(people) < 4:
        print("[cg2d-v2] meta: needs >=4 training participants, skipped", flush=True)
        return
    enc = net.encoder
    opt = torch.optim.AdamW(enc.parameters(), lr=args.meta_lr, weight_decay=1e-4)
    g = np.random.default_rng(args.seed)
    scale = float(enc.feat_dim)
    losses = []
    for ep in range(args.meta_epochs):
        enc.train(); run = []
        for _ in range(args.meta_episodes):
            half = g.permutation(people)
            sup_p, qry_p = set(half[:len(half) // 2]), set(half[len(half) // 2:])
            sm = np.isin(part, list(sup_p)); qm = np.isin(part, list(qry_p))
            si = _pick_blocks(g, np.where(sm)[0], y_blk, n_classes, args.meta_shot)
            qi = _pick_blocks(g, np.where(qm)[0], y_blk, n_classes, args.meta_query)
            if si is None or qi is None:
                continue
            opt.zero_grad()
            ts = enc.forward_tokens(V[si].to(dev), Mk[si].to(dev), Dt[si].to(dev))
            tq = enc.forward_tokens(V[qi].to(dev), Mk[qi].to(dev), Dt[qi].to(dev))
            vs = torch.from_numpy(valid[si]).to(dev)
            vq = torch.from_numpy(valid[qi]).to(dev)
            ys = torch.from_numpy(np.repeat(y_blk[si], valid[si].sum(1))).to(dev)
            yq = torch.from_numpy(np.repeat(y_blk[qi], valid[qi].sum(1))).to(dev)
            fs, fq = ts[vs], tq[vq]
            mu = torch.stack([fs[ys == c].mean(0) for c in range(n_classes)])
            if torch.isnan(mu).any():
                continue
            logits = -((fq[:, None, :] - mu[None]) ** 2).sum(-1) / scale
            loss = torch.nn.functional.cross_entropy(logits, yq)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            run.append(float(loss.detach()))
        if run:
            losses.append(round(float(np.mean(run)), 4))
    print(f"[cg2d-v2] META episodic fine-tune: {args.meta_epochs} epochs x "
          f"{args.meta_episodes} cross-person episodes, loss {losses}", flush=True)
    # The curve IS a result, not a progress log: this loss is the negative
    # log-likelihood of a query chew under prototypes built from OTHER PEOPLE, so
    # its distance from ln(n_classes) is a direct measurement of cross-person food
    # separability that needs no classifier to be fitted first. Returned so the
    # ledger keeps it.
    return losses


def _pick_blocks(g, pool, y_blk, n_classes, per_class):
    """`per_class` block indices for every class, or None if a class is absent."""
    out = []
    for c in range(n_classes):
        cand = pool[y_blk[pool] == c]
        if len(cand) == 0:
            return None
        out.append(g.choice(cand, size=min(per_class, len(cand)), replace=False))
    return np.sort(np.concatenate(out))


def run_fold(blocks, samples, y, feats, held, args, cache, tr=None, te=None):
    """`held` is a participant name (LOSO, tr/te derived from it and asserted
    held-out) unless `tr`/`te` are passed explicitly (k-fold: `held` is then
    just a fold label like "kfold0", and the only invariant checked is that
    no block spans both splits -- participants are deliberately NOT held out,
    see data2.kfold_block_splits)."""
    t0 = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    n_classes = len(C.target_classes(args.target))
    part = np.array([s["participant"] for s in samples])
    if tr is None or te is None:
        tr, te = part != held, part == held
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            return {}
        _assert_loso(samples, tr, te, held)
    else:
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            return {}
        _assert_block_disjoint(samples, tr, te)

    # ---- FCN: no chew tokenization at all, a different data path entirely ----
    if args.mode == "fcn":
        Xs, msk = D.build_burst_signals(blocks, samples, feats, cache,
                                        max_len=args.max_signal_len)
        xtr, xte = D.normalize_signals(Xs[tr], Xs[te], msk[tr], msk[te],
                                       args.normalize, part[tr], part[te])
        XT = torch.from_numpy(xtr); XE = torch.from_numpy(xte)
        MT = torch.from_numpy(msk[tr]); ME = torch.from_numpy(msk[te])
        dev = args.device_torch
        net = M.BurstFCN(len(feats), n_classes, hidden=args.hidden, d=args.dim,
                         dropout=args.dropout).to(dev)
        f_tr = lambda b: net(XT[b].to(dev), MT[b].to(dev))
        f_te = lambda b: net(XE[b].to(dev), ME[b].to(dev))
        curve, _, _ = _fit(net, y[tr], args, n_classes, f_tr)
        lg = _logits(net, int(te.sum()), args.batch_size, f_te)
        pred = lg.argmax(axis=1); yte = y[te]
        tile = evaluate.classification_metrics(yte, pred, n_classes)
        bid = np.array([s["block"] for s in samples])[te]
        bt, bp = D.block_pool(yte, lg, bid, args.vote_rule)
        return {"participant": held, "tile_metrics": tile,
                "block_metrics": evaluate.classification_metrics(bt, bp, n_classes),
                "majority_baseline": evaluate.majority_baseline(y[tr], yte, n_classes),
                "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_test_blocks": int(len(bt)),
                "loss_curve": curve, "jepa_loss_curve": None,
                "seconds": round(time.time() - t0, 2)}

    # `--bursts` replaces the fixed tile size with whole bursts padded to
    # --max-chews; everything downstream already honours the `valid` mask.
    # Chews per BLOCK: the cap for burst mode, the exact count for chews mode.
    # Only the SeqClassifier path exposes a token layer; multiscale has its own
    # head and no per-token encoder output. None means "nothing to dump", which
    # `_save_embeddings` treats as a no-op rather than an error.
    f_te_tokens = None
    # The SOURCE side of the same layer. `_save_fewshot_source` needs the
    # TRAINING participants' tokens in the SAME encoder space as the held-out
    # participant's, which only exists inside this fold; None means "nothing to
    # dump", exactly as for f_te_tokens.
    f_tr_tokens = None
    n_chews_eff = (args.block_chews if args.block_mode == "chews" else args.max_chews)
    seg_list = args.seg_ms if args.mode == "multiscale" else [args.seg_ms[len(args.seg_ms) // 2]]
    # THE SCALE decides what one token is. At `chew` this is `D.build_views`
    # verbatim; at `window`/`span` a token covers a run of chews and the window
    # length is `--span-samples` rather than a duration, so `seg_list` no longer
    # describes the input and `n_tokens` is no longer the chew count.
    views, valid, dt = CTX.build_scaled_views(
        blocks, samples, feats, n_chews_eff, seg_list, cache,
        scale=args.scale, scale_chews=args.scale_chews,
        span_samples=args.span_samples, resample=args.scale_resample)
    if args.scale != "chew":
        seg_list = [args.span_samples / C.FS * 1000.0]
    n_tokens = CTX.token_count(n_chews_eff, args.scale, args.scale_chews)
    # PRE-OPS, on the raw windows and BEFORE normalisation -- see presig.py for
    # why that order. Applied to every view so a multiscale run's branches stay
    # comparable to each other.
    if args.pre_ops:
        ops = PRE.parse(args.pre_ops)
        views = [PRE.apply_ops(v, ops) for v in views]

    # ---- VALIDATION SPLIT (finding 27) --------------------------------------
    # Carved out of the TRAINING participants, BY PARTICIPANT -- never at
    # random over tiles. A random tile split would put tiles of the same block
    # on both sides; they share participant, food, session, earring and
    # placement, so validation would be a near-duplicate of training, would
    # score far too well, and would select a checkpoint on memorisation rather
    # than generalisation. Test is an unseen PERSON, so validation has to be an
    # unseen person too, or it is not measuring the same thing.
    va = np.zeros_like(tr)
    val_participants: list[str] = []
    if args.val_participants > 0:
        pool = sorted({samples[i]["participant"] for i in np.where(tr)[0]})
        rng = np.random.default_rng(args.seed)
        k = min(args.val_participants, max(0, len(pool) - 2))
        val_participants = sorted(rng.permutation(pool)[:k].tolist()) if k else []
        if val_participants:
            va = tr & np.isin(part, val_participants)
            cand = tr & ~va
            # Only accept the split if BOTH sides still hold every class --
            # otherwise the metric is undefined for a missing class and the
            # checkpoint would be chosen on an incomplete objective.
            if len(np.unique(y[cand])) >= 2 and len(np.unique(y[va])) >= 2:
                tr = cand
            else:
                va = np.zeros_like(tr); val_participants = []
    assert not (tr & va).any(), "validation rows leaked into training"
    assert not (va & te).any(), "validation rows leaked into test"

    vtr = [v[tr] for v in views]; vte = [v[te] for v in views]
    valid_tr, dt_tr, y_tr, part_tr = valid[tr], dt[tr], y[tr], part[tr]
    n_orig = int(tr.sum())
    # One row-expansion path for both features: --augment perturbs the copies
    # physically (pre-normalization), --specaug masks them (post-normalization,
    # below). With only --specaug the copies start as exact duplicates and the
    # masking is what differentiates them.
    if args.augment or args.specaug:
        vtr, valid_tr, dt_tr, y_tr, part_tr = D.augment_train(
            vtr, valid_tr, dt_tr, y_tr, part_tr, feats,
            frac=args.augment_frac, seed=args.seed, amp_range=(1 - args.augment_amp, 1 + args.augment_amp),
            noise_frac=args.augment_noise, rot_deg=args.augment_rot_deg,
            physical=args.augment, warp=(args.warp if args.augment else 0.0),
            wander_frac=(args.augment_wander if args.augment else 0.0))
    # Validation is normalized by the SAME call signature as test, i.e. fitted
    # on the (post-val-removal) training rows only. Under `global` this matters:
    # folding validation into the statistics would let it influence the very
    # transform used to score it.
    vva = [v[va] for v in views] if va.any() else None
    if vva is not None:
        # BEFORE vtr is replaced by its normalized self, so this call and the
        # one below fit on exactly the same statistics -- validation is then
        # transformed identically to test, which is the only way its score is
        # comparable to the test score it is standing in for.
        _, vva = D.normalize_views(vtr, vva, args.normalize, part_tr, part[va])
    vtr, vte = D.normalize_views(vtr, vte, args.normalize, part_tr, part[te])
    if args.specaug:
        D.spec_augment_(vtr, valid_tr, n_orig, seed=args.seed + 1,
                        time_frac=args.specaug_time_frac, chan_p=args.specaug_chan_p)
    dtr, dte = D.normalize_dt(dt_tr, dt[te])
    Vtr = [torch.from_numpy(v) for v in vtr]; Vte = [torch.from_numpy(v) for v in vte]
    Mtr = torch.from_numpy(valid_tr); Mte = torch.from_numpy(valid[te])
    Dtr = torch.from_numpy(dtr); Dte = torch.from_numpy(dte)
    if vva is not None:
        _, dva = D.normalize_dt(dt_tr, dt[va])
        Vva = [torch.from_numpy(v) for v in vva]
        Mva = torch.from_numpy(valid[va]); Dva = torch.from_numpy(dva)
    dev = args.device_torch
    segs = [D.seg_samples(m) for m in seg_list]

    # DANN domain labels: participant index WITHIN THE TRAINING SPLIT (the
    # held-out participant is absent by construction, so this is 9 classes
    # under LOSO, not 10). part_tr already covers the augmented copies.
    # ---- deterministic front-ends: transform ONCE per fold ------------------
    front_eff, c_eff, seg_eff = args.front, len(feats), segs[0]
    if args.front in ("minirocket", "scattering"):
        import encoders as E
        tf = E.build_front(args.front, len(feats), segs[0], args.dim, args.hidden).to(dev)
        if isinstance(tf, E.MiniRocket):
            # Biases are quantiles of real convolution outputs -> fit on the
            # TRAIN SPLIT ONLY, exactly like every other fitted statistic here.
            tf.fit_biases(Vtr[0][:min(len(Vtr[0]), 512)]
                          .reshape(-1, len(feats), segs[0]).to(dev))

        def _pre(V):
            outs = []
            for v in V:
                n, t = v.shape[0], v.shape[1]
                chunks = []
                for s in range(0, n, 256):        # chunked: the flat view is n*t rows
                    part = v[s:s + 256].reshape(-1, len(feats), segs[0]).to(dev)
                    chunks.append(tf.transform(part).cpu())
                outs.append(torch.cat(chunks).reshape(n, t, -1).unsqueeze(-1).contiguous())
            return outs

        # EVERY tensor the model will see must go through the transform, not
        # just train and test. Missing the validation tensors here is what made
        # 19 stage-2 Anvil tasks die with "expected (B, T, 42, 1), got
        # (B, T, 1, 25)": the model was built for precomputed features while
        # val was still handing it raw windows.
        Vtr, Vte = _pre(Vtr), _pre(Vte)
        if vva is not None:
            Vva = _pre(Vva)
        c_eff, seg_eff, front_eff = Vtr[0].shape[2], 1, "linear"

    dom_y, n_domains = None, 0
    if args.grl:
        dmap = {p: i for i, p in enumerate(sorted(set(part_tr.tolist())))}
        dom_y = np.array([dmap[p] for p in part_tr], dtype=np.int64)
        n_domains = len(dmap)

    jepa_curve = None
    meta_curve = None
    val_curve, best_ep = [], 0
    if args.mode == "multiscale":
        # The REAL per-branch widths, not seg_eff: multiscale exists to give
        # each branch a different window, and collapsing them to one width
        # silently turns it into three identical branches. Safe because a
        # deterministic front-end (the only thing that changes seg_eff) is
        # rejected for this mode at parse time.
        net = M.MultiScaleChewNet(c_eff, segs, n_tokens, n_classes, d=args.dim,
                                  hidden=args.hidden, readout=args.readout,
                                  use_dt=not args.no_dt, dropout=args.dropout,
                                  intra_attn=args.intra_attn, front=front_eff).to(dev)
        f_tr = lambda b: net([v[b].to(dev) for v in Vtr], Mtr[b].to(dev), [Dtr[b].to(dev)] * len(Vtr))
        f_te = lambda b: net([v[b].to(dev) for v in Vte], Mte[b].to(dev), [Dte[b].to(dev)] * len(Vte))
        f_va = ((lambda b: net([v[b].to(dev) for v in Vva], Mva[b].to(dev), [Dva[b].to(dev)] * len(Vva)))
                if vva is not None else None)
        curve, val_curve, best_ep = _fit(net, y_tr, args, n_classes, f_tr,
                                         val_fn=_make_val_fn(net, f_va, va, y, samples, n_classes,
                                                             args.batch_size, args.vote_rule))
    else:
        # The MixState is created PER FOLD alongside the model it belongs to, and
        # handed to both the front (which writes it) and the net (whose `_fit`
        # reads it). One state, one model, one training loop -- see
        # encoders.MixState for why that constraint matters.
        mix_state = _E.MixState(args.mix, args.mix_alpha) if args.mix != "none" else None
        enc_kw = dict(readout=args.readout, use_dt=not args.no_dt,
                      intra_attn=args.intra_attn, hidden=args.hidden,
                      token_delta=args.token_delta)
        opt_idx, iner_idx = M.split_modalities(feats)
        if args.fusion == "late" and opt_idx and iner_idx:
            d_aux = args.dim_aux or max(16, args.dim // 2)
            enc = M.LateFusionSeqEncoder(
                [opt_idx, iner_idx], seg_eff, n_tokens,
                fronts=[front_eff, args.front_aux], dims=[args.dim, d_aux],
                # The mix state belongs to the PRIMARY front only. Two fronts
                # writing one MixState would leave the training loop reading
                # whichever wrote last, against labels mixed by the other.
                front_opts=[_front_opts(args, mix_state), _front_opts(args, None)],
                **enc_kw).to(dev)
        else:
            if args.fusion == "late":
                print(f"[warn] --fusion late needs both an optical and an inertial "
                      f"channel; got optical={len(opt_idx)} inertial={len(iner_idx)}. "
                      f"Falling back to early fusion.", flush=True)
            enc = M.ChewSeqEncoder(c_eff, seg_eff, n_tokens, d=args.dim,
                                   front=front_eff,
                                   front_opts=_front_opts(args, mix_state),
                                   **enc_kw).to(dev)
        if args.mode == "contrastive":
            # SimCLR: two independently augmented views of the SAME tiles are
            # pulled together and pushed away from every other tile in the
            # batch. Views are built on the normalized tensors (see
            # M.augment_batch_torch for why post-normalization).
            # proj_dim sets the OUTPUT width, not the hidden one -- the head is
            # ProjectionHead(d, hidden=256, out=128) and it is `out` the loss and
            # the queue both see.
            proj = (M.ProjectionHead(enc.feat_dim, out=args.proj_dim) if args.proj_dim
                    else M.ProjectionHead(enc.feat_dim)).to(dev)
            cbs = args.contrastive_batch_size or args.batch_size
            queue = (M.MoCoQueue(proj.out_dim, args.moco_queue, dev)
                     if (args.moco_queue and args.contrastive_loss == "simclr") else None)
            params = list(enc.parameters()) + list(proj.parameters())
            opt = torch.optim.AdamW(params, lr=args.jepa_lr, weight_decay=1e-4)
            steps = max(1, -(-len(Vtr[0]) // cbs))
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.jepa_lr, steps_per_epoch=steps,
                                                      epochs=args.contrastive_epochs, pct_start=0.3)
            g = torch.Generator().manual_seed(args.seed)
            jepa_curve = []
            enc.train(); proj.train()
            for _ in range(args.contrastive_epochs):
                perm = torch.randperm(len(Vtr[0]), generator=g); ep = []
                for s in range(0, len(perm), cbs):
                    b = perm[s:s + cbs]
                    if len(b) < 2:
                        continue            # NT-Xent needs at least one negative
                    xb = Vtr[0][b].to(dev); mb = Mtr[b].to(dev); db = Dtr[b].to(dev)
                    vkw = dict(amp=args.augment_amp, noise=args.augment_noise,
                               chan_p=args.specaug_chan_p,
                               time_frac=args.specaug_time_frac, warp=args.warp,
                               wander=args.contrastive_wander)
                    v1 = M.augment_batch_torch(xb, **vkw)
                    v2 = M.augment_batch_torch(xb, **vkw)
                    opt.zero_grad()
                    z1, z2 = proj(enc(v1, mb, db)), proj(enc(v2, mb, db))
                    if args.contrastive_loss == "supcon":
                        # Labels come from the TRAINING split only -- `b` indexes
                        # Vtr, which run_fold built after the held-out participant
                        # was removed -- so this is supervised pretraining, not
                        # leakage.
                        loss = M.supcon(z1, z2, torch.as_tensor(y_tr[b.numpy()], device=dev),
                                        args.contrastive_temp)
                    else:
                        loss = M.nt_xent_queue(z1, z2, queue, args.contrastive_temp)
                        if queue is not None:
                            # Push AFTER the loss: queueing this step's own keys
                            # first would put each anchor's positive into its own
                            # negative set.
                            queue.push(torch.cat([z1, z2], 0))
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sch.step(); ep.append(float(loss.detach()))
                jepa_curve.append(round(float(np.mean(ep)), 4) if ep else float("nan"))
        if args.mode == "jepa":
            jepa = M.ChewJEPA(c_eff, seg_eff, n_tokens, d=args.dim, hidden=args.hidden,
                              ema=args.ema, use_dt=not args.no_dt).to(dev)
            opt = torch.optim.AdamW([p for n_, p in jepa.named_parameters()
                                     if not n_.startswith("target.")], lr=args.jepa_lr, weight_decay=1e-4)
            steps = max(1, -(-int(tr.sum()) // args.batch_size))
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.jepa_lr, steps_per_epoch=steps,
                                                      epochs=args.jepa_epochs, pct_start=0.3)
            g = torch.Generator().manual_seed(args.seed)
            jepa_curve = []
            jepa.train()
            for _ in range(args.jepa_epochs):
                perm = torch.randperm(len(Vtr[0]), generator=g); ep = []
                for s in range(0, len(perm), args.batch_size):
                    b = perm[s:s + args.batch_size]
                    mask = M.contiguous_mask(len(b), n_tokens, args.mask_span, g).to(dev)
                    opt.zero_grad()
                    pred, tgt = jepa(Vtr[0][b].to(dev), mask, Mtr[b].to(dev), Dtr[b].to(dev))
                    loss = (1.0 - nn.functional.cosine_similarity(pred, tgt, dim=1)).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_([p for p in jepa.parameters() if p.requires_grad], 1.0)
                    opt.step(); sch.step(); jepa.update_target(); ep.append(float(loss.detach()))
                jepa_curve.append(round(float(np.mean(ep)), 4))
            enc = jepa.context
        net = M.SeqClassifier(enc, n_classes, dropout=args.dropout,
                              freeze=(args.freeze_encoder and args.fusion != "late"),
                              n_domains=n_domains,
                              grl_lambda=args.grl_lambda).to(dev)
        if args.freeze_encoder and isinstance(enc, M.LateFusionSeqEncoder):
            # Late fusion freezes the OPTICAL branch only. SeqClassifier's own
            # `freeze` would have frozen the inertial branch too -- which is a
            # randomly-initialised network at this point, so the run would train
            # nothing but the head.
            enc.freeze_primary(True)
            print("[cg2d-v2] late fusion: optical branch FROZEN, inertial branch "
                  "and head training", flush=True)
        net.mix_state = mix_state      # plain attribute: not a module, not saved
        # PER-CHEW forward. `forward_per_chew` returns (B, T, C); the padded
        # chews are dropped by the `valid` mask in _fit and again at scoring.
        # GRL is not wired through this path -- see the guard in parse_args.
        f_tr = lambda b: net.forward_per_chew(Vtr[0][b].to(dev), Mtr[b].to(dev), Dtr[b].to(dev))
        f_te = lambda b: net.forward_per_chew(Vte[0][b].to(dev), Mte[b].to(dev), Dte[b].to(dev))
        f_va = ((lambda b: net.forward_per_chew(Vva[0][b].to(dev), Mva[b].to(dev), Dva[b].to(dev)))
                if vva is not None else None)
        # The layer BEFORE the head, same batches as f_te. `_save_embeddings`
        # writes it when CG2D_DUMP_EMBEDDINGS=1 and ignores it otherwise, so
        # this closure costs one lambda in the ordinary path.
        f_te_tokens = lambda b: net.encoder.forward_tokens(
            Vte[0][b].to(dev), Mte[b].to(dev), Dte[b].to(dev))
        f_tr_tokens = lambda b: net.encoder.forward_tokens(
            Vtr[0][b].to(dev), Mtr[b].to(dev), Dtr[b].to(dev))
        _vtr = valid[tr]
        _ychew_tr = np.repeat(y_tr, _vtr.sum(axis=1))
        curve, val_curve, best_ep = _fit(net, y_tr, args, n_classes, f_tr, dom_y=dom_y,
                                         valid=_vtr, y_chew=_ychew_tr,
                                         val_fn=_make_val_fn(net, f_va, va, y, samples, n_classes,
                                                             args.batch_size, args.vote_rule))
        if args.meta_epochs:
            # `valid_tr`, not `_vtr`: Mtr/Dtr/Vtr are the post-augmentation
            # rows, and the episodic sampler indexes all four together.
            meta_curve = _meta_episodic(net, Vtr[0], Mtr, Dtr, valid_tr, y_tr,
                                        part_tr, args, n_classes, dev)

    lg3 = _logits(net, int(te.sum()), args.batch_size, f_te)      # (N_blocks, T, C)
    te_samples = [s for s, k in zip(samples, te) if k]
    vte = valid[te]
    rows, cols, bid, rid, _par = D.tile_frame(te_samples, vte)
    lg = lg3[rows, cols]                          # one row per REAL chew
    yte_block = y[te]
    yte = np.repeat(yte_block, vte.sum(axis=1))   # block label broadcast to its chews
    tile, block, recording = level_metrics(yte, lg, bid, rid, n_classes, args.vote_rule)
    _save_tile_logits(args, feats, held, lg, yte, bid)
    _save_embeddings(args, feats, held, net, f_te_tokens, int(te.sum()), te_samples, vte, yte_block)
    _save_fewshot_source(args, feats, held, net, f_tr_tokens, int(tr.sum()),
                         [s for s, k in zip(samples, tr) if k], valid[tr], y[tr])
    return {"participant": held, "tile_metrics": tile, "block_metrics": block,
            "recording_metrics": recording,
            "majority_baseline": evaluate.majority_baseline(
                np.repeat(y_tr, valid[tr].sum(axis=1)), yte, n_classes),
            "n_train": int(len(y_tr)), "n_test": int(len(yte)),
            "n_test_tiles": int(len(yte)), "n_test_blocks": int(block["n"]),
            "n_test_recordings": int(recording["n"]),
            "loss_curve": curve, "jepa_loss_curve": jepa_curve,
            "meta_loss_curve": meta_curve,
            "val_curve": val_curve, "best_epoch": best_ep,
            "val_participant_ids": val_participants, "n_val": int(va.sum()),
            "seconds": round(time.time() - t0, 2)}


def unit_key(args, feats, held):
    # A NEW SETTING IS ADDED ONLY WHEN IT IS NON-DEFAULT. `make_key` hashes the
    # kwarg dict, so merely PASSING `fusion="early"` changes the hash of every
    # run that has ever been recorded -- resume stops matching and the whole
    # ledger re-runs. Measured, not feared: adding these four unconditionally
    # took the stage-3 backfill from 460 records recovered to 0, because it
    # recomputes historical keys with the current function. Gating on
    # non-default keeps every existing key bit-identical while still giving a
    # late-fusion or wander run a key of its own.
    extra = {}
    if getattr(args, "fusion", "early") == "late":
        extra["fusion"] = "late"
        extra["front_aux"] = args.front_aux
        extra["dim_aux"] = args.dim_aux
    if getattr(args, "augment_wander", 0.0) and args.augment:
        extra["augment_wander"] = args.augment_wander
    if getattr(args, "dataset", "v1") != "v1":
        extra["dataset"] = args.dataset
    if getattr(args, "vote_rule", "mean") != "mean":
        extra["vote_rule"] = args.vote_rule
    if getattr(args, "freeze_epochs", 0):
        extra["freeze_epochs"] = args.freeze_epochs
    if getattr(args, "warmup", 0.3) != 0.3:
        extra["warmup"] = args.warmup
    if args.mode == "contrastive":
        if getattr(args, "contrastive_batch_size", 0):
            extra["contrastive_batch_size"] = args.contrastive_batch_size
        if getattr(args, "moco_queue", 0):
            extra["moco_queue"] = args.moco_queue
        if getattr(args, "proj_dim", 0):
            extra["proj_dim"] = args.proj_dim
    if getattr(args, "burst_split", "truncate") != "truncate" and args.bursts:
        extra["burst_split"] = args.burst_split
        if args.burst_split == "drop_tail":
            extra["split_min_tail"] = args.split_min_tail
        if args.burst_split == "overlap_dense":
            extra["split_density"] = args.split_density
    if getattr(args, "token_delta", False):
        extra["token_delta"] = True
    # THE LEVEL DEFINITION IS PART OF THE KEY. burst mode is the default and is
    # left out of the hash so a burst-mode run keys the same as it always did;
    # a chews-mode run is a different experiment and gets its own key.
    if getattr(args, "block_mode", "burst") != "burst":
        extra["block_mode"] = args.block_mode
        extra["block_chews"] = args.block_chews
    if getattr(args, "rep_upsample", 0):
        extra["rep_upsample"] = args.rep_upsample
    if getattr(args, "meta_epochs", 0):
        extra["meta_epochs"] = args.meta_epochs
        extra["meta_episodes"] = args.meta_episodes
        extra["meta_shot"] = args.meta_shot
        extra["meta_query"] = args.meta_query
        extra["meta_lr"] = args.meta_lr
    if args.mode == "contrastive":
        if getattr(args, "contrastive_loss", "simclr") != "simclr":
            extra["contrastive_loss"] = args.contrastive_loss
        if getattr(args, "contrastive_wander", 0.0):
            extra["contrastive_wander"] = args.contrastive_wander
    # 2026-08-26 axes. Same non-default gating as everything above: `features`
    # already carries the partner/cross channel NAMES, so a `stack` run keys
    # differently from a `single` one on that alone -- but `anchor_device`
    # does not appear in any other field and would otherwise collide L with R.
    if getattr(args, "stream", "single") != "single":
        extra["stream"] = args.stream
        extra["anchor_device"] = args.anchor_device
    if getattr(args, "scale", "chew") != "chew":
        extra["scale"] = args.scale
        extra["span_samples"] = args.span_samples
        extra["scale_resample"] = args.scale_resample
        if args.scale == "window":
            extra["scale_chews"] = args.scale_chews
    if getattr(args, "pre_ops", ""):
        extra["pre_ops"] = PRE.parse(args.pre_ops)
    if getattr(args, "image_ops", ""):
        extra["image_ops"] = IMG.parse_ops(args.image_ops)
    if getattr(args, "image_combine", "concat") != "concat":
        extra["image_combine"] = args.image_combine
    if getattr(args, "image_size", 0):
        extra["image_size"] = args.image_size
    if args.front in ("stft", "mel", "spec", "multigeom"):
        extra["spec_kinds"] = tuple(args.spec_kinds)
        extra["n_fft"] = args.n_fft
        if args.front in ("mel", "spec"):
            extra["n_bands"] = args.n_bands
    return L.make_key(**extra,stage=LEDGER_NAME, mode=args.mode, target=args.target,
                      n_chews=args.n_chews, gap_ms=args.gap_ms, tile_stride=args.tile_stride,
                      seg_ms=tuple(args.seg_ms), normalize=args.normalize, readout=args.readout,
                      use_dt=not args.no_dt, dim=args.dim, hidden=args.hidden,
                      dropout=args.dropout, batch_size=args.batch_size, lr=args.lr,
                      max_epochs=args.max_epochs, jepa_epochs=args.jepa_epochs,
                      jepa_lr=args.jepa_lr, mask_span=args.mask_span, ema=args.ema,
                      freeze=args.freeze_encoder, seed=args.seed,
                      augment=args.augment, augment_frac=args.augment_frac if args.augment else 0.0,
                      augment_amp=args.augment_amp if args.augment else 0.0,
                      augment_noise=args.augment_noise if args.augment else 0.0,
                      augment_rot_deg=args.augment_rot_deg if args.augment else 0.0,
                      split=args.split, k=(args.k if args.split == "kfold" else None),
                      warp=(args.warp if args.augment else 0.0),
                      specaug=args.specaug,
                      specaug_time_frac=(args.specaug_time_frac if args.specaug else 0.0),
                      specaug_chan_p=(args.specaug_chan_p if args.specaug else 0.0),
                      grl=args.grl, grl_lambda=(args.grl_lambda if args.grl else 0.0),
                      grl_schedule=(bool(args.grl_schedule) if args.grl else False),
                      intra_attn=args.intra_attn,
                      contrastive_epochs=(args.contrastive_epochs if args.mode == "contrastive" else 0),
                      contrastive_temp=(args.contrastive_temp if args.mode == "contrastive" else 0.0),
                      front=args.front, bursts=args.bursts,
                      cbam=args.cbam, backbone=args.backbone, reps=effective_reps(args),
                      cwt_scales=(args.cwt_scales if args.front == "cwt" else 0),
                      mix=args.mix, mix_alpha=(args.mix_alpha if args.mix != "none" else 0.0),
                      val_participants=args.val_participants,
                      early_stop_patience=(args.early_stop_patience if args.val_participants else 0),
                      max_chews=(args.max_chews if (args.bursts or args.mode == "fcn") else 0),
                      features=sorted(feats), held_out=held)


def run(args):
    blocks = get_blocks(args.dataset)
    # THE STREAM decides two things at once: which blocks are rows, and what a
    # channel name may refer to. `make_cache` returns the pair (cache, ids) so
    # they cannot drift apart -- a paired cache over all 120 blocks would try to
    # find a partner for a block that is already someone's partner.
    stream_cache, block_ids = PAIR.make_cache(blocks, args.stream, args.anchor_device)
    if args.stream != "single":
        print(PAIR.pair_report(blocks), flush=True)
    # A SAMPLE IS NOW A BLOCK, not a tile. `block_table` emits one row per
    # block -- a whole burst, or a fixed run of --block-chews chews -- and the
    # model predicts one label per CHEW inside it. `--max-chews` still caps a
    # burst and `--burst-split` still says how to cut an over-long one, but
    # they now cut bursts into BLOCKS rather than into tiles.
    samples = D.block_table(blocks, block_ids,
                            mode=args.block_mode, block_chews=args.block_chews,
                            gap_ms=args.gap_ms, max_chews=args.max_chews,
                            split=args.burst_split, min_tail=args.split_min_tail,
                            density=args.split_density)
    y = D.labels_for(samples, args.target)
    keep = y >= 0
    samples = [s for s, k in zip(samples, keep) if k]; y = y[keep]
    # RE-INDEX after the label filter. block_id is the row's own position and
    # is what per-chew logits are pooled by; leaving the pre-filter ids in place
    # would pool chews into blocks that no longer exist.
    for _i, _s in enumerate(samples):
        _s["block_id"] = _i
    part = np.array([s["participant"] for s in samples])
    n_classes = len(C.target_classes(args.target))
    chance = 1.0 / n_classes

    # (1) The control is computed up front, on the same folds, always.
    Xt = D.timing_features(blocks, samples)
    if args.split == "kfold":
        fold_masks = D.kfold_block_splits(samples, args.k, seed=args.seed)
        fold_items = [(f"kfold{fi}", ~te, te) for fi, te in enumerate(fold_masks)]
        ctrl = kfold_timing_control(Xt, y, fold_masks, n_classes)
    else:
        participants = sorted(set(part.tolist()))
        if args.participants:
            participants = [p for p in participants if p in args.participants]
        fold_items = [(p, part != p, part == p) for p in participants]
        rec_ids = np.array([s_["recording"] for s_ in samples])
        ctrl = timing_control(Xt, y, part, n_classes, rec_ids, args.vote_rule)
    ctrl_mean = float(np.mean([ctrl[lab] for lab, _, _ in fold_items if lab in ctrl]))

    sizes = {lab: int(te.sum()) for lab, _, te in fold_items}
    print(f"[cg2d-v2] mode={args.mode} target={args.target} n_chews={args.n_chews} "
          f"norm={args.normalize} readout={args.readout} seg_ms={list(args.seg_ms)}", flush=True)
    print(f"[cg2d-v2] split={args.split}" + (f" k={args.k}" if args.split == "kfold" else ""), flush=True)
    if args.split == "kfold":
        print("[cg2d-v2] *** k-fold does NOT hold out participants (every participant's blocks "
              "are spread across all k folds) -- this measures participant-identity leakage on "
              "this architecture, it is NOT a valid generalization estimate. Compare against the "
              "--split loso number for the honest one. ***", flush=True)
    print(f"[cg2d-v2] {len(samples)} samples over {len(fold_items)} folds; chance={chance:.3f}", flush=True)
    print(f"[cg2d-v2] fold sizes (tiles): {sizes}  max/min={max(sizes.values())/max(1,min(sizes.values())):.2f}", flush=True)
    print(f"[cg2d-v2] TIMING-ONLY CONTROL on these folds: macro_f1={ctrl_mean:.4f} "
          f"(zero physiology; a model must beat THIS, not just chance)", flush=True)
    if args.augment:
        print(f"[cg2d-v2] AUGMENT on (train split only): +{args.augment_frac:.0%} rows, "
              f"amp=±{args.augment_amp:.0%} noise={args.augment_noise:.0%} rot=±{args.augment_rot_deg:.0f}deg"
              + (f" warp=±{args.warp:.0%}" if args.warp else ""), flush=True)
    if args.specaug:
        print(f"[cg2d-v2] SPECAUG on (augmented copies, post-normalization): "
              f"time_mask={args.specaug_time_frac:.0%} of valid chews, "
              f"chan_drop_p={args.specaug_chan_p:.0%}", flush=True)
    if args.grl:
        print(f"[cg2d-v2] GRL on: adversarial participant head, lambda->{args.grl_lambda} "
              f"({'ramped' if args.grl_schedule else 'constant'})", flush=True)
    if args.intra_attn:
        print("[cg2d-v2] INTRA-CHEW ATTENTION on: self-attention over the within-chew sample axis",
              flush=True)
    if args.mode == "contrastive":
        print(f"[cg2d-v2] CONTRASTIVE pretraining: {args.contrastive_epochs} epochs, "
              f"NT-Xent temp={args.contrastive_temp}", flush=True)

    print(f"[cg2d-v2] {CTX.describe(args.scale, args.scale_chews, args.span_samples, args.scale_resample, (args.block_chews if args.block_mode == 'chews' else args.max_chews))}", flush=True)
    if args.pre_ops:
        print(f"[cg2d-v2] PRE-OPS on the 1-D window: {PRE.describe(args.pre_ops)}", flush=True)
    if args.image_ops or args.image_combine != "concat" or args.image_size:
        print(f"[cg2d-v2] IMAGE stage: ops=[{args.image_ops or 'none'}] "
              f"combine={args.image_combine} size={args.image_size or 'native'}", flush=True)

    led = L.Ledger(LEDGER_NAME, shard=args.shard)
    cache = stream_cache
    if args.mode == "features" and args.singles:
        # One unit per RAW CHANNEL. The named sets are human-curated guesses;
        # this asks the data which individual channels carry anything, so a
        # later subset can be built from evidence instead of intuition.
        units = [(ch, [ch]) for ch in C.FEATURES]
    elif args.mode == "features":
        units = [(n, C.feature_set(n)) for n in args.feature_sets]
    else:
        units = [("__default__", list(args.features or C.feature_set("residual")))]
    # THE STREAM EXPANDS THE CHANNEL LIST, once, here. Doing it inside the fold
    # loop would leave `unit_key` hashing the unexpanded names, so a `single`
    # and a `stack` run of the same feature set would share a key and the
    # second would resume off the first's rows.
    units = [(lab, PAIR.expand(args.stream, f, args.cross_channels)) for lab, f in units]
    for label, feats in units:
        if args.mode == "features":
            print(f"[cg2d-v2] --- {label} ({len(feats)} ch)", flush=True)
        for held, tr_mask, te_mask in fold_items:
            k = unit_key(args, feats, held)
            if led.is_done(k) and not _needs_logits(k) and not _needs_embeddings(k):
                print(f"[cg2d-v2] skip {held} ({label}) (done)", flush=True)
                continue
            if led.is_done(k):
                # Ledger row exists but its tile logits do not. Every fold
                # recorded before logit persistence existed is in this state,
                # INCLUDING the stage-5/6 reference -- so a vote-rule or
                # tiles-per-block sweep would silently have no baseline to
                # compare against. Opt-in (CG2D_REQUIRE_LOGITS=1) because the
                # cost is re-running finished work.
                print(f"[cg2d-v2] rerun {held} ({label}) -- ledger row exists but "
                      f"tile logits are missing", flush=True)
            if args.split == "kfold":
                rec = run_fold(blocks, samples, y, feats, held, args, cache, tr=tr_mask, te=te_mask)
            else:
                rec = run_fold(blocks, samples, y, feats, held, args, cache)
            if not rec:
                continue
            led.append(k, {"stage": LEDGER_NAME, "mode": args.mode, "target": args.target,
                           "n_chews": args.n_chews, "gap_ms": args.gap_ms,
                           "tile_stride": args.tile_stride, "seg_ms": list(args.seg_ms),
                           "normalize": args.normalize, "readout": args.readout,
                           "use_dt": not args.no_dt, "dim": args.dim, "hidden": args.hidden,
                           "dropout": args.dropout, "batch_size": args.batch_size, "lr": args.lr,
                           "max_epochs": args.max_epochs, "jepa_epochs": args.jepa_epochs,
                           "jepa_lr": args.jepa_lr, "mask_span": args.mask_span, "ema": args.ema,
                           "freeze": bool(args.freeze_encoder), "seed": args.seed,
                           "augment": bool(args.augment),
                           "augment_frac": args.augment_frac if args.augment else 0.0,
                           "augment_amp": args.augment_amp if args.augment else 0.0,
                           "augment_noise": args.augment_noise if args.augment else 0.0,
                           "augment_rot_deg": args.augment_rot_deg if args.augment else 0.0,
                           "split": args.split, "k": (args.k if args.split == "kfold" else None),
                           "warp": (args.warp if args.augment else 0.0),
                           "specaug": bool(args.specaug),
                           "specaug_time_frac": (args.specaug_time_frac if args.specaug else 0.0),
                           "specaug_chan_p": (args.specaug_chan_p if args.specaug else 0.0),
                           "grl": bool(args.grl),
                           "grl_lambda": (args.grl_lambda if args.grl else 0.0),
                           "grl_schedule": (bool(args.grl_schedule) if args.grl else False),
                           "intra_attn": bool(args.intra_attn),
                           "contrastive_epochs": (args.contrastive_epochs if args.mode == "contrastive" else 0),
                           "contrastive_temp": (args.contrastive_temp if args.mode == "contrastive" else 0.0),
                           "front": args.front, "bursts": bool(args.bursts),
                           # The stage-3 knobs. unit_key() has always HASHED
                           # these, so no two configurations ever collided --
                           # but the record did not STORE them, which is a
                           # different failure: an aggregator reading the
                           # record (web/bake_cg2d_results.py, this file's own
                           # report()) cannot tell `--cbam` or `--reps gaf mtf`
                           # apart from the plain run and silently merges four
                           # distinct configurations into one row. Recording
                           # them costs nothing and is the only thing that
                           # makes the ledger self-describing.
                           "cbam": bool(args.cbam), "backbone": args.backbone,
                           "reps": list(effective_reps(args)) if args.front == "2d_fusion" else None,
                           "cwt_scales": (args.cwt_scales if args.front == "cwt" else 0),
                           "mix": args.mix,
                           "mix_alpha": (args.mix_alpha if args.mix != "none" else 0.0),
                           # Same discipline for the 2026-08-15 additions.
                           "fusion": args.fusion,
                           "front_aux": (args.front_aux if args.fusion == "late" else None),
                           "dim_aux": (args.dim_aux if args.fusion == "late" else 0),
                           "augment_wander": (args.augment_wander if args.augment else 0.0),
                           # 2026-08-16 additions.
                           "dataset": args.dataset,
                           "vote_rule": args.vote_rule,
                           "freeze_epochs": args.freeze_epochs,
                           "warmup": args.warmup,
                           "contrastive_batch_size": (args.contrastive_batch_size
                                                      if args.mode == "contrastive" else 0),
                           "moco_queue": (args.moco_queue if args.mode == "contrastive" else 0),
                           "proj_dim": (args.proj_dim if args.mode == "contrastive" else 0),
                           "token_delta": bool(args.token_delta),
                           "rep_upsample": args.rep_upsample,
                           "contrastive_loss": (args.contrastive_loss
                                                if args.mode == "contrastive" else None),
                           "contrastive_wander": (args.contrastive_wander
                                                  if args.mode == "contrastive" else 0.0),
                           "val_participants": args.val_participants,
                           "early_stop_patience": (args.early_stop_patience if args.val_participants else 0),
                           "max_chews": (args.max_chews if (args.bursts or args.mode == "fcn") else 0),
                           "block_mode": args.block_mode, "block_chews": args.block_chews,
                           "burst_split": (args.burst_split if args.bursts else "truncate"),
                           "split_min_tail": (args.split_min_tail
                                              if args.burst_split == "drop_tail" else 0),
                           "split_density": (args.split_density
                                             if args.burst_split == "overlap_dense" else 0.0),
                           # 2026-08-26 axes. Recorded unconditionally (unlike
                           # unit_key's gating) because the RECORD has to be
                           # self-describing: an aggregator that cannot see
                           # `scale` merges a span run into the chew rows.
                           "stream": args.stream,
                           "anchor_device": (args.anchor_device if args.stream != "single" else None),
                           "scale": args.scale,
                           "scale_chews": (args.scale_chews if args.scale == "window" else 0),
                           "span_samples": (args.span_samples if args.scale != "chew" else 0),
                           "scale_resample": (args.scale_resample if args.scale != "chew" else None),
                           "pre_ops": list(PRE.parse(args.pre_ops)),
                           "image_ops": list(IMG.parse_ops(args.image_ops)),
                           "image_combine": args.image_combine,
                           "image_size": args.image_size,
                           "spec_kinds": (list(args.spec_kinds)
                                          if args.front in ("stft", "mel", "spec", "multigeom") else None),
                           "n_fft": (args.n_fft if args.front in ("stft", "mel", "spec", "multigeom") else 0),
                           "n_bands": (args.n_bands if args.front in ("mel", "spec") else 0),
                           "features": sorted(feats), "feature_label": label,
                           "timing_control": ctrl.get(held), **rec})
            print(f"[cg2d-v2] {held:8s} tile={rec['tile_metrics']['macro_f1']:.4f} "
                  f"block={rec['block_metrics']['macro_f1']:.4f} "
                  f"rec={rec.get('recording_metrics', {}).get('macro_f1', float('nan')):.4f} "
                  f"ctrl={ctrl.get(held, float('nan')):.4f} "
                  f"n_test={rec['n_test']}({rec['n_test_blocks']} blocks) {rec['seconds']:.0f}s "
                  f"f1_macro={rec['block_metrics']['macro_f1']:.4f}", flush=True)
    return report(args)


def report(args):
    led = L.Ledger(LEDGER_NAME, shard=args.shard)
    want = {"mode": args.mode, "target": args.target, "n_chews": args.n_chews,
            "gap_ms": args.gap_ms, "tile_stride": args.tile_stride,
            "normalize": args.normalize, "readout": args.readout, "use_dt": not args.no_dt,
            "dim": args.dim, "hidden": args.hidden, "dropout": args.dropout,
            "batch_size": args.batch_size, "lr": args.lr, "max_epochs": args.max_epochs,
            "seed": args.seed}
    if args.mode == "jepa":
        want.update({"jepa_epochs": args.jepa_epochs, "jepa_lr": args.jepa_lr,
                     "mask_span": args.mask_span, "ema": args.ema,
                     "freeze": bool(args.freeze_encoder)})
    # `split`/`k`/`augment*` are filtered separately, NOT folded into `want`:
    # the generic `r.get(k, v) == v` pattern above treats a record's absence of
    # a field as "matches whatever THIS query happens to be asking for". That
    # is backwards -- a record from before a field existed has one true fixed
    # value (loso, not augmented), regardless of which value the current
    # --report call happens to be querying for. Folding "augment" into `want`
    # this way previously meant an `--augment` report's `want["augment"]=True`
    # made old non-augmented records (missing the field) match as if they WERE
    # augmented -- confirmed: it silently pooled 10 augmented + 10 pre-augment
    # records into every one of the A-E augmented subset reports on 2026-08-13.
    recs = [r for r in led.records() if r.get("stage") == LEDGER_NAME
            and all(r.get(k, v) == v for k, v in want.items())
            and r.get("split", "loso") == args.split
            and r.get("k") == (args.k if args.split == "kfold" else None)
            and bool(r.get("augment", False)) == bool(args.augment)
            and r.get("augment_frac", 0.0) == (args.augment_frac if args.augment else 0.0)
            and r.get("augment_amp", 0.0) == (args.augment_amp if args.augment else 0.0)
            and r.get("augment_noise", 0.0) == (args.augment_noise if args.augment else 0.0)
            and r.get("augment_rot_deg", 0.0) == (args.augment_rot_deg if args.augment else 0.0)
            # Same fixed-legacy-default rule for the four invariance features:
            # a record written before they existed was, in fact, without them.
            and r.get("warp", 0.0) == (args.warp if args.augment else 0.0)
            and bool(r.get("specaug", False)) == bool(args.specaug)
            and r.get("specaug_time_frac", 0.0) == (args.specaug_time_frac if args.specaug else 0.0)
            and r.get("specaug_chan_p", 0.0) == (args.specaug_chan_p if args.specaug else 0.0)
            and bool(r.get("grl", False)) == bool(args.grl)
            and r.get("grl_lambda", 0.0) == (args.grl_lambda if args.grl else 0.0)
            and bool(r.get("grl_schedule", False)) == (bool(args.grl_schedule) if args.grl else False)
            and bool(r.get("intra_attn", False)) == bool(args.intra_attn)
            and r.get("contrastive_epochs", 0) == (args.contrastive_epochs if args.mode == "contrastive" else 0)
            and r.get("contrastive_temp", 0.0) == (args.contrastive_temp if args.mode == "contrastive" else 0.0)
            and _val_count(r) == args.val_participants
            and r.get("early_stop_patience", 0) == (args.early_stop_patience if args.val_participants else 0)
            and r.get("burst_split", "truncate") == (args.burst_split if args.bursts else "truncate")
            and r.get("split_min_tail", 0) == (args.split_min_tail
                                               if args.burst_split == "drop_tail" else 0)
            and r.get("split_density", 0.0) == (args.split_density
                                                if args.burst_split == "overlap_dense" else 0.0)
            and r.get("front", "cnn") == args.front
            and bool(r.get("bursts", False)) == bool(args.bursts)
            and r.get("max_chews", 0) == (args.max_chews if (args.bursts or args.mode == "fcn") else 0)
            and list(r.get("seg_ms", args.seg_ms)) == list(args.seg_ms)]
    # DEFECT 31 (found 2026-08-13, in code written during this audit): grouping
    # by `feature_label` alone pooled every `--features` run together, because
    # they all store the label "__default__". Five different channel subsets
    # were averaged into one row and printed as though they were one config.
    # The channel list is part of the configuration, so it must both FILTER
    # (for non-features modes, which carry no meaningful label) and GROUP.
    if args.mode != "features":
        want_f = sorted(args.features or C.feature_set("residual"))
        recs = [r for r in recs if sorted(r.get("features", [])) == want_f]
    if not recs:
        print("[cg2d-v2] no records yet"); return 0
    chance = 1.0 / len(C.target_classes(args.target))
    by = {}
    for r in recs:
        lab = r.get("feature_label", "__default__")
        if lab == "__default__":
            fl = sorted(r.get("features", []))
            lab = ",".join(fl) if len(fl) <= 6 else f"{len(fl)} channels"
        by.setdefault(lab, []).append(r)
    _bm = (f"blocks={args.block_mode}" if args.block_mode == "burst"
           else f"blocks={args.block_chews}chews")
    print(f"\n=== eating_classify ({args.mode}, {args.target}, {_bm}, "
          f"norm={args.normalize}, readout={args.readout}) ===")
    print("    tile = ONE CHEW · block = burst or --block-chews · recording = session")
    print(f"{'config':26s} {'tile':>7s} {'block':>7s} {'record':>7s} {'ctrl':>7s} "
          f"{'margin':>8s} {'folds':>6s} {'n/fold':>14s}")
    rows = []
    for label, rs in by.items():
        t = [r["tile_metrics"]["macro_f1"] for r in rs]
        bl = [r["block_metrics"]["macro_f1"] for r in rs]
        rc = [r.get("recording_metrics", {}).get("macro_f1", float("nan")) for r in rs]
        cc = [r["timing_control"] for r in rs if r.get("timing_control") is not None]
        n = [r["n_test"] for r in rs]
        wmean = float(np.average(t, weights=n))           # (10) size-weighted
        rows.append((label, float(np.mean(t)), float(np.mean(bl)),
                     float(np.mean(cc)) if cc else float("nan"),
                     float(np.nanmean(rc)) - (float(np.mean(cc)) if cc else 0.0),
                     len(rs), min(n), max(n), wmean, float(np.nanmean(rc))))
    # RANKED BY RECORDING LEVEL, the independent unit. Ranking by block or tile
    # would sort by resolution rather than by evidence.
    rows.sort(key=lambda r: -r[9])
    for lab, t, bl, cc, mg, nf, lo, hi, wm, rc in rows:
        print(f"{(lab if lab!='__default__' else '(default)'):26s} {t:7.4f} {bl:7.4f} {rc:7.4f} "
              f"{cc:7.4f} {mg:+8.4f} {nf:6d} {lo:6d}-{hi:<7d}")
    best = rows[0]
    print(f"\n[cg2d-v2] chance={chance:.3f}   timing-only control={best[3]:.4f}")
    print(f"[cg2d-v2] best by RECORDING-level macro-F1: {best[0]} = {best[9]:.4f} "
          f"(margin over control {best[4]:+.4f})")
    print(f"[cg2d-v2] tile (per chew) {best[1]:.4f} · block {best[2]:.4f} · "
          f"recording {best[9]:.4f} -- the same predictions at three resolutions")
    if best[4] <= 0:
        print("[cg2d-v2] *** THIS DOES NOT BEAT THE ZERO-PHYSIOLOGY CONTROL. "
              "No food signal is demonstrated. ***")
    print("[cg2d-v2] RECORDING-level is the honest metric. A tile is ONE CHEW and a block is a\n"
          "  burst (or --block-chews chews); ~390 chews and ~11.6 blocks share one recording's\n"
          "  participant, food, session and earring, so tile- and block-level n are RESOLUTION,\n"
          "  not independent evidence.")
    return 0


def build_parser():
    """The CLI, separated from main() so the ablation drivers in anvil/ can
    validate every configuration they intend to submit BEFORE submitting it.
    A flag typo used to surface as a dead array task after the queue wait."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="baseline",
                     choices=["baseline", "multiscale", "jepa", "features", "contrastive", "fcn"])
    ap.add_argument("--target", default="group", choices=list(C.TARGETS))
    ap.add_argument("--n-chews", type=int, default=14)
    ap.add_argument("--gap-ms", type=float, default=D.DEFAULT_GAP_MS)
    ap.add_argument("--tile-stride", type=int, default=None,
                     help="None = non-overlapping tiles. Smaller overlaps them and recovers the "
                          "~18%% of chews a non-overlapping tiling drops, at the cost of "
                          "non-disjoint samples.")
    ap.add_argument("--seg-ms", type=float, nargs="+", default=list(D.DEFAULT_SEG_MS),
                     help="temporal zooms. multiscale uses ALL of them as parallel branches; "
                          "every other mode uses the MIDDLE one.")
    ap.add_argument("--normalize", default="participant", choices=["global", "participant"],
                     help="per-participant z-scoring is legitimate per-user calibration and was "
                          "measured at +27%% relative macro-F1 in this repo's earlier work")
    ap.add_argument("--readout", default="attn", choices=["attn", "gru", "mamba"],
                     help="mamba = a selective state-space block over the chew sequence "
                          "(pure-PyTorch; mamba_ssm ships a CUDA-only kernel and cannot run here)")
    ap.add_argument("--no-dt", action="store_true", help="ablate the inter-chew interval input")
    ap.add_argument("--features", nargs="+", default=None,
                     help="default: the `residual` set, which measured best here (0.3684) -- NOT "
                          "stage1, which measured worst and is dominated by person/session nuisance")
    ap.add_argument("--feature-sets", nargs="+", default=["stage1", "motion", "residual", "raw_plus_residual", "all"],
                     choices=list(C.FEATURE_SETS))
    ap.add_argument("--singles", action="store_true",
                     help="features mode: evaluate each of the 30 raw channels ON ITS OWN, so a "
                          "subset can be assembled from measured per-channel value rather than "
                          "from the curated named sets.")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--jepa-epochs", type=int, default=40)
    ap.add_argument("--jepa-lr", type=float, default=1e-3)
    ap.add_argument("--mask-span", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="hold the pretrained encoder fixed during fine-tuning. "
                         "With --fusion late this freezes the OPTICAL branch only, "
                         "so the inertial branch and the head still train -- which "
                         "is the 'IMU as a complement to already-good optical "
                         "features' setup, not a frozen random branch.")
    ap.add_argument("--split", default="loso", choices=["loso", "kfold"],
                     help="loso = held-out participant (the honest evaluation). kfold = "
                          "participant-STRATIFIED k-fold over blocks (every participant's blocks "
                          "spread across all k folds, blocks never split across folds). kfold "
                          "does NOT hold out participants -- it exists to measure how much "
                          "participant-identity leakage is worth on this architecture, matching "
                          "the block-grouped-not-LOSO protocol found in results-shirley.")
    ap.add_argument("--k", type=int, default=5, help="folds for --split kfold")
    ap.add_argument("--augment", action="store_true",
                     help="expand the TRAIN split of every fold by --augment-frac with "
                          "amplitude-scaled / noised / rotated copies. Never touches the "
                          "held-out test split.")
    ap.add_argument("--augment-frac", type=float, default=0.5,
                     help="fraction of extra (augmented) rows to add to each fold's train split")
    ap.add_argument("--augment-amp", type=float, default=0.15,
                     help="amplitude scaling range is [1-x, 1+x], applied per channel")
    ap.add_argument("--augment-noise", type=float, default=0.05,
                     help="Gaussian noise std as a fraction of each augmented row's own channel std")
    ap.add_argument("--augment-rot-deg", type=float, default=20.0,
                     help="max rotation angle (deg) applied jointly to any acc/pos/jerk xyz triplet")
    ap.add_argument("--augment-wander", type=float, default=0.0,
                    help="baseline-wander augmentation: a slow drift across the "
                         "micro-window with amplitude up to this fraction of the "
                         "row's channel std, simulating the wearable shifting on "
                         "the skin. Needs --augment. 0 disables (the default, so "
                         "existing ledger rows are unaffected).")
    ap.add_argument("--warp", type=float, default=0.0,
                     help="FEATURE 2 (part): within-chew time warp, resampling each micro-window at "
                          "a rate in [1-warp, 1+warp]. Simulates faster/slower chewers. Applies to "
                          "--augment copies, and to the --mode contrastive views.")
    ap.add_argument("--specaug", action="store_true",
                     help="FEATURE 2: SpecAugment-style masking (contiguous chew-span mask + whole-"
                          "channel drop) applied post-normalization to the augmented copies only. "
                          "Expands the train split by --augment-frac on its own if --augment is off.")
    ap.add_argument("--specaug-time-frac", type=float, default=0.2,
                     help="fraction of a row's valid chews to zero as one contiguous span")
    ap.add_argument("--specaug-chan-p", type=float, default=0.2,
                     help="per-channel probability of dropping that channel entirely")
    ap.add_argument("--grl", action="store_true",
                     help="FEATURE 1: DANN. Adds a participant classifier behind a gradient-reversal "
                          "layer, so the encoder is penalised for retaining participant identity. "
                          "Requires a SeqClassifier mode (baseline/jepa/contrastive), not multiscale.")
    ap.add_argument("--grl-lambda", type=float, default=1.0,
                     help="gradient-reversal strength (the DANN ramp scales up to this)")
    ap.add_argument("--no-grl-schedule", dest="grl_schedule", action="store_false",
                     help="hold --grl-lambda constant instead of ramping it in with the standard "
                          "DANN 2/(1+exp(-10p))-1 schedule")
    ap.set_defaults(grl_schedule=True)
    ap.add_argument("--intra-attn", action="store_true",
                     help="FEATURE 3: self-attention over the within-chew sample axis before the "
                          "average pool, so the model picks WHERE in the micro-window to look.")
    ap.add_argument("--contrastive-epochs", type=int, default=40,
                     help="--mode contrastive: SimCLR pretraining epochs before supervised fine-tuning")
    ap.add_argument("--contrastive-temp", type=float, default=0.2,
                     help="--mode contrastive: NT-Xent temperature")
    ap.add_argument("--front", default="cnn",
                     choices=["cnn", "minirocket", "scattering", "gaf",
                              "2d_fusion", "cwt", "mtf", "rp",
                              "stft", "mel", "spec", "multigeom"],
                     help="per-chew front-end. cnn = the learned 1D conv trunk (default). "
                          "minirocket/scattering replace it with a DETERMINISTIC transform plus one "
                          "projection, so there are no learned filters to memorise a participant with. "
                          "gaf turns each micro-window into a Gramian Angular Field image and reads it "
                          "with a small 2D CNN. 2d_fusion stacks THREE mathematically different 2-D "
                          "views as image channels -- GAF (correlation), MTF (transition statistics) "
                          "and a recurrence plot (phase-space geometry) -- so a 2-D CNN sees a genuine "
                          "multi-channel image rather than one matrix in fake RGB. cwt is a Morlet "
                          "scalogram, which unlike an STFT adapts its resolution per frequency. "
                          "mtf/rp are the single-representation ablations of 2d_fusion. "
                          "stft/mel/spec are TIME-FREQUENCY fronts and only mean anything on a "
                          "window long enough to resolve a spectrum -- use them with --scale window "
                          "or --scale span, which is what they were added for. multigeom runs a "
                          "(time,time) front and a (freq,time) front side by side and concatenates "
                          "their EMBEDDINGS, which is the only sound way to combine two geometries.")
    ap.add_argument("--reps", nargs="+", default=None,
                     choices=["gaf", "gaf_diff", "mtf", "rp"],
                     help="--front 2d_fusion: which representations to stack as image channels "
                          "(default gaf mtf rp). This is the leave-one-out ablation of the fusion "
                          "idea -- if `--reps gaf mtf` matches all three, the recurrence plot is "
                          "not carrying anything.")
    ap.add_argument("--cbam", action="store_true",
                     help="insert a Convolutional Block Attention Module after each conv stage of a "
                          "2-D front: a channel gate (which representation/band matters for this "
                          "chew) and a spatial gate (where in the matrix). ~150 params per stage. "
                          "Ignored by --front cnn/minirocket/scattering/gaf.")
    ap.add_argument("--backbone", default=None,
                     choices=["mobilenet_v3_small", "convnext_tiny"],
                     help="read the generated 2-D images with a PRETRAINED torchvision backbone "
                          "instead of the small trunk. Downloads ImageNet weights on first use, so "
                          "it fails on an offline node; images are resampled to 64x64 because a "
                          "24x24 GAF is too small for five downsampling stages.")
    ap.add_argument("--cwt-scales", type=int, default=32,
                     help="--front cwt: number of Morlet scales (the image's height)")
    ap.add_argument("--vote-rule", default="mean", choices=list(D.VOTE_RULES),
                    help="how per-tile logits become ONE block prediction. `mean` "
                         "(default) averages pre-softmax logits, so one outlier "
                         "burst can carry a block. `hard` is a majority vote over "
                         "tile argmaxes -- the block must be won consistently, not "
                         "loudly. `median` and `trimmed` sit between.")
    ap.add_argument("--dataset", default="v1", choices=["v1", "v2"],
                    help="block source. `v1` (default) is session_dataset.txt. "
                         "`v2` is session_dataset_v2 -- the same 10 participants "
                         "re-processed with both earrings TIME-ALIGNED (tap-derived "
                         "offset + measured L/R lag). v2 predates add_filter.py, so "
                         "the filtered/residual PPG channels do not exist there and "
                         "requesting one is an error rather than a column of zeros.")
    ap.add_argument("--token-delta", action="store_true",
                    help="append the first difference of the chew-embedding "
                         "sequence (E_t - E_{t-1}) to the readout input, so the "
                         "RATE the bolus changes is a first-class feature rather "
                         "than something the GRU has to infer. Masked at position "
                         "0 and across padding.")
    ap.add_argument("--block-mode", default="burst", choices=list(D.BLOCK_MODES),
                    help="what a BLOCK is. `burst` = one chewing burst (cut by "
                         "--max-chews/--burst-split when it runs long). `chews` = a "
                         "fixed run of --block-chews consecutive chews inside a burst. "
                         "A TILE is always one chew; blocks pool tiles, recordings "
                         "pool blocks.")
    ap.add_argument("--block-chews", type=int, default=0,
                    help="chews per block when --block-mode chews. 10 chews at "
                         "--block-chews 2 gives 5 blocks.")
    ap.add_argument("--burst-split", default="truncate", choices=list(D.SPLIT_MODES),
                    help="what to do with a burst longer than --max-chews. The "
                         "default 'truncate' keeps the first --max-chews and DROPS "
                         "the rest -- 33.7%% of every chew recorded, at the default "
                         "32. The others cut the burst into several rows instead: "
                         "'drop_tail' packs from the front and pads a final short "
                         "window (see --split-min-tail); 'anchor_end' anchors the "
                         "last window to the burst end so the overlap lands there; "
                         "'overlap_even' spreads that same overlap across every "
                         "junction; 'gaps_even'/'gaps_end' instead use one fewer "
                         "window, so every row is full and the leftover chews are "
                         "skipped -- spread out, or in one gap before the last row; "
                         "'overlap_dense' adds windows beyond full coverage (see "
                         "--split-density). Every mode changes the sampling scheme, "
                         "hence the timing control -- read the margin, not the score.")
    ap.add_argument("--split-min-tail", type=int, default=1,
                    help="--burst-split drop_tail only: keep the short final window "
                         "when it holds at least this many chews, else discard it. "
                         "1 (default) keeps every tail, giving 100%% coverage at "
                         "31%% padding; 8 gives 98.4%% at 24.9%%, LESS padding than "
                         "truncate with 1.48x the chews; 32 discards every tail. "
                         "One knob spanning pad-everything to drop-everything.")
    ap.add_argument("--split-density", type=float, default=1.0,
                    help="--burst-split overlap_dense only: window count multiplier "
                         "over full coverage, k = max(ceil(L/W), round(d*L/W)). "
                         "1.0 reduces to overlap_even; 2.0 doubles the rows and the "
                         "duplication (67%% of chews seen twice or more). Floored at "
                         "ceil so it can never silently truncate.")
    ap.add_argument("--rep-upsample", type=int, default=0,
                    help="cubic-interpolate the micro-window to this many samples "
                         "BEFORE building the 2-D image. At --seg-ms 250 / 50 Hz "
                         "the window is 12 samples, so the image is 12x12 and the "
                         "trunk's last conv sees 3x3; 48 gives it 12x12. Adds no "
                         "information. 0 (default) disables. 2-D rep fronts only.")
    ap.add_argument("--contrastive-loss", default="simclr", choices=["simclr", "supcon"],
                    help="`simclr` (default) pulls two views of the SAME burst "
                         "together; `supcon` pulls together every burst sharing a "
                         "food label in the batch. Only with --mode contrastive.")
    ap.add_argument("--contrastive-batch-size", type=int, default=0,
                    help="batch size for the CONTRASTIVE phase only; 0 (default) "
                         "reuses --batch-size. In NT-Xent the batch IS the negative "
                         "pool -- at 64 an anchor has 126 negatives -- and the "
                         "fine-tuning batch has no reason to be the same number.")
    ap.add_argument("--moco-queue", type=int, default=0,
                    help="extra NT-Xent negatives from a FIFO of past embeddings, "
                         "decoupling the negative pool from the batch. 0 disables. "
                         "Ignored by --contrastive-loss supcon, whose positives are "
                         "label-defined and would need labels queued too.")
    ap.add_argument("--proj-dim", type=int, default=0,
                    help="projection-head output width for the contrastive phase; "
                         "0 (default) keeps ProjectionHead's own default.")
    ap.add_argument("--freeze-epochs", type=int, default=0,
                    help="fine-tune with the pretrained encoder FROZEN for this many "
                         "epochs, then unfreeze. 0 (default) trains it throughout. "
                         "Distinct from --freeze-encoder, which never unfreezes.")
    ap.add_argument("--warmup", type=float, default=0.3,
                    help="OneCycleLR pct_start for the fine-tuning schedule. Was "
                         "hard-coded at 0.3 and never varied, and an lr/warmup "
                         "interaction is what collapsed the food-video transformer "
                         "earlier in this project.")
    ap.add_argument("--contrastive-wander", type=float, default=0.0,
                    help="baseline-drift amplitude in the contrastive VIEWS "
                         "(coupling invariance). Distinct from --augment-wander, "
                         "which augments the supervised training copies.")
    ap.add_argument("--fusion", default="early", choices=["early", "late"],
                    help="how multi-modal channels are combined. `early` (default) "
                         "stacks every channel on one encoder's channel axis -- with "
                         "--front 2d_fusion that is C*3 image channels through one CNN. "
                         "`late` gives each modality its own front and readout and "
                         "concatenates the pooled embeddings, so the head weights them "
                         "instead of the first conv layer. No effect on a single-modality "
                         "channel list.")
    ap.add_argument("--front-aux", default="cnn",
                    help="front for the INERTIAL branch under --fusion late. Default "
                         "`cnn`: the lightweight 1-D trunk, because on 10 participants "
                         "the accelerometer is a confirmation channel, not a second "
                         "full model.")
    ap.add_argument("--dim-aux", type=int, default=0,
                    help="width of the inertial branch under --fusion late. "
                         "0 (default) means --dim // 2.")
    ap.add_argument("--mix", default="none", choices=["none", "mixup", "cutmix"],
                     help="augment in the IMAGE domain, train split only. mixup interpolates two "
                          "samples' 2-D representations and their labels; cutmix pastes a patch of "
                          "one into the other and mixes labels by the pasted area. Both target the "
                          "LOSO gap by smoothing decision boundaries so a single dominant "
                          "per-participant texture cannot carry a prediction. Requires a 2-D front.")
    ap.add_argument("--mix-alpha", type=float, default=0.2,
                     help="Beta(alpha, alpha) parameter for --mix. 0.2 is mild (lambda near 0 or 1), "
                          "1.0 is uniform mixing.")
    ap.add_argument("--bursts", action="store_true",
                     help="use WHOLE BURSTS instead of fixed-size tiles (pad-and-mask). Removes the "
                          "arbitrary --n-chews and the ~18%% of chews the non-overlapping tiling drops "
                          "as sub-tile remainders; bursts are padded to --max-chews and the existing "
                          "`valid` mask handles the ragged shape.")
    ap.add_argument("--max-chews", type=int, default=64,
                     help="--bursts: pad/truncate bursts to this many chews")
    ap.add_argument("--max-signal-len", type=int, default=4096,
                     help="--mode fcn: cap on a burst's raw signal length in samples (50 Hz)")
    ap.add_argument("--val-participants", type=int, default=0,
                     help="FINDING 27: hold out this many TRAINING participants as a validation "
                          "split and restore the best-scoring checkpoint. Split is BY PARTICIPANT, "
                          "never by random tile -- tiles of one block share participant/food/session/"
                          "earring, so a random split makes validation a near-duplicate of training. "
                          "0 (default) keeps the old fixed-budget behaviour.")
    ap.add_argument("--early-stop-patience", type=int, default=0,
                     help="stop after this many epochs with no validation improvement. 0 (default) "
                          "runs the full budget and restores the best checkpoint, which keeps "
                          "OneCycleLR's schedule intact and yields the whole validation curve.")
    # -----------------------------------------------------------------------
    # 2026-08-26: the three search axes this package was missing.
    #
    #   --stream        WHICH EARRINGS a row is built from      (pairing.py)
    #   --scale         WHAT EXTENT one image covers            (context.py)
    #   --pre-ops       what the 1-D window looks like first    (presig.py)
    #   --image-*       what the 2-D image looks like after     (imageops.py)
    #
    # Every one of them defaults to the pre-existing behaviour, and `unit_key`
    # adds them to the hash only when non-default, so no published ledger row
    # changes its key.
    # -----------------------------------------------------------------------
    ap.add_argument("--stream", default="single", choices=list(PAIR.STREAMS),
                     help="which earrings one row is built from. single (default) = the "
                          "historical path, 120 recordings, one ear each. stack = 60 paired "
                          "recordings carrying both ears' channels. cross = 60 recordings of "
                          "CROSS-EAR channels only (the rigid-body decomposition of the two "
                          "accelerometers, the bilateral PPG asymmetry, the rolling agreement "
                          "between the ears) -- quantities a single earring cannot construct. "
                          "both = stack + cross. NOTE a paired stream has 60 recordings, not "
                          "120, so its score is not directly comparable to a single one.")
    ap.add_argument("--anchor-device", default="L", choices=["L", "R"],
                     help="which ear owns a paired row. Its chew annotation is the ground "
                          "truth the bursts are cut on and the clock the partner is resampled "
                          "onto, so this is a real choice, not bookkeeping.")
    ap.add_argument("--cross-channels", nargs="+", default=None,
                     choices=list(PAIR.CROSS_CHANNELS),
                     help="restrict --stream cross/both to these cross-ear channels "
                          "(default: all of them).")
    ap.add_argument("--scale", default="chew", choices=list(CTX.SCALES),
                     help="what ONE image covers. chew (default) = one image per chew from its "
                          "own micro-window, the historical path. window = one image per run of "
                          "--scale-chews chews, built from the contiguous signal spanning them. "
                          "span = ONE image for the whole block, first chew to last. The last two "
                          "are what make a spectrogram meaningful and are how 'the pattern changes "
                          "as chews accumulate' becomes a testable representation rather than an "
                          "observation.")
    ap.add_argument("--scale-chews", type=int, default=4,
                     help="chews per image at --scale window.")
    ap.add_argument("--span-samples", type=int, default=CTX.DEFAULT_SPAN_SAMPLES,
                     help="fixed width every span/window image is resampled to. This is the "
                          "image side length for the (time,time) fronts, so it is quadratic in "
                          "cost -- 128 gives a 128x128 image per channel per token.")
    ap.add_argument("--scale-resample", default="stretch", choices=list(CTX.RESAMPLE_MODES),
                     help="stretch (default) puts every image in CHEW-RELATIVE time, so a fast "
                          "and a slow chewer are comparable and absolute rate leaves the image "
                          "(it survives in dt). crop keeps real time and truncates long spans.")
    ap.add_argument("--pre-ops", default="",
                     help="comma-separated 1-D ops applied to each window BEFORE the 2-D "
                          "encoding, e.g. 'detrend,diff'. GAF and RP are invariant to a "
                          "per-window affine map and MTF to any monotone one, so this is the "
                          "only way amplitude/trend/derivative structure can reach them. "
                          f"Available: {', '.join(sorted(PRE.OPS))}.")
    ap.add_argument("--image-ops", default="",
                     help="comma-separated ops applied to each 2-D image before the CNN, e.g. "
                          "'minmax,sobel'. Available: {}.".format(", ".join(sorted(IMG.IMAGE_OPS))))
    ap.add_argument("--image-combine", default="concat", choices=list(IMG.COMBINE_RULES),
                     help="how the representations are put together. concat (default) keeps them "
                          "as separate channels; sum/mean/max treat them as noisy views of one "
                          "surface; prod is a soft AND (a pixel survives only where every "
                          "representation agrees); learned gives the model one softmaxed scalar "
                          "per representation, initialised at mean.")
    ap.add_argument("--image-size", type=int, default=0,
                     help="resize every image to this square. 0 = native. Needed at --scale span, "
                          "where a 128-sample window would otherwise give a 128x128 GAF per "
                          "channel.")
    ap.add_argument("--spec-kinds", nargs="+", default=["stft"], choices=["stft", "mel", "cwt"],
                     help="which time-frequency representations --front spec stacks. The FIRST "
                          "one's frequency resolution is the grid the others are resized onto.")
    ap.add_argument("--n-fft", type=int, default=32, help="STFT window, in samples.")
    ap.add_argument("--n-bands", type=int, default=16,
                     help="triangular bands for --front mel. Spacing is LINEAR, not mel: a mel "
                          "curve models human hearing and has no business on a 25 Hz Nyquist.")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--device-torch", default=DEVICE)
    # --- episodic (ProtoNet) fine-tuning, cross-person episodes -------------
    # Default 0 = the stage that does not exist, so every key ever recorded is
    # unchanged (see unit_key's non-default gating rule).
    ap.add_argument("--meta-epochs", type=int, default=0,
                    help="episodic fine-tune passes after supervised training "
                         "(0 = off). Support and query participants are always "
                         "disjoint; see _meta_episodic for why.")
    ap.add_argument("--meta-episodes", type=int, default=20,
                    help="cross-person episodes per meta epoch")
    ap.add_argument("--meta-shot", type=int, default=2,
                    help="support BLOCKS per class per episode")
    ap.add_argument("--meta-query", type=int, default=4,
                    help="query BLOCKS per class per episode")
    ap.add_argument("--meta-lr", type=float, default=1e-4)
    ap.add_argument("--participants", nargs="+", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    return ap


def parse_args(argv=None):
    """Parse and apply every cross-flag guard. Raises SystemExit on a bad combo,
    exactly as the CLI does, which is what makes it usable as a validator."""
    ap = build_parser()
    args = ap.parse_args(argv)
    # Fail loudly on combinations that would otherwise run and quietly mean
    # something other than what was asked for.
    if args.grl and args.mode == "multiscale":
        ap.error("--grl needs a SeqClassifier mode (baseline/jepa/contrastive); "
                 "MultiScaleChewNet has its own head and no domain branch")
    if args.moco_queue and args.contrastive_loss == "supcon":
        ap.error("--moco-queue adds unlabelled negatives, but supcon decides "
                 "positive-vs-negative FROM the label, so a queued embedding "
                 "whose label is unknown cannot be placed. Use --contrastive-loss "
                 "simclr with the queue, or drop the queue.")
    if (args.contrastive_batch_size or args.moco_queue or args.proj_dim) \
            and args.mode != "contrastive":
        ap.error("--contrastive-batch-size / --moco-queue / --proj-dim apply to the "
                 f"contrastive phase; got --mode {args.mode}.")
    if args.freeze_epochs and args.freeze_encoder:
        ap.error("--freeze-epochs unfreezes partway through; --freeze-encoder never "
                 "unfreezes. Pick one.")
    if args.freeze_epochs and args.mode not in ("jepa", "contrastive"):
        ap.error("--freeze-epochs is about holding a PRETRAINED encoder fixed for "
                 f"the first epochs; --mode {args.mode} has nothing pretrained.")
    if not 0.0 < args.warmup < 1.0:
        ap.error(f"--warmup is OneCycleLR's pct_start and must be in (0, 1); got {args.warmup}")
    if args.grl and args.freeze_encoder:
        ap.error("--grl with --freeze-encoder is a no-op adversary: a frozen encoder receives no "
                 "gradient, so reversing that gradient changes nothing")
    if args.grl and args.split == "kfold":
        ap.error("--grl with --split kfold is incoherent: every participant appears in both splits, "
                 "so there is no held-out domain to generalise to")
    if args.mode == "fcn":
        # BurstFCN has its own head and no per-chew tensor, so the chew-level
        # features simply do not apply to it. Silently ignoring them would be
        # worse than refusing: the ledger would record augment=True on a run
        # where nothing was augmented.
        bad = [n for n, v in (("--augment", args.augment), ("--specaug", args.specaug),
                              ("--grl", args.grl), ("--intra-attn", args.intra_attn)) if v]
        if bad:
            ap.error(f"--mode fcn does not use per-chew tensors, so {', '.join(bad)} "
                     "cannot apply; drop them rather than recording a flag that did nothing")
        if args.front != "cnn":
            ap.error("--mode fcn has no per-chew front-end; --front applies to tokenized modes only")
    if args.mode == "multiscale" and args.front != "cnn":
        # The deterministic front-ends are fitted/sized for ONE window width,
        # but multiscale's whole point is branches at different widths. One
        # featurizer cannot serve all three, and three would need three fits.
        ap.error("--mode multiscale needs --front cnn: a deterministic front-end is built for a "
                 "single window width, and multiscale's branches have different ones")
    if args.front != "cnn" and args.intra_attn:
        ap.error("--intra-attn applies to the conv front-end's time axis; it has no meaning with "
                 f"--front {args.front} (which has no conv time axis to attend over)")
    if args.bursts and args.tile_stride is not None:
        ap.error("--bursts and --tile-stride are mutually exclusive: bursts are not tiled")
    if args.fusion == "late" and args.front_aux in ("minirocket", "scattering"):
        # These two are not encoder fronts at all: run() pre-transforms the whole
        # fold through them ONCE and rewrites c_eff/seg_eff, and MiniRocket's
        # biases are quantiles fitted on the train split. A branch-local copy
        # inside LateFusionSeqEncoder would never be fitted and would raise on
        # its first forward. Rejected here rather than at that forward.
        ap.error(f"--front-aux {args.front_aux} is a deterministic front-end that is "
                 f"pre-transformed once per fold, so it cannot live inside a late-fusion "
                 f"branch. Use --front-aux cnn/gaf/mtf/rp/cwt/2d_fusion.")
    if args.fusion == "late" and args.front in ("minirocket", "scattering"):
        ap.error(f"--front {args.front} is pre-transformed once per fold and cannot be a "
                 f"late-fusion branch either; --fusion late needs an in-encoder front.")
    if args.dataset == "v2":
        from data_v2_loader import SAFE_FEATURES
        bad = [f for f in (args.features or []) if f not in SAFE_FEATURES]
        if bad:
            # session_dataset_v2 predates add_filter.py, so the wander- and
            # heartbeat-removed columns and everything derived from them do not
            # exist in it. The loader zero-fills them, and a zero channel trains
            # perfectly happily while meaning nothing -- exactly the kind of
            # silent-null this package keeps finding. Refuse instead.
            ap.error(f"--dataset v2 does not carry {', '.join(sorted(bad))}: that "
                     f"re-processing predates add_filter.py, so those columns are "
                     f"zero-filled rather than absent. Safe channels are "
                     f"{', '.join(sorted(SAFE_FEATURES))}.")
    if args.rep_upsample and args.front not in ("2d_fusion", "mtf", "rp"):
        # Only Rep2DFront resamples. `gaf` is deliberately frozen at GAFEncoder
        # so its published ledger rows stay comparable, `cwt` builds a
        # (scales x time) image where stretching time means something different,
        # and cnn/minirocket/scattering never build an image at all. Silently
        # ignoring the flag would put `rep_upsample: 48` in the ledger for a run
        # that did no such thing.
        ap.error(f"--rep-upsample applies to the 2-D representation fronts "
                 f"(2d_fusion / mtf / rp); --front {args.front} does not build one "
                 f"from a resampled window.")
    # ---- 2026-08-26 axes: the same fail-loudly discipline ------------------
    _IMAGE_FRONTS = ("2d_fusion", "mtf", "rp", "cwt", "stft", "mel", "spec", "multigeom")
    try:
        PRE.parse(args.pre_ops)
    except ValueError as e:
        ap.error(str(e))
    try:
        IMG.parse_ops(args.image_ops)
    except ValueError as e:
        ap.error(str(e))
    if (args.image_ops or args.image_combine != "concat" or args.image_size) \
            and args.front not in _IMAGE_FRONTS:
        # A front that never builds an image cannot apply an image op, and
        # recording `image_ops: [sobel]` for a run that did nothing of the kind
        # is the exact failure the `reps`/`cbam` note above was written about.
        ap.error(f"--image-ops / --image-combine / --image-size need a front that builds "
                 f"an image ({', '.join(_IMAGE_FRONTS)}); got --front {args.front}.")
    if args.image_combine == "rgb":
        n_planes = (len(args.reps or ("gaf", "mtf", "rp")) if args.front in ("2d_fusion", "multigeom")
                    else len(args.spec_kinds) if args.front == "spec" else 1)
        if n_planes != 3:
            ap.error(f"--image-combine rgb means 'these three ARE the colour planes of one "
                     f"picture' and needs exactly 3 representations; this front supplies "
                     f"{n_planes}.")
    if args.scale != "window" and args.scale_chews != 4:
        ap.error("--scale-chews sets how many chews one image covers and applies to "
                 f"--scale window only; got --scale {args.scale}.")
    if args.scale == "chew" and (args.span_samples != CTX.DEFAULT_SPAN_SAMPLES
                                 or args.scale_resample != "stretch"):
        ap.error("--span-samples / --scale-resample describe a span image; --scale chew "
                 "builds its window from --seg-ms instead.")
    if args.scale != "chew" and args.mode == "multiscale":
        # build_scaled_views collapses seg_ms to ONE view at these scales, so
        # the three branches would receive identical tensors and the run would
        # report a fusion result that is one branch measured three times.
        ap.error("--mode multiscale varies --seg-ms per branch, but --scale window/span "
                 "defines its window by chew boundaries and ignores --seg-ms. The three "
                 "branches would be identical. Use --scale chew, or a single-branch mode.")
    if args.scale != "chew" and args.mode == "fcn":
        ap.error("--mode fcn reads the burst's raw signal directly and never tokenizes, "
                 "so --scale (which decides what ONE TOKEN covers) does not apply.")
    if args.stream != "single" and args.dataset == "v2":
        ap.error("--stream pairs the two earrings by (participant, food) in the block "
                 "cache; the v2 loader is a different table and has not been checked "
                 "against that pairing. Use --dataset v1.")
    if args.cross_channels and args.stream not in ("cross", "both"):
        ap.error(f"--cross-channels restricts the cross-ear channel list and needs "
                 f"--stream cross or --stream both; got --stream {args.stream}.")
    if args.contrastive_loss != "simclr" and args.mode != "contrastive":
        ap.error(f"--contrastive-loss {args.contrastive_loss} only has an effect "
                 f"with --mode contrastive; got --mode {args.mode}.")
    if args.contrastive_wander and args.mode != "contrastive":
        ap.error("--contrastive-wander augments the contrastive VIEWS and needs "
                 "--mode contrastive. For the supervised copies use "
                 "--augment --augment-wander.")
    if args.fusion == "late" and args.mix != "none":
        # Only the PRIMARY front is given the MixState -- two fronts sharing one
        # would each overwrite the other's (perm, lambda) and `_fit` would read
        # whichever wrote last, against labels mixed by the other. But with a
        # null state `mix_images` no-ops, so the aux branch sees UNMIXED images
        # while the loss expects the blended label: half the model is trained
        # against a target that does not describe its input. Rejected rather
        # than half-applied, because the ledger would record `mix: cutmix` for a
        # run in which only one branch was mixed.
        ap.error(f"--mix {args.mix} cannot be combined with --fusion late: the mix "
                 f"state belongs to one front, so the inertial branch would be "
                 f"unmixed while its label was mixed. Use image mixing with early "
                 f"fusion, or the 1-D augmentations (--augment/--warp/"
                 f"--augment-wander) with late fusion.")
    if args.fusion == "late" and args.mode not in ("baseline", "contrastive"):
        # These modes do not USE the encoder built for them. `--mode jepa` then
        # does `enc = jepa.context`, replacing it with ChewJEPA's own
        # early-fusion ChewSeqEncoder; `multiscale` builds MultiScaleChewNet and
        # `fcn` builds BurstFCN, neither of which touches `enc` at all. In every
        # case the run would train EARLY fusion while the ledger recorded
        # `fusion: late` -- a silently wrong row, which is worse than a crash.
        # `contrastive` is allowed because it pretrains the very encoder it was
        # handed and keeps it.
        ap.error(f"--fusion late has no effect under --mode {args.mode}: that mode "
                 f"builds its own encoder, so the run would be early fusion recorded "
                 f"as late. Use --mode baseline or --mode contrastive.")
    if args.mix != "none" and args.front not in _2D_FRONTS:
        ap.error(f"--mix {args.mix} operates on the 2-D image a front generates; "
                 f"--front {args.front} produces no image. Use --front "
                 f"{'/'.join(_2D_FRONTS)}.")
    if args.cbam and args.front not in _2D_FRONTS:
        ap.error(f"--cbam applies to the 2-D conv trunk; --front {args.front} has none. "
                 f"(--front gaf is deliberately frozen at its published architecture; "
                 f"use --front 2d_fusion for the CBAM path.)")
    if args.backbone and args.front not in _2D_FRONTS:
        ap.error(f"--backbone reads a 2-D image; --front {args.front} produces none.")
    if args.burst_split != "truncate" and not (args.bursts or args.mode == "fcn"):
        ap.error(f"--burst-split {args.burst_split} splits a burst that is longer "
                 f"than --max-chews, but without --bursts the sampler emits fixed "
                 f"{args.n_chews}-chew tiles and never sees a whole burst. Add "
                 f"--bursts, or use --tile-stride to overlap tiles instead.")
    if args.split_min_tail != 1 and args.burst_split != "drop_tail":
        ap.error(f"--split-min-tail applies to --burst-split drop_tail; "
                 f"{args.burst_split} has no short tail to keep or discard.")
    if args.split_density != 1.0 and args.burst_split != "overlap_dense":
        ap.error("--split-density applies to --burst-split overlap_dense only.")
    # ---- PATHS THAT HAVE NO PER-CHEW FORWARD --------------------------------
    # This package predicts one label per CHEW. MultiScaleChewNet, BurstFCN and
    # LateFusionSeqEncoder all own their own reduction and emit one vector per
    # sample, and the DANN branch is attached to the pooled feature. None of
    # them can produce a (B, T, C) tensor without being rewritten. They REFUSE
    # rather than fall back, because a silent fallback would publish
    # old-hierarchy numbers under the new column names -- the exact class of
    # error this revision exists to remove.
    if args.mode in ("multiscale", "fcn"):
        ap.error(f"--mode {args.mode} has no per-chew output and is not supported by "
                 f"eating_classify's tile=chew hierarchy. Use baseline, contrastive "
                 f"or jepa, or port the model to emit (B, T, C).")
    if getattr(args, "fusion", "early") == "late":
        ap.error("--fusion late has no per-chew output (LateFusionSeqEncoder pools "
                 "each branch before fusing). Not supported by the tile=chew hierarchy.")
    if args.grl:
        ap.error("--grl attaches its domain head to the POOLED feature, which the "
                 "per-chew path never forms. Not supported by the tile=chew hierarchy.")
    if args.block_mode == "chews" and args.block_chews < 1:
        ap.error("--block-mode chews requires --block-chews N (N >= 1)")
    if args.block_mode == "burst" and args.block_chews:
        ap.error("--block-chews only applies to --block-mode chews")
    if args.tile_stride:
        ap.error("--tile-stride described overlapping TILES, which no longer exist: "
                 "a tile is one chew. Use --block-mode chews with --block-chews.")
    if not 1 <= args.split_min_tail <= args.max_chews:
        ap.error(f"--split-min-tail must be in [1, --max-chews={args.max_chews}]; "
                 f"a remainder is always shorter than the window.")
    if args.split_density < 1.0:
        ap.error("--split-density below 1.0 would ask for fewer windows than full "
                 "coverage; use --burst-split gaps_even to drop chews on purpose.")
    if args.reps and args.front != "2d_fusion":
        ap.error(f"--reps chooses which representations 2d_fusion stacks; --front "
                 f"{args.front} has a fixed representation. For a single one use "
                 f"--front mtf / --front rp / --front gaf.")
    if args.max_chews < 2:
        ap.error("--max-chews must be >= 2")
    if not 0.0 <= args.specaug_chan_p < 1.0:
        ap.error("--specaug-chan-p must be in [0, 1)")
    if args.warp < 0 or args.warp >= 1:
        ap.error("--warp must be in [0, 1)")
    return args


def main():
    args = parse_args()
    return report(args) if args.report else run(args)


if __name__ == "__main__":
    sys.exit(main())

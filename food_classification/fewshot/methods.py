"""The adaptation methods. Each one turns a query set into logits.

EVERY METHOD RETURNS LOGITS FOR THE SAME QUERY ROWS, so `scoring.py` pools and
scores them identically and the only thing that differs between two rows of the
final table is the adaptation. `base` -- the unadapted model -- is a method like
any other, evaluated on the identical query set rather than on a whole fold, so
"few-shot minus base" is a paired difference and not two experiments.

THREE FAMILIES, and the difference between them is what they cost the user:

  LABELLED (needs the held-out person to label k chews per food)
      proto_*, maha, knn, linprobe*, bias, temp_bias, head_ft
  UNLABELLED / transductive (needs only the person's unlabelled chews)
      center_qry, zscore_qry, coral, tent, pseudo
  NEITHER
      base

The unlabelled family is the one worth wanting: it deploys without asking
anyone to label their dinner. It is also transductive -- it reads the held-out
person's unlabelled data -- which is a real deployment mode (the app has the
recording) but must be reported as such, exactly as the eating_or_not suite
reports per-wearer normalisation.

HYPER-PARAMETERS ARE FIXED A PRIORI, never chosen on the query. With k as low as
1 there is nothing to hold out inside the support, so a per-episode search would
be selection on the test set -- the failure mode the eating_or_not suite
measured at -0.045 on ensembles and -0.020 on per-fold selection. `run.py`
additionally reports an `oracle` variant that DOES pick the best grid point per
episode, labelled as such, purely to bound what a perfect selector could buy.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _protos(emb: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """(C, D) class means. A class absent from the support gets -inf downstream."""
    mu = np.full((n_classes, emb.shape[1]), np.nan)
    for c in range(n_classes):
        m = y == c
        if m.any():
            mu[c] = emb[m].mean(0)
    return mu


def _dist_logits(q: np.ndarray, mu: np.ndarray, metric: str, scale: float) -> np.ndarray:
    ok = ~np.isnan(mu).any(1)
    out = np.full((len(q), len(mu)), -1e9)
    M = mu[ok]
    if metric == "l2":
        d = ((q[:, None, :] - M[None]) ** 2).sum(-1)
        out[:, ok] = -d / max(scale, EPS)
    elif metric == "cos":
        qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), EPS)
        mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), EPS)
        out[:, ok] = (qn @ mn.T) / max(scale, EPS)
    else:
        raise ValueError(metric)
    return out


def _shrunk_cov(x: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    c = np.cov(x, rowvar=False)
    return (1 - alpha) * c + alpha * np.trace(c) / len(c) * np.eye(len(c))


def _whiten_pair(x: np.ndarray, src: np.ndarray, alpha: float = 0.1):
    """Matrices that map `x`'s second moment onto `src`'s (the CORAL map).

    Standardise BEFORE shrinking, not after: `ctxstats._whiten` was measured to
    move mean nearest-centroid 0.530 -> 0.694 on this data purely by getting
    that order right, because an un-standardised shrinkage target is dominated
    by whichever embedding dimension happens to have the largest scale.
    """
    sx, ss = x.std(0) + EPS, src.std(0) + EPS
    cx = _shrunk_cov(x / sx, alpha)
    cs = _shrunk_cov(src / ss, alpha)
    ex, vx = np.linalg.eigh(cx)
    es, vs = np.linalg.eigh(cs)
    inv = vx @ np.diag(1.0 / np.sqrt(np.maximum(ex, 1e-6))) @ vx.T
    col = vs @ np.diag(np.sqrt(np.maximum(es, 1e-6))) @ vs.T
    return sx, ss, inv @ col


# --------------------------------------------------------------------------
# the registry. every entry: fn(ctx) -> (n_query, n_classes) logits
# --------------------------------------------------------------------------

class Ctx:
    """Everything a method may read. Nothing else is in scope, on purpose."""

    def __init__(self, sup_emb, sup_y, sup_logits, qry_emb, qry_logits,
                 src_emb, src_y, head, n_classes=6):
        self.sup_emb, self.sup_y, self.sup_logits = sup_emb, sup_y, sup_logits
        self.qry_emb, self.qry_logits = qry_emb, qry_logits
        self.src_emb, self.src_y, self.head = src_emb, src_y, head
        self.n_classes = n_classes


def m_base(c: Ctx) -> np.ndarray:
    return c.qry_logits


def m_proto_l2(c: Ctx) -> np.ndarray:
    return _dist_logits(c.qry_emb, _protos(c.sup_emb, c.sup_y, c.n_classes), "l2",
                        float(np.mean(c.src_emb.var(0)) * c.src_emb.shape[1]))


def m_proto_cos(c: Ctx) -> np.ndarray:
    return _dist_logits(c.qry_emb, _protos(c.sup_emb, c.sup_y, c.n_classes), "cos", 0.1)


def m_proto_centered(c: Ctx) -> np.ndarray:
    """Prototypes after removing the person's own mean from both sides.

    The single cheapest personalisation there is, and the one most likely to be
    doing the real work: it deletes whatever constant offset this participant's
    optical path adds, which is the dominant axis of variation in this data
    (participant identity explains 2.4-28x more spectrogram variance than food).
    """
    mu = c.qry_emb.mean(0)
    return _dist_logits(c.qry_emb - mu, _protos(c.sup_emb - mu, c.sup_y, c.n_classes), "l2",
                        float(np.mean(c.src_emb.var(0)) * c.src_emb.shape[1]))


def m_maha(c: Ctx) -> np.ndarray:
    """Prototypes under a covariance estimated on the SOURCE, not the support.

    k support chews cannot estimate a 128x128 covariance; the nine training
    participants can, and the within-class scatter they define is the right
    metric for a nearest-centroid rule.
    """
    W = np.zeros((c.src_emb.shape[1],) * 2)
    for cl in np.unique(c.src_y):
        W += _shrunk_cov(c.src_emb[c.src_y == cl], 0.1) * (c.src_y == cl).sum()
    W /= len(c.src_y)
    P = np.linalg.pinv(W)
    mu = _protos(c.sup_emb, c.sup_y, c.n_classes)
    ok = ~np.isnan(mu).any(1)
    out = np.full((len(c.qry_emb), c.n_classes), -1e9)
    d = c.qry_emb[:, None, :] - mu[ok][None]
    out[:, ok] = -np.einsum("ncd,de,nce->nc", d, P, d)
    return out


def m_knn(c: Ctx, k: int = 5) -> np.ndarray:
    d = ((c.qry_emb[:, None, :] - c.sup_emb[None]) ** 2).sum(-1)
    kk = min(k, len(c.sup_y))
    nn = np.argsort(d, axis=1)[:, :kk]
    out = np.zeros((len(c.qry_emb), c.n_classes))
    for i in range(c.n_classes):
        out[:, i] = (c.sup_y[nn] == i).sum(1)
    return out


def _logreg(x, y, n_classes, C=1.0, stats=None):
    """A probe on embeddings standardised by the SOURCE's own moments.

    Standardising matters twice over: L2 regularisation at a fixed C means
    something different on each axis when the axes have different scales (the
    raw encoder dimensions differ by more than an order of magnitude here, and
    lbfgs hit its iteration cap without this), and the moments come from the
    nine training participants rather than from the support so that a k=1
    support -- six points -- is never asked to estimate a scale.
    """
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=2000, C=C, class_weight="balanced")
    m.fit(_std(x, stats), y)
    return m


def _std(x, stats):
    if stats is None:
        return x
    mu, sd = stats
    return (x - mu) / (sd + EPS)


def _scatter(m, proba, n_classes):
    """LogisticRegression drops absent classes; put its columns back at 0..C-1.

    Not defensive coding -- this exact bug produced a whole table of wrong
    argmaxes in the recording-level report before 2026-08-25.
    """
    out = np.full((len(proba), n_classes), 1e-9)
    out[:, m.classes_] = proba
    return out


def m_linprobe(c: Ctx, C: float = 0.1) -> np.ndarray:
    if len(np.unique(c.sup_y)) < 2:
        return c.qry_logits
    st = (c.src_emb.mean(0), c.src_emb.std(0))
    m = _logreg(c.sup_emb, c.sup_y, c.n_classes, C, st)
    return np.log(_scatter(m, m.predict_proba(_std(c.qry_emb, st)), c.n_classes))


def m_linprobe_blend(c: Ctx, C: float = 0.1, a: float = 0.5) -> np.ndarray:
    p = _softmax(m_linprobe(c, C))
    return np.log(a * p + (1 - a) * _softmax(c.qry_logits) + EPS)


def _fit_bias(sup_logits, sup_y, n_classes, temperature=False):
    """Per-class bias (and optionally one temperature) by CE on the support.

    6 or 7 parameters. This is the smallest possible use of a support set, and
    it is the one that generalises best when k is tiny -- it can only re-weight
    the classes the base model already separates, never invent a boundary.
    """
    from scipy.optimize import minimize
    n = n_classes

    def nll(p):
        t = np.exp(p[0]) if temperature else 1.0
        z = sup_logits / t + p[1:] if temperature else sup_logits + p
        z = z - z.max(1, keepdims=True)
        return float(-(z[np.arange(len(sup_y)), sup_y] - np.log(np.exp(z).sum(1))).mean())

    x0 = np.zeros(n + 1 if temperature else n)
    r = minimize(nll, x0, method="L-BFGS-B", options={"maxiter": 200})
    return r.x


def m_bias(c: Ctx) -> np.ndarray:
    return c.qry_logits + _fit_bias(c.sup_logits, c.sup_y, c.n_classes)


def m_temp_bias(c: Ctx) -> np.ndarray:
    p = _fit_bias(c.sup_logits, c.sup_y, c.n_classes, temperature=True)
    return c.qry_logits / np.exp(p[0]) + p[1:]


# --- unlabelled / transductive -------------------------------------------

def m_center_qry(c: Ctx) -> np.ndarray:
    """Shift the person's unlabelled embedding cloud onto the source mean."""
    return c.head(c.qry_emb - c.qry_emb.mean(0) + c.src_emb.mean(0))


def m_zscore_qry(c: Ctx) -> np.ndarray:
    z = (c.qry_emb - c.qry_emb.mean(0)) / (c.qry_emb.std(0) + EPS)
    return c.head(z * c.src_emb.std(0) + c.src_emb.mean(0))


def m_coral(c: Ctx) -> np.ndarray:
    sx, ss, A = _whiten_pair(c.qry_emb - c.qry_emb.mean(0), c.src_emb - c.src_emb.mean(0))
    z = ((c.qry_emb - c.qry_emb.mean(0)) / sx) @ A * ss + c.src_emb.mean(0)
    return c.head(z)


def m_pseudo(c: Ctx, frac: float = 0.3) -> np.ndarray:
    """Self-training on the person's own unlabelled chews, no labels asked for.

    Take the base model's most confident `frac` of the query, treat those
    argmaxes as labels, fit a probe, re-predict everything. Confirms or refutes
    that the base model's confidence ordering carries information on a person it
    has never seen -- if it does not, every entropy-based adaptation is dead too.
    """
    p = _softmax(c.qry_logits)
    conf = p.max(1)
    take = np.argsort(-conf)[:max(c.n_classes * 2, int(frac * len(conf)))]
    yl = p[take].argmax(1)
    if len(np.unique(yl)) < 2:
        return c.qry_logits
    st = (c.src_emb.mean(0), c.src_emb.std(0))
    m = _logreg(c.qry_emb[take], yl, c.n_classes, 0.1, st)
    return np.log(_scatter(m, m.predict_proba(_std(c.qry_emb, st)), c.n_classes))


def m_tent(c: Ctx, steps: int = 50, lr: float = 1e-2) -> np.ndarray:
    """Entropy minimisation over a diagonal affine on the embedding (TENT).

    Adapts 2D parameters with no labels at all, by making the frozen head's
    predictions on this person's chews more confident. Confidence is not
    correctness; if the base model is wrong on a person, TENT makes it more
    wrong, which is why it is reported next to `pseudo` rather than instead.
    """
    import torch
    q = torch.tensor(c.qry_emb, dtype=torch.float64)
    w1 = torch.tensor(c.head.w1); b1 = torch.tensor(c.head.b1)
    w2 = torch.tensor(c.head.w2); b2 = torch.tensor(c.head.b2)
    g = torch.ones(c.qry_emb.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(c.qry_emb.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([g, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        z = torch.nn.functional.gelu(((q * g + b) @ w1.T + b1)) @ w2.T + b2
        lp = torch.log_softmax(z, 1)
        (-(lp.exp() * lp).sum(1).mean()).backward()
        opt.step()
    with torch.no_grad():
        z = torch.nn.functional.gelu(((q * g + b) @ w1.T + b1)) @ w2.T + b2
    return z.numpy()


def m_head_ft(c: Ctx, steps: int = 200, lr: float = 1e-3, wd: float = 1e-2) -> np.ndarray:
    """Fine-tune the head itself on the support, from the fold's own weights."""
    import torch
    s = torch.tensor(c.sup_emb); q = torch.tensor(c.qry_emb)
    ys = torch.tensor(c.sup_y)
    w1 = torch.tensor(c.head.w1, requires_grad=True); b1 = torch.tensor(c.head.b1, requires_grad=True)
    w2 = torch.tensor(c.head.w2, requires_grad=True); b2 = torch.tensor(c.head.b2, requires_grad=True)
    opt = torch.optim.AdamW([w1, b1, w2, b2], lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        z = torch.nn.functional.gelu(s @ w1.T + b1) @ w2.T + b2
        torch.nn.functional.cross_entropy(z, ys).backward()
        opt.step()
    with torch.no_grad():
        z = torch.nn.functional.gelu(q @ w1.T + b1) @ w2.T + b2
    return z.numpy()


def m_proto_src(c: Ctx) -> np.ndarray:
    """Class prototypes from the TRAINING participants, not from a support set.

    Fully label-free on the held-out side AND non-transductive: it reads nothing
    at all about the new person, not even their unlabelled chews. It is here
    because a nearest-centroid rule and a two-layer head are different
    classifiers over the same representation, and the encoder was trained with a
    contrastive objective that shapes distances rather than decision boundaries
    -- so which of the two reads that geometry better is a question, not a
    foregone conclusion.
    """
    return _dist_logits(c.qry_emb, _protos(c.src_emb, c.src_y, c.n_classes), "l2",
                        float(np.mean(c.src_emb.var(0)) * c.src_emb.shape[1]))


def m_proto_src_centered(c: Ctx) -> np.ndarray:
    """`proto_src` after deleting each side's own mean -- personalisation with
    no labels at all, only the new person's unlabelled cloud."""
    q = c.qry_emb - c.qry_emb.mean(0)
    mu = _protos(c.src_emb - c.src_emb.mean(0), c.src_y, c.n_classes)
    return _dist_logits(q, mu, "l2", float(np.mean(c.src_emb.var(0)) * c.src_emb.shape[1]))


def m_prior_match(c: Ctx, iters: int = 100) -> np.ndarray:
    """Shift the per-class biases until the PREDICTED marginal is uniform.

    A weaker assumption than it looks: it needs only that the new person ate
    roughly equal amounts of the six foods, which the protocol guarantees (one
    recording per food per ear) and which a real deployment would not have. It
    is reported as the assumption-bearing row it is, and it is the cheapest
    possible correction for a model that collapses onto two or three classes on
    an unseen person -- which is what the confusion matrices show it doing.
    """
    b = np.zeros(c.n_classes)
    target = np.full(c.n_classes, 1.0 / c.n_classes)
    for _ in range(iters):
        p = _softmax(c.qry_logits + b).mean(0)
        b += 0.5 * (np.log(target + EPS) - np.log(p + EPS))
    return c.qry_logits + b


def m_sinkhorn(c: Ctx, eps_reg: float = 0.05, iters: int = 200) -> np.ndarray:
    """Balanced assignment of the query chews to the six classes (Sinkhorn).

    The hard version of `prior_match`: instead of nudging the biases it solves
    for the doubly-stochastic coupling between chews and a uniform class
    marginal. Same assumption, stronger enforcement -- so the pair brackets how
    much of any gain is the prior and how much is the coupling.
    """
    K = np.exp(_softmax(c.qry_logits) / eps_reg)
    K /= K.sum()
    r = np.full(len(K), 1.0 / len(K))
    col = np.full(c.n_classes, 1.0 / c.n_classes)
    u = np.ones(len(K)); v = np.ones(c.n_classes)
    for _ in range(iters):
        u = r / np.maximum(K @ v, EPS)
        v = col / np.maximum(K.T @ u, EPS)
    return np.log(np.maximum(u[:, None] * K * v[None], EPS))


LABELLED = ["proto_l2", "proto_cos", "proto_centered", "maha", "knn",
            "linprobe", "linprobe_blend", "bias", "temp_bias", "head_ft"]
UNLABELLED = ["proto_src", "proto_src_centered", "center_qry", "zscore_qry",
              "coral", "prior_match", "sinkhorn", "pseudo", "tent"]

REGISTRY = {
    "base": m_base,
    "proto_l2": m_proto_l2, "proto_cos": m_proto_cos, "proto_centered": m_proto_centered,
    "maha": m_maha, "knn": m_knn,
    "linprobe": m_linprobe, "linprobe_blend": m_linprobe_blend,
    "bias": m_bias, "temp_bias": m_temp_bias, "head_ft": m_head_ft,
    "proto_src": m_proto_src, "proto_src_centered": m_proto_src_centered,
    "center_qry": m_center_qry, "zscore_qry": m_zscore_qry, "coral": m_coral,
    "prior_match": m_prior_match, "sinkhorn": m_sinkhorn,
    "pseudo": m_pseudo, "tent": m_tent,
}

"""2-D image operations and the rules for COMBINING representations.

`encoders.Rep2DFront` builds one (S, S) image per representation per signal
channel and concatenates them along the channel axis. Two things were fixed in
that design and are opened up here.

  1. WHAT EACH IMAGE LOOKS LIKE. A GAF is a smooth low-frequency surface; an MTF
     is a blocky 8-level surface; a recurrence plot is near-binary. Feeding all
     three to one BatchNorm'd conv stack means the sharpest one dominates the
     gradient early. `ImagePipeline` applies a named chain of maps to every
     image before the trunk sees it -- equalisation, gradients, symmetry
     decomposition, resizing.

  2. HOW THEY ARE PUT TOGETHER. Concatenation says "these are different
     measurements of the same window, learn what to do with each". That is one
     hypothesis among several, and the others are cheap: sum/mean say the
     representations are noisy views of one underlying surface, `prod` says a
     structure only counts when every representation agrees on it, `rgb`
     forces exactly three into a colour image, and `learned` gives the model a
     per-representation scalar so it can discover the mixture itself.

EVERYTHING HERE IS TORCH AND DIFFERENTIABLE, on purpose -- unlike `presig`,
these sit inside the module so `learned` can have parameters and so an op can
be applied to an augmented minibatch rather than to a cached tensor.

SHAPE CONTRACT. Images arrive as (N, K, H, W) with K = C_signal * n_reps in
REPRESENTATION-MAJOR order (all channels of rep 0, then all of rep 1, ...).
Combination rules that fold the representation axis reshape to
(N, n_reps, C_signal, H, W) first, so a fold never mixes two signal channels.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Per-image maps
# ---------------------------------------------------------------------------


def _per_image(x: torch.Tensor, fn) -> torch.Tensor:
    """Apply `fn` to each (H, W) plane independently, keeping (N, K, H, W)."""
    n, k, h, w = x.shape
    return fn(x.reshape(n * k, 1, h, w)).reshape(n, k, h, w)


def img_identity(x):
    return x


def img_minmax(x):
    """Per-image rescale to [0, 1]. Makes a GAF and a recurrence plot occupy the
    same numeric range before they become channels of one tensor."""
    lo = x.amin(dim=(-2, -1), keepdim=True)
    hi = x.amax(dim=(-2, -1), keepdim=True)
    return (x - lo) / (hi - lo + 1e-6)


def img_zscore(x):
    mu = x.mean(dim=(-2, -1), keepdim=True)
    sd = x.std(dim=(-2, -1), keepdim=True)
    return (x - mu) / (sd + 1e-6)


def img_rank(x):
    """Per-image quantile transform. The image-space twin of `presig.rank`: it
    keeps the SHAPE of the level sets and discards their values, which is the
    only transform under which a GAF and an MTF become directly comparable."""
    n, k, h, w = x.shape
    flat = x.reshape(n * k, h * w)
    order = flat.argsort(dim=1).argsort(dim=1).to(x.dtype)
    return (order / max(1.0, h * w - 1.0)).reshape(n, k, h, w)


def img_log1p(x):
    return torch.sign(x) * torch.log1p(x.abs())


def img_sqrt(x):
    return torch.sign(x) * torch.sqrt(x.abs() + 1e-8)


_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
_SOBEL_Y = _SOBEL_X.t().contiguous()
_LAPLACE = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])


def _conv3(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    kk = k.to(x.device, x.dtype).reshape(1, 1, 3, 3)
    return _per_image(x, lambda v: F.conv2d(F.pad(v, (1, 1, 1, 1), mode="replicate"), kk))


def img_sobel(x):
    """Gradient magnitude. A recurrence plot's information is in WHERE its
    texture changes, not in its levels; a gradient makes those boundaries the
    signal instead of something the first conv has to discover."""
    gx, gy = _conv3(x, _SOBEL_X), _conv3(x, _SOBEL_Y)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def img_laplacian(x):
    return _conv3(x, _LAPLACE)


def img_blur(x):
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.0
    return _conv3(x, k)


def img_unsharp(x):
    """x + (x - blur(x)): accentuates the fine diagonal texture that separates
    a periodic chew from an aperiodic one, which blurs away under pooling."""
    return x + (x - img_blur(x))


def img_symmetric(x):
    """(x + x^T)/2. GAF and RP are already symmetric, MTF is NOT -- its
    asymmetry is exactly the direction of the transition. Splitting an image
    into its symmetric and antisymmetric parts separates "which states occur
    together" from "which way the signal moves between them"."""
    return 0.5 * (x + x.transpose(-1, -2))


def img_antisymmetric(x):
    return 0.5 * (x - x.transpose(-1, -2))


def img_diag_center(x):
    """Subtract each anti-/diagonal band's own mean. Every (time, time)
    representation has a bright main diagonal by construction (a point is
    maximally similar to itself), and that ridge is identical for every window
    ever built -- it is guaranteed-constant structure occupying the highest
    contrast in the image. Removing the per-lag mean leaves only how THIS window
    departs from the average window at each lag."""
    h = x.shape[-1]
    idx = torch.arange(h, device=x.device)
    lag = (idx[:, None] - idx[None, :]).abs()          # (H, W) lag map
    out = x.clone()
    for d in range(h):
        m = lag == d
        if not m.any():
            continue
        mu = (x * m).sum(dim=(-2, -1), keepdim=True) / m.sum()
        out = torch.where(m, x - mu, out)
    return out


def img_upper(x):
    """Zero the lower triangle. For a symmetric representation the two halves
    are redundant; the conv stack spends capacity learning that redundancy."""
    h, w = x.shape[-2], x.shape[-1]
    m = torch.triu(torch.ones(h, w, device=x.device, dtype=x.dtype))
    return x * m


def img_hist_eq(x, bins: int = 32):
    """Per-image histogram equalisation, differentiably approximated by a soft
    CDF over `bins` levels. Spreads a low-contrast GAF over the full range
    without the hard sort `img_rank` uses."""
    n, k, h, w = x.shape
    flat = x.reshape(n * k, h * w)
    lo = flat.amin(1, keepdim=True); hi = flat.amax(1, keepdim=True)
    u = (flat - lo) / (hi - lo + 1e-6)
    edges = torch.linspace(0, 1, bins + 1, device=x.device, dtype=x.dtype)[1:-1]
    cdf = (u[:, :, None] >= edges[None, None, :]).to(x.dtype).mean(dim=1)   # (NK, bins-1)
    idx = (u * (bins - 2)).clamp(0, bins - 2).long()
    out = torch.gather(cdf, 1, idx)
    return out.reshape(n, k, h, w)


IMAGE_OPS = {
    "identity": img_identity,
    "minmax": img_minmax,
    "zscore": img_zscore,
    "rank": img_rank,
    "log1p": img_log1p,
    "sqrt": img_sqrt,
    "sobel": img_sobel,
    "laplacian": img_laplacian,
    "blur": img_blur,
    "unsharp": img_unsharp,
    "symmetric": img_symmetric,
    "antisymmetric": img_antisymmetric,
    "diag_center": img_diag_center,
    "upper": img_upper,
    "hist_eq": img_hist_eq,
}


def parse_ops(spec: str | None) -> tuple[str, ...]:
    if not spec or spec.strip().lower() in ("none", "identity", ""):
        return ()
    names = tuple(s.strip() for s in spec.replace("+", ",").split(",") if s.strip())
    bad = [n for n in names if n not in IMAGE_OPS]
    if bad:
        raise ValueError(f"unknown image op(s) {bad}; have {sorted(IMAGE_OPS)}")
    return names


def apply_ops(x: torch.Tensor, ops) -> torch.Tensor:
    if isinstance(ops, str):
        ops = parse_ops(ops)
    for name in ops:
        x = IMAGE_OPS[name](x)
    return x


# ---------------------------------------------------------------------------
# Combination rules
# ---------------------------------------------------------------------------
COMBINE_RULES = ("concat", "sum", "mean", "max", "prod", "rgb", "learned",
                 "stack_pairs", "diff")


class Combiner(nn.Module):
    """Fold the representation axis of a (N, n_reps*C, H, W) image.

    `concat` is the identity and the historical default. Every other rule
    reduces the channel count from `n_reps*C` to `C` (or to `3` for `rgb`),
    which is a real capacity change and the reason each is worth testing
    separately rather than assuming concatenation wins.
    """

    def __init__(self, rule: str, n_reps: int, c_sig: int):
        super().__init__()
        if rule not in COMBINE_RULES:
            raise ValueError(f"unknown combine rule {rule!r}; have {COMBINE_RULES}")
        if rule == "rgb" and n_reps != 3:
            raise ValueError(f"--image-combine rgb needs exactly 3 representations, got {n_reps}")
        if rule == "diff" and n_reps < 2:
            raise ValueError("--image-combine diff needs at least 2 representations")
        self.rule, self.n_reps, self.c_sig = rule, int(n_reps), int(c_sig)
        # One scalar per representation, softmaxed. Initialised uniform, so a
        # `learned` run starts exactly at `mean` and any departure from it is
        # something the data paid for.
        self.w = nn.Parameter(torch.zeros(n_reps)) if rule == "learned" else None

    @property
    def out_channels(self) -> int:
        if self.rule == "concat":
            return self.n_reps * self.c_sig
        if self.rule == "rgb":
            return 3 * self.c_sig
        if self.rule == "stack_pairs":
            return self.n_reps * self.c_sig
        if self.rule == "diff":
            return (self.n_reps - 1) * self.c_sig
        return self.c_sig

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rule in ("concat", "rgb"):
            # `rgb` is concat with an arity check: it exists so a run that means
            # "these three ARE the colour planes of one picture" is recorded as
            # such and cannot silently be given four representations.
            return x
        n, k, h, w = x.shape
        v = x.reshape(n, self.n_reps, self.c_sig, h, w)
        if self.rule == "sum":
            out = v.sum(dim=1)
        elif self.rule == "mean":
            out = v.mean(dim=1)
        elif self.rule == "max":
            out = v.amax(dim=1)
        elif self.rule == "prod":
            # In [0,1] terms this is a soft AND: a pixel survives only where
            # every representation is bright. Images are min-maxed first so a
            # negative GAF cannot flip the sign of the product.
            out = img_minmax(x).reshape(n, self.n_reps, self.c_sig, h, w).prod(dim=1)
        elif self.rule == "learned":
            out = (v * torch.softmax(self.w, 0).reshape(1, -1, 1, 1, 1)).sum(dim=1)
        elif self.rule == "stack_pairs":
            # Keep every representation but interleave them CHANNEL-MINOR, so a
            # grouped conv or a 3-channel pretrained backbone sees one signal
            # channel's three representations together rather than three signal
            # channels of one representation.
            out = v.permute(0, 2, 1, 3, 4).reshape(n, k, h, w)
            return out
        elif self.rule == "diff":
            out = (v[:, 1:] - v[:, :1]).reshape(n, (self.n_reps - 1) * self.c_sig, h, w)
            return out
        else:                                    # unreachable, kept explicit
            raise ValueError(self.rule)
        return out


class ImagePipeline(nn.Module):
    """ops -> combine -> optional resize. The whole image stage in one module.

    `size` forces the final image to (size, size) by bilinear interpolation.
    `Rep2DFront.upsample` already interpolates the 1-D window UP before building
    the image, which adds spatial room without adding information; this instead
    resizes the IMAGE, and can go down as well as up. Down matters for the
    `span` scale, where a 1024-sample window would otherwise give a 1024x1024
    GAF -- a megapixel per channel per token.
    """

    def __init__(self, ops=(), rule: str = "concat", n_reps: int = 1,
                 c_sig: int = 1, size: int = 0):
        super().__init__()
        self.ops = parse_ops(ops) if isinstance(ops, str) else tuple(ops)
        self.combiner = Combiner(rule, n_reps, c_sig)
        self.size = int(size or 0)

    @property
    def out_channels(self) -> int:
        return self.combiner.out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = apply_ops(x, self.ops)
        x = self.combiner(x)
        if self.size and x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size),
                              mode="bilinear", align_corners=False)
        return x

    def extra_repr(self) -> str:
        return (f"ops={list(self.ops)}, combine={self.combiner.rule}, "
                f"n_reps={self.combiner.n_reps}, size={self.size or 'native'}")

"""Alternative micro-window encoders for `PerChewEncoder`.

The default front-end is a 1D CNN trained from scratch. On 10 participants
that CNN has enough capacity to learn per-person filter banks -- which is
exactly the failure mode the LOSO gap points at. Each encoder here replaces
those learned filters with a DETERMINISTIC transform, so the only trainable
parameters left in the front-end are a single projection.

  minirocket  -- MINIROCKET (Dempster et al. 2021): 84 fixed length-9 kernels
                 (weights in {-1, 2}, exactly three 2s), several dilations,
                 PPV pooling against fitted bias quantiles. Nothing is learned
                 except the projection.
  scattering  -- 1D wavelet scattering (kymatio). Translation-invariant by
                 construction, stable to small time warps.
  gaf         -- Gramian Angular Field: the 1D window becomes a (seg, seg)
                 image and a small 2D CNN reads it. Unlike a spectrogram this
                 keeps phase/temporal-order information.

Shapes: every encoder maps (B*T, C, seg) -> (B*T, d).
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# MINIROCKET
# ---------------------------------------------------------------------------
def _minirocket_kernels() -> torch.Tensor:
    """The 84 fixed kernels: length 9, six weights of -1 and three of +2.

    C(9,3) = 84 is the entire family -- MINIROCKET's defining property is that
    the kernel set is exhaustive and fixed, so there is nothing random and
    nothing learned about it."""
    ker = torch.full((84, 9), -1.0)
    for i, idx in enumerate(combinations(range(9), 3)):
        ker[i, list(idx)] = 2.0
    return ker


class MiniRocket(nn.Module):
    """Deterministic MINIROCKET features + a single learned projection.

    `fit_biases` MUST be called on training data before use: the bias terms
    are quantiles of the actual convolution outputs, which is the one
    data-dependent part of the algorithm. It is fitted on the TRAIN SPLIT ONLY
    (run_fold does this), so no test statistic leaks.

    Per-channel rather than MINIROCKET's random channel mixing: with only 1-10
    channels here, mixing would hide which channel carried the signal, and
    every other experiment in this package is channel-attributable.
    """

    def __init__(self, c_in: int, seg: int, d: int = 128, n_biases: int = 4,
                 max_dilations: int = 3):
        super().__init__()
        self.c_in, self.seg, self.d, self.n_biases = c_in, seg, d, n_biases
        self.register_buffer("kernels", _minirocket_kernels().unsqueeze(1))   # (84,1,9)
        # Dilations are capped by the window: a length-9 kernel at dilation g
        # spans 9 + 8*(g-1) samples, which must fit inside `seg`.
        max_g = max(1, (seg - 1) // 8)
        n_dil = max(1, min(max_dilations, max_g))
        self.dilations = [int(round(x)) for x in
                          np.unique(np.linspace(1, max_g, n_dil).round())] or [1]
        self.n_features = 84 * len(self.dilations) * n_biases * c_in
        self.register_buffer("biases", torch.zeros(len(self.dilations), 84, n_biases))
        self.fitted = False
        self.proj = nn.Linear(self.n_features, d)

    def _convs(self, x: torch.Tensor) -> list[torch.Tensor]:
        """x: (N, C, seg) -> per dilation, (N*C, 84, L)."""
        n, c, s = x.shape
        flat = x.reshape(n * c, 1, s)
        outs = []
        for g in self.dilations:
            pad = ((9 - 1) * g) // 2
            outs.append(F.conv1d(flat, self.kernels, dilation=g, padding=pad))
        return outs

    @torch.no_grad()
    def fit_biases(self, x: torch.Tensor) -> None:
        """Quantiles of the convolution output, per (dilation, kernel)."""
        qs = torch.tensor([(i + 1) / (self.n_biases + 1) for i in range(self.n_biases)],
                          dtype=torch.float32, device=x.device)
        for di, out in enumerate(self._convs(x)):
            flat = out.transpose(0, 1).reshape(84, -1)          # (84, N*C*L)
            # torch.quantile caps at 2**24 elements; subsample deterministically
            # rather than erroring on a large fold.
            if flat.shape[1] > 200_000:
                step = flat.shape[1] // 200_000 + 1
                flat = flat[:, ::step]
            self.biases[di] = torch.quantile(flat.float(), qs, dim=1).T.to(self.biases.dtype)
        self.fitted = True

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """The deterministic part alone: (N, C, seg) -> (N, n_features).

        Exposed separately so a caller can compute it ONCE per fold. Nothing
        here is learned or stochastic, so recomputing it every epoch (30x per
        fold) is pure waste -- measured at ~1.2 s per 896-chew batch, which
        would have made this front-end ~3.7 hours per configuration.
        """
        with torch.no_grad():
            return self._features(x)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            raise RuntimeError("MiniRocket.fit_biases() must be called on the training "
                               "split before the first forward pass")
        n, c, s = x.shape
        feats = []
        for di, out in enumerate(self._convs(x)):
            # PPV: proportion of positive values, the only pooling MINIROCKET
            # uses. Loop over the biases rather than broadcasting them into a
            # new axis: the broadcast form materialises an (N*C, 84, L, biases)
            # tensor, which for a full batch is ~4x the conv output and
            # dominated the runtime.
            for k in range(self.n_biases):
                ppv = (out > self.biases[di][:, k].view(1, 84, 1)).to(x.dtype).mean(dim=2)
                feats.append(ppv.reshape(n, c * 84))
        return torch.cat(feats, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self._features(x))


# ---------------------------------------------------------------------------
# Wavelet scattering
# ---------------------------------------------------------------------------
class Scattering(nn.Module):
    """1D wavelet scattering (kymatio) + a learned projection.

    Translation invariance is built into the transform rather than learned, so
    a chew that starts 40 ms later in its window produces (nearly) the same
    representation -- no per-participant alignment for the network to memorise.

    NOTE on window length: the default 500 ms window is 25 samples at 50 Hz,
    which is short enough that kymatio warns about border effects and only a
    couple of octaves fit. Scattering is better served by `--seg-ms 1000`
    (50 samples). The warning is real, not spurious -- treat a 25-sample
    scattering result as the weakest configuration of this encoder.
    """

    def __init__(self, c_in: int, seg: int, d: int = 128, J: int | None = None, Q: int = 4):
        super().__init__()
        # Import the 1D frontend DIRECTLY. `kymatio.torch` pulls in the 3D
        # module, which imports scipy.special.sph_harm -- removed in scipy
        # >= 1.15, so that path raises ImportError on this environment. The 1D
        # code itself is unaffected.
        from kymatio.scattering1d.frontend.torch_frontend import ScatteringTorch1D as Scattering1D
        # 2**J must fit inside the window; J is the number of octaves.
        self.J = J if J is not None else max(1, min(3, int(math.floor(math.log2(seg)))) - 1)
        self.seg, self.c_in = seg, c_in
        self.scat = Scattering1D(J=self.J, shape=(seg,), Q=Q)
        with torch.no_grad():
            probe = self.scat(torch.zeros(1, seg))
        self.n_features = int(probe.shape[-2] * probe.shape[-1]) * c_in
        self.proj = nn.Linear(self.n_features, d)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic part alone -- see MiniRocket.transform."""
        with torch.no_grad():
            n, c, s = x.shape
            return self.scat(x.reshape(n * c, s)).reshape(n, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, s = x.shape
        out = self.scat(x.reshape(n * c, s))        # (N*C, paths, t)
        return self.proj(out.reshape(n, -1))


class LinearFront(nn.Module):
    """Consumes PRE-COMPUTED deterministic features: (N, F, 1) -> (N, d).

    Used when `minirocket`/`scattering` features were computed once per fold
    (see train2.run_fold). Keeping the (N, F, 1) shape means PerChewEncoder's
    4D contract and its shape validation stay exactly as they are.
    """

    def __init__(self, c_in: int, seg: int, d: int = 128):
        super().__init__()
        self.proj = nn.Linear(c_in, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.reshape(x.shape[0], -1))


# ---------------------------------------------------------------------------
# Gramian Angular Field
# ---------------------------------------------------------------------------
def gaf_image(x: torch.Tensor, method: str = "summation") -> torch.Tensor:
    """(N, C, seg) -> (N, C, seg, seg) Gramian Angular Field.

    Min-max scale each series to [-1, 1], read it as an angle phi = arccos(x),
    and take the pairwise cos(phi_i + phi_j) (summation) or sin(phi_i - phi_j)
    (difference). The result is a genuine image -- a 2D CNN can be applied --
    but unlike a spectrogram it is invertible up to sign and keeps the
    temporal ordering, which is the property this package cares about.
    """
    mn = x.amin(dim=-1, keepdim=True)
    mx = x.amax(dim=-1, keepdim=True)
    # A constant window would divide by zero; map it to the middle of the range.
    scaled = torch.where(mx - mn > 1e-8, 2 * (x - mn) / (mx - mn + 1e-12) - 1,
                         torch.zeros_like(x)).clamp(-1.0, 1.0)
    phi = torch.arccos(scaled)
    if method == "difference":
        s = torch.sin(phi.unsqueeze(-1) - phi.unsqueeze(-2))
    else:
        s = torch.cos(phi.unsqueeze(-1) + phi.unsqueeze(-2))
    return s


class GAFEncoder(nn.Module):
    """GAF image + a small 2D CNN. The 2D CNN is learned, but it reads a
    representation in which per-participant amplitude offsets have already
    been normalised away by the GAF's own min-max scaling."""

    def __init__(self, c_in: int, seg: int, d: int = 128, hidden: int = 32,
                 method: str = "summation"):
        super().__init__()
        self.c_in, self.seg, self.method = c_in, seg, method
        self.net = nn.Sequential(
            nn.Conv2d(c_in, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden * 2, 3, padding=1), nn.BatchNorm2d(hidden * 2), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden * 2, d, 3, padding=1), nn.BatchNorm2d(d), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(gaf_image(x, self.method)).flatten(1)


# ---------------------------------------------------------------------------
# Minimal selective state-space block (Mamba-style), pure PyTorch
# ---------------------------------------------------------------------------
class SelectiveSSM(nn.Module):
    """A Mamba-style selective SSM readout over the chew sequence.

    `mamba_ssm` ships a fused CUDA kernel and does not run on MPS/CPU, so this
    is a faithful pure-PyTorch implementation of the same block: input-
    dependent (selective) A, B, C and timestep, plus a gated branch. The scan
    is an explicit loop over the sequence axis -- with 14-64 chews that is
    cheap, and it is exactly correct rather than an approximation.

    Padded chews are held out of the recurrence by forcing their timestep to
    zero, which makes the state pass through unchanged rather than integrating
    zeros as if they were signal (audit finding 6, in a new place).
    """

    def __init__(self, d: int, state: int = 16, expand: int = 2, conv_k: int = 3):
        super().__init__()
        self.d, self.n = d, state
        self.di = d * expand
        self.in_proj = nn.Linear(d, self.di * 2)
        self.conv = nn.Conv1d(self.di, self.di, conv_k, padding=conv_k - 1, groups=self.di)
        self.x_proj = nn.Linear(self.di, state * 2 + 1)
        self.dt_proj = nn.Linear(1, self.di)
        # A is parameterised as -exp(A_log) so it is always negative => stable.
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state + 1, dtype=torch.float32)
                                            .repeat(self.di, 1)))
        self.D = nn.Parameter(torch.ones(self.di))
        self.out_proj = nn.Linear(self.di, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, tok: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = tok.shape
        h = self.norm(tok)
        xz = self.in_proj(h)
        x, z = xz.chunk(2, dim=-1)
        x = self.conv(x.transpose(1, 2))[:, :, :t].transpose(1, 2)   # causal depthwise conv
        x = F.silu(x)
        dbc = self.x_proj(x)
        dt, B, C = dbc[..., :1], dbc[..., 1:1 + self.n], dbc[..., 1 + self.n:]
        dt = F.softplus(self.dt_proj(dt))                            # (b, t, di)
        if valid is not None:
            dt = dt * valid.unsqueeze(-1).to(dt.dtype)               # padded chews: no update
        A = -torch.exp(self.A_log)                                   # (di, n)
        dA = torch.exp(dt.unsqueeze(-1) * A)                         # (b, t, di, n)
        dBx = dt.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)    # (b, t, di, n)
        s = torch.zeros(b, self.di, self.n, device=tok.device, dtype=tok.dtype)
        ys = []
        for i in range(t):
            s = dA[:, i] * s + dBx[:, i]
            ys.append((s * C[:, i].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + self.D * x
        return self.out_proj(y * F.silu(z))


# ---------------------------------------------------------------------------
# More 2-D representations: MTF, recurrence plot, CWT scalogram
#
# The premise of `--front gaf` was that ONE 2-D view of a micro-window is
# easier to read than the raw series. These add the other two classical views,
# so a 2-D CNN can be handed three channels that are mathematically different
# rather than three copies of the same matrix in fake RGB:
#
#   GAF  cos(phi_i + phi_j)      -- temporal CORRELATION, phase-preserving
#   MTF  P(bin_i -> bin_j)       -- TRANSITION statistics, i.e. dynamics
#   RP   1 - ||s_i - s_j||       -- PHASE-SPACE recurrence, i.e. geometry
#
# All three are (seg, seg) and share an axis meaning (time x time), so stacking
# them is legitimate: a convolution kernel lands on the same (t_i, t_j) pair in
# every channel. A spectrogram would NOT belong in that stack -- its axes are
# (frequency, time), so position (i, j) means something different, and it gets
# its own front (`cwt`) instead.
# ---------------------------------------------------------------------------
def mtf_image(x: torch.Tensor, n_bins: int = 8) -> torch.Tensor:
    """(N, C, seg) -> (N, C, seg, seg) Markov Transition Field.

    Quantise each series into `n_bins` QUANTILE bins (not equal-width: chew
    windows are heavy-tailed, and equal-width bins would leave most of the
    matrix in one cell), estimate the bin-to-bin transition matrix from
    consecutive samples, then set M[i, j] = P(bin(x_i) -> bin(x_j)). The result
    says "how ordinary is a move from what the signal was at time i to what it
    was at time j", which is dynamics rather than similarity.
    """
    n, c, s = x.shape
    v = x.reshape(n * c, s)
    m = v.shape[0]
    qs = torch.linspace(0, 1, n_bins + 1, device=v.device, dtype=v.dtype)[1:-1]
    edges = torch.quantile(v, qs, dim=1).transpose(0, 1).contiguous()   # (M, n_bins-1)
    q = torch.searchsorted(edges, v.contiguous())                       # (M, s) in [0, n_bins)
    q = q.clamp_(0, n_bins - 1)
    idx = q[:, :-1] * n_bins + q[:, 1:]
    w = torch.zeros(m, n_bins * n_bins, device=v.device, dtype=v.dtype)
    w.scatter_add_(1, idx, torch.ones_like(idx, dtype=v.dtype))
    w = w.view(m, n_bins, n_bins)
    # A constant window has one occupied bin and zero counts elsewhere; the
    # clamp keeps it a valid (degenerate) distribution instead of 0/0.
    w = w / w.sum(-1, keepdim=True).clamp_min(1.0)
    rows = w.gather(1, q.unsqueeze(-1).expand(m, s, n_bins))             # W[q_i, :]
    out = rows.gather(2, q.unsqueeze(1).expand(m, s, s))                 # W[q_i, q_j]
    return out.reshape(n, c, s, s)


def recurrence_plot(x: torch.Tensor, m: int = 2, tau: int = 1) -> torch.Tensor:
    """(N, C, seg) -> (N, C, seg, seg) unthresholded recurrence plot.

    States are Takens delay vectors s_i = (x_i, x_{i+tau}, ..., x_{i+(m-1)tau})
    and the cell is 1 - normalised ||s_i - s_j||, so BRIGHT means "the
    trajectory returned here" -- the same polarity as GAF and MTF, which
    matters when they are stacked as channels.

    Unthresholded on purpose: the usual binary RP needs an epsilon that would be
    another hyperparameter to tune per channel, and a CNN can learn its own
    threshold from the continuous field. This is the 2-D counterpart of the
    `jerk_delay_*` / `pos_delay_*` scalar features, which summarise the same
    embedding as a volume and a radius.
    """
    n, c, s = x.shape
    v = x.reshape(n * c, s)
    if s - (m - 1) * tau < 2:         # window too short for this embedding
        m, tau = 1, 1
    pad = (m - 1) * tau
    if pad:
        # Replicate-pad the SERIES so there are exactly `seg` delay vectors and
        # the output is (seg, seg) natively. The alternative -- embed to seg-pad
        # states and bilinearly resample the matrix up -- smears the diagonal off
        # 1.0, i.e. it stops being true that a state recurs with itself, which is
        # the one property of a recurrence plot a reader relies on.
        v = F.pad(v.unsqueeze(1), (0, pad), mode="replicate").squeeze(1)
    st = torch.stack([v[:, i * tau:i * tau + s] for i in range(m)], dim=-1)
    d = torch.cdist(st, st)                                     # (M, seg, seg)
    d = d / d.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return (1.0 - d).reshape(n, c, s, s)


def cwt_scalogram(x: torch.Tensor, n_scales: int = 32, w0: float = 6.0) -> torch.Tensor:
    """(N, C, seg) -> (N, C, n_scales, seg) Morlet CWT magnitude, log1p'd.

    Why not an STFT: a chew is a short, explosive event, and an STFT forces ONE
    window length, hence one time-frequency resolution, on the whole signal. A
    hard crack needs fine time resolution and coarse frequency; PPG wander needs
    the opposite. A wavelet transform gives both because its window scales with
    frequency -- that is the entire reason to prefer it here.

    Implemented in the Fourier domain: multiply the signal's FFT by each scaled
    analytic Morlet and invert. Analytic (negative frequencies zeroed) so the
    magnitude is an envelope rather than an oscillating real part.
    """
    n, c, s = x.shape
    v = x.reshape(n * c, s)
    v = v - v.mean(dim=-1, keepdim=True)
    fv = torch.fft.fft(v, dim=-1)
    omega = 2 * math.pi * torch.fft.fftfreq(s, d=1.0, device=v.device, dtype=v.dtype)
    lo, hi = 2.0, max(4.0, s / 2.0)
    scales = torch.exp(torch.linspace(math.log(lo), math.log(hi), n_scales,
                                      device=v.device, dtype=v.dtype))
    arg = scales[:, None] * omega[None, :]
    psi = (math.pi ** -0.25) * torch.exp(-0.5 * (arg - w0) ** 2)
    psi = psi * (omega[None, :] > 0)                     # analytic
    psi = psi * torch.sqrt(2 * math.pi * scales)[:, None]
    coef = torch.fft.ifft(fv[:, None, :] * psi[None, :, :], dim=-1)
    return torch.log1p(coef.abs()).reshape(n, c, n_scales, s)


# ---------------------------------------------------------------------------
# CBAM and the shared 2-D trunk
# ---------------------------------------------------------------------------
class CBAM(nn.Module):
    """Convolutional Block Attention Module: channel gate, then spatial gate.

    Channel attention asks "which representation / frequency band matters for
    THIS chew", spatial attention asks "where in the time-time matrix". Both are
    computed from pooled statistics, so the module adds ~2*C*C/r + 98 parameters
    -- negligible next to the conv stack, which is the point: on 10 participants
    the budget for extra capacity is essentially zero.
    """

    def __init__(self, ch: int, reduction: int = 16, kernel: int = 7):
        super().__init__()
        r = max(1, ch // reduction)
        self.mlp = nn.Sequential(nn.Linear(ch, r), nn.GELU(), nn.Linear(r, ch))
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shared MLP over BOTH avg- and max-pooled channel descriptors, summed
        # before the sigmoid -- as in the paper; using only avg loses sharp
        # single-position evidence, which is most of what a chew onset is.
        a = self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3)))
        x = x * torch.sigmoid(a)[:, :, None, None]
        m = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(m))


class Conv2DTrunk(nn.Module):
    """(N, K, H, W) -> (N, d). Three conv stages, optional CBAM per stage.

    Same shape and spirit as GAFEncoder's inline CNN, factored out so gaf /
    2d_fusion / mtf / rp / cwt all read their images through ONE trunk -- a
    comparison across fronts then differs in the representation only.
    """

    def __init__(self, c_in: int, d: int = 128, hidden: int = 32, cbam: bool = False):
        super().__init__()
        chans = [c_in, hidden, hidden * 2, d]
        blocks = []
        for i in range(3):
            blocks += [nn.Conv2d(chans[i], chans[i + 1], 3, padding=1),
                       nn.BatchNorm2d(chans[i + 1]), nn.GELU()]
            if cbam:
                blocks.append(CBAM(chans[i + 1]))
            blocks.append(nn.MaxPool2d(2) if i < 2 else nn.AdaptiveAvgPool2d(1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class PretrainedTrunk2D(nn.Module):
    """A torchvision backbone over the generated physiological images.

    Transfer learning from ImageNet is a real option here precisely because the
    2-D representations are textures, and that is what early ImageNet filters
    are. Two caveats worth stating rather than discovering:
      - it needs THREE input channels, so a 1x1 conv adapts K -> 3 when K != 3
        (K == 3 exactly, i.e. one signal channel x three representations, is the
        case this was designed for and skips the adapter);
      - a GAF of a 25-sample window is 25x25, far too small for a backbone with
        five downsampling stages, so images are resampled to `size` (64) first;
      - the weights are DOWNLOADED on first use. On an offline cluster node that
        fails, which is why this is opt-in and not the default.
    """

    def __init__(self, c_in: int, d: int = 128, kind: str = "mobilenet_v3_small",
                 size: int = 64, weights: bool = True):
        super().__init__()
        import torchvision
        self.size = size
        self.adapt = nn.Conv2d(c_in, 3, 1) if c_in != 3 else nn.Identity()
        if kind == "mobilenet_v3_small":
            m = torchvision.models.mobilenet_v3_small(
                weights="IMAGENET1K_V1" if weights else None)
            self.body, feat = m.features, 576
        elif kind == "convnext_tiny":
            m = torchvision.models.convnext_tiny(
                weights="IMAGENET1K_V1" if weights else None)
            self.body, feat = m.features, 768
        else:
            raise ValueError(f"unknown backbone {kind!r}")
        self.proj = nn.Linear(feat, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.adapt(x)
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                              align_corners=False)
        h = self.body(x)
        return self.proj(h.mean(dim=(2, 3)))


# ---------------------------------------------------------------------------
# CutMix / Mixup, applied in the IMAGE domain
# ---------------------------------------------------------------------------
class MixState:
    """The shared slot that carries (perm, lam) from the front to the loss.

    Mixup and CutMix mix LABELS as well as inputs, but the 2-D image only exists
    inside the front-end, while the labels live in the training loop. Rather
    than thread a return value through PerChewEncoder -> ChewSeqEncoder ->
    SeqClassifier -> four `fwd` closures, the front writes what it did into this
    object and `_fit` reads it immediately after the forward pass.

    That is deliberate mutable state, so the rules are explicit: the front
    OVERWRITES both fields on every forward (setting lam=None when it does not
    mix, e.g. in eval), so a stale value can never be read; and it is single
    forward, single reader, same thread. Anything else -- two models sharing one
    state, or a forward whose loss is computed later -- breaks it.
    """

    def __init__(self, mode: str = "none", alpha: float = 0.2):
        if mode not in ("none", "mixup", "cutmix"):
            raise ValueError(f"mix mode must be none|mixup|cutmix, got {mode!r}")
        self.mode, self.alpha = mode, float(alpha)
        self.perm: torch.Tensor | None = None
        self.lam: float | None = None

    @property
    def active(self) -> bool:
        return self.mode != "none"

    def clear(self) -> None:
        self.perm, self.lam = None, None


def mix_images(img: torch.Tensor, n_tokens: int | None, state: MixState | None,
               training: bool) -> torch.Tensor:
    """Mix a batch of per-chew images, per SAMPLE not per chew.

    The critical detail: one training row is `n_tokens` chews, and all of them
    carry that row's label. Drawing an independent lambda or an independent cut
    box per chew would mix a single row's label with several others at several
    strengths, which no loss can express. So one lambda, one permutation and one
    box are drawn per BATCH and applied identically across the token and
    representation axes.
    """
    if state is None or not state.active or not training:
        if state is not None:
            state.clear()
        return img
    bt, k, h, w = img.shape
    t = max(1, int(n_tokens or 1))
    if bt % t or bt // t < 2:          # nothing to mix against
        state.clear()
        return img
    b = bt // t
    v = img.view(b, t, k, h, w)
    lam = float(np.random.beta(state.alpha, state.alpha)) if state.alpha > 0 else 1.0
    perm = torch.randperm(b, device=img.device)
    if state.mode == "mixup":
        v = lam * v + (1.0 - lam) * v[perm]
    else:
        rh, rw = int(round(h * math.sqrt(1.0 - lam))), int(round(w * math.sqrt(1.0 - lam)))
        if rh < 1 or rw < 1:
            state.perm, state.lam = perm, 1.0
            return v.reshape(bt, k, h, w)
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = max(0, cy - rh // 2), min(h, cy + rh // 2 + 1)
        x0, x1 = max(0, cx - rw // 2), min(w, cx + rw // 2 + 1)
        v = v.clone()
        v[:, :, :, y0:y1, x0:x1] = img.view(b, t, k, h, w)[perm][:, :, :, y0:y1, x0:x1]
        # lambda must be the ACTUAL area kept, not the sampled one: the box is
        # clipped at the border, so the two disagree whenever it lands near an edge.
        lam = 1.0 - ((y1 - y0) * (x1 - x0)) / float(h * w)
    state.perm, state.lam = perm, lam
    return v.reshape(bt, k, h, w)


# ---------------------------------------------------------------------------
# The 2-D fronts
# ---------------------------------------------------------------------------
_REPS = {"gaf": lambda x: gaf_image(x, "summation"),
         "gaf_diff": lambda x: gaf_image(x, "difference"),
         "mtf": mtf_image,
         "rp": recurrence_plot}


class Rep2DFront(nn.Module):
    """One or more (seg, seg) representations stacked as channels, read by a 2-D CNN.

    `reps=("gaf", "mtf", "rp")` with a single signal channel gives exactly the
    3-channel image the fusion idea calls for. With C signal channels the image
    has C*len(reps) channels, ordered representation-major, so channel groups
    stay contiguous per representation.
    """

    accepts_tokens = True        # PerChewEncoder passes n_tokens to this front

    def __init__(self, c_in: int, seg: int, d: int = 128, hidden: int = 32,
                 reps=("gaf", "mtf", "rp"), cbam: bool = False,
                 backbone: str | None = None, mix: MixState | None = None,
                 upsample: int = 0, pipeline=None):
        super().__init__()
        bad = [r for r in reps if r not in _REPS]
        if bad:
            raise ValueError(f"unknown representation(s) {bad}; have {sorted(_REPS)}")
        if upsample and upsample < seg:
            raise ValueError(f"rep upsample {upsample} is below the window length "
                             f"{seg}; this stage only interpolates UP")
        self.reps, self.c_in, self.seg, self.mix = tuple(reps), c_in, seg, mix
        #: Resample the 1-D window to this many samples before building the
        #: image. At --seg-ms 250 and FS=50 the window is 12 samples, so a GAF is
        #: 12x12 = 144 pixels and Conv2DTrunk -- which pools twice -- leaves its
        #: last conv a 3x3 map. Interpolating to 48 gives that conv a 12x12 map.
        #: It adds NO information: the extra samples are a smooth function of
        #: the twelve real ones. It buys spatial room for the convolutions, and
        #: the ledger records it so such a run cannot be mistaken for one with
        #: four times the real sampling rate.
        self.upsample = int(upsample or 0)
        self.img = self.upsample or seg
        #: `imageops.ImagePipeline`, or None for the historical behaviour
        #: (representations concatenated raw). The pipeline OWNS the channel
        #: count from here on -- it can fold the representation axis away
        #: entirely -- so the trunk's input width is asked of it rather than
        #: computed from `c_in * len(reps)`.
        self.pipeline = pipeline
        k = pipeline.out_channels if pipeline is not None else c_in * len(self.reps)
        self.trunk = (PretrainedTrunk2D(k, d, backbone) if backbone
                      else Conv2DTrunk(k, d, hidden, cbam=cbam))

    def _resample(self, x: torch.Tensor) -> torch.Tensor:
        """(N, C, seg) -> (N, C, upsample), cubic along time.

        torch has no 1-D cubic mode, so the window is viewed as a height-1 image
        and resampled with `bicubic`, which along a single row IS cubic
        convolution interpolation. `linear` was measurably different, and is the
        thing this is meant to improve on.
        """
        if not self.upsample or x.shape[-1] == self.upsample:
            return x
        n, c, s_ = x.shape
        y = F.interpolate(x.reshape(n * c, 1, 1, s_), size=(1, self.upsample),
                          mode="bicubic", align_corners=False)
        return y.reshape(n, c, self.upsample)

    def to_image(self, x: torch.Tensor) -> torch.Tensor:
        # Each rep is ALREADY (N, C, seg, seg) -- C is the channel axis a Conv2d
        # wants -- so representations concatenate directly along dim 1, giving
        # (N, C*len(reps), seg, seg), representation-major. (Flattening dims 1
        # and 2 here would fold the height axis into channels: 2 signal channels
        # x 24 samples became 48 "channels" of a 48x24 image, which still ran and
        # still trained, just on a nonsense tensor.)
        x = self._resample(x)
        return torch.cat([_REPS[r](x) for r in self.reps], dim=1)

    def forward(self, x: torch.Tensor, n_tokens: int | None = None) -> torch.Tensor:
        img = self.to_image(x)
        if self.pipeline is not None:
            img = self.pipeline(img)
        img = mix_images(img, n_tokens, self.mix, self.training)
        return self.trunk(img)


class CWTFront(nn.Module):
    """Morlet scalogram + a 2-D CNN. Axes are (scale, time), not (time, time),
    which is why this is its own front rather than another channel of
    Rep2DFront -- stacking it there would put two different geometries under one
    convolution kernel."""

    accepts_tokens = True

    def __init__(self, c_in: int, seg: int, d: int = 128, hidden: int = 32,
                 n_scales: int = 32, cbam: bool = False,
                 backbone: str | None = None, mix: MixState | None = None,
                 pipeline=None):
        super().__init__()
        self.c_in, self.n_scales, self.mix = c_in, n_scales, mix
        self.pipeline = pipeline
        k = pipeline.out_channels if pipeline is not None else c_in
        self.trunk = (PretrainedTrunk2D(k, d, backbone) if backbone
                      else Conv2DTrunk(k, d, hidden, cbam=cbam))

    def to_image(self, x: torch.Tensor) -> torch.Tensor:
        return cwt_scalogram(x, self.n_scales)

    def forward(self, x: torch.Tensor, n_tokens: int | None = None) -> torch.Tensor:
        img = self.to_image(x)
        if self.pipeline is not None:
            img = self.pipeline(img)
        img = mix_images(img, n_tokens, self.mix, self.training)
        return self.trunk(img)


#: Fronts whose image has a FREQUENCY axis. `build_front` warns when one is
#: asked for on a window too short to resolve a spectrum -- see SpecFront.
TIME_FREQUENCY_FRONTS = ("stft", "mel", "cwt", "spec")
MIN_SPEC_SAMPLES = 32


def _pipeline(image_ops, image_combine, n_planes: int, c_in: int, image_size: int):
    """The `imageops.ImagePipeline` a front should use, or None.

    None is returned for the default configuration -- no ops, `concat`, native
    size -- so a run that names none of the new flags builds exactly the module
    it built before this stage existed, and its ledger rows stay comparable.
    """
    import imageops as IO
    ops = IO.parse_ops(image_ops) if isinstance(image_ops, str) else tuple(image_ops or ())
    rule = image_combine or "concat"
    if not ops and rule == "concat" and not image_size:
        return None
    return IO.ImagePipeline(ops, rule, n_planes, c_in, image_size)


def build_front(kind: str, c_in: int, seg: int, d: int, hidden: int,
                intra_attn: bool = False, cbam: bool = False,
                backbone: str | None = None, mix: MixState | None = None,
                n_scales: int = 32, reps=None, upsample: int = 0,
                image_ops=(), image_combine: str = "concat", image_size: int = 0,
                spec_kinds=("stft",), n_fft: int = 32, n_bands: int = 16):
    """Factory for the per-token front-end.

    `gaf` is left exactly as it was -- GAFEncoder, no CBAM, no shared trunk --
    because ledger records from it are already published and a silent change to
    the architecture behind a key would make old and new rows incomparable.
    `2d_fusion` is the upgraded path.

    The `image_*` arguments are the 2026-08-26 image stage (`imageops.py`), and
    `spec_kinds` / `n_fft` / `n_bands` drive the time-frequency fronts. Both
    default to the historical behaviour.
    """
    if kind == "minirocket":
        return MiniRocket(c_in, seg, d)
    if kind == "scattering":
        return Scattering(c_in, seg, d)
    if kind == "gaf":
        return GAFEncoder(c_in, seg, d, hidden=max(16, hidden // 2))
    if kind == "linear":
        return LinearFront(c_in, seg, d)
    h = max(16, hidden // 2)
    if kind in TIME_FREQUENCY_FRONTS and seg < MIN_SPEC_SAMPLES:
        print(f"[front] WARNING {kind!r} on a {seg}-sample window: a spectrum needs "
              f">= {MIN_SPEC_SAMPLES} samples to mean anything. Use --scale window or "
              f"--scale span (context.py), or --rep-upsample, before reading this "
              f"run as a time-frequency result.", flush=True)
    if kind == "2d_fusion":
        rr = tuple(reps) if reps else ("gaf", "mtf", "rp")
        return Rep2DFront(c_in, seg, d, h, rr, cbam, backbone, mix, upsample=upsample,
                          pipeline=_pipeline(image_ops, image_combine, len(rr), c_in, image_size))
    if kind in ("mtf", "rp"):
        return Rep2DFront(c_in, seg, d, h, (kind,), cbam, backbone, mix, upsample=upsample,
                          pipeline=_pipeline(image_ops, image_combine, 1, c_in, image_size))
    if kind == "cwt":
        return CWTFront(c_in, seg, d, h, n_scales, cbam, backbone, mix,
                        pipeline=_pipeline(image_ops, image_combine, 1, c_in, image_size))
    if kind in ("stft", "mel", "spec"):
        kk = tuple(spec_kinds) if kind == "spec" else (kind,)
        return SpecFront(c_in, seg, d, h, kk, n_fft, n_bands, n_scales, cbam, backbone, mix,
                         pipeline=_pipeline(image_ops, image_combine, len(kk), c_in, image_size))
    if kind == "multigeom":
        # d is SPLIT, not doubled -- two trunks on 10 participants is already
        # the capacity risk; see MultiGeomFront.
        da, db = d // 2, d - d // 2
        rr = tuple(reps) if reps else ("gaf", "mtf", "rp")
        rep = Rep2DFront(c_in, seg, da, h, rr, cbam, backbone, mix, upsample=upsample,
                         pipeline=_pipeline(image_ops, image_combine, len(rr), c_in, image_size))
        kk = tuple(spec_kinds)
        spec = SpecFront(c_in, seg, db, h, kk, n_fft, n_bands, n_scales, cbam, backbone, mix,
                         pipeline=_pipeline(image_ops, image_combine, len(kk), c_in, image_size))
        return MultiGeomFront(rep, spec, d)
    raise ValueError(f"unknown front-end {kind!r}")


# ---------------------------------------------------------------------------
# TIME-FREQUENCY fronts, for the long spans `context.py` produces
# ---------------------------------------------------------------------------
# WHY THESE ARE SEPARATE FROM `_REPS`. Every entry in `_REPS` returns a
# (seg, seg) TIME-TIME matrix: both axes are the same clock, and a convolution
# kernel means the same thing everywhere in the image. A spectrogram's axes are
# (frequency, time), which a kernel reads completely differently -- a 3x3 patch
# spans three frequency bins and three frames, not three time steps twice.
# Stacking the two geometries as channels of one Conv2d would put both under
# one kernel and is the reason `CWTFront` was already its own class. These
# follow it.
#
# WHY THEY ONLY MAKE SENSE AT scale != chew. A 250 ms window is 12 samples at
# 50 Hz. An STFT of 12 samples has one frame and 7 bins, of which the top few
# are above any frequency chewing occupies -- it is not a spectrogram, it is a
# noisy FFT drawn as a picture. At `scale=window` (a run of chews, ~2 s) and
# `scale=span` (a whole burst, ~25 s) resampled to 128+ samples, it is a real
# time-frequency picture and it is the natural representation of "how the
# pattern changes as chews accumulate". `build_front` warns when a
# time-frequency front is asked for on a window shorter than 32 samples.
def stft_spectrogram(x: torch.Tensor, n_fft: int = 32, hop: int = 0,
                     log: bool = True) -> torch.Tensor:
    """(N, C, S) -> (N, C, F, T) log-magnitude STFT.

    Hann-windowed, `hop = n_fft // 4` by default, reflect-padded so the number
    of frames does not depend on where the span happened to be cut. The DC bin
    is DROPPED: it is the window mean, which `presig` and the per-channel
    normaliser have already made meaningless, and leaving it in gives the
    brightest row of every image to a constant.
    """
    n, c, s = x.shape
    n_fft = int(min(n_fft, max(8, s)))
    hop = int(hop or max(1, n_fft // 4))
    win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    z = torch.stft(x.reshape(n * c, s), n_fft=n_fft, hop_length=hop,
                   win_length=n_fft, window=win, center=True,
                   pad_mode="reflect", normalized=False, return_complex=True)
    mag = z.abs()[:, 1:, :]                       # drop DC
    if log:
        mag = torch.log1p(mag)
    f, t = mag.shape[-2], mag.shape[-1]
    return mag.reshape(n, c, f, t)


def mel_spectrogram(x: torch.Tensor, n_fft: int = 32, n_bands: int = 16,
                    hop: int = 0, fs: int = 50) -> torch.Tensor:
    """STFT magnitude pooled into `n_bands` triangular bands, log-compressed.

    Mel spacing is a model of human hearing and has no business on a 25 Hz
    Nyquist, so the bands here are LINEAR in frequency -- the useful part of the
    idea is the pooling (fewer, wider, overlapping bands = fewer parameters and
    less sensitivity to the exact bin a chew's energy lands in), not the mel
    curve. The name is kept because that is what the pooling step is called.
    """
    spec = stft_spectrogram(x, n_fft, hop, log=False)          # (N, C, F, T)
    f = spec.shape[-2]
    edges = torch.linspace(0, f - 1, n_bands + 2, device=x.device, dtype=x.dtype)
    fb = torch.zeros(n_bands, f, device=x.device, dtype=x.dtype)
    idx = torch.arange(f, device=x.device, dtype=x.dtype)
    for b in range(n_bands):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        rise = (idx - lo) / (mid - lo + 1e-6)
        fall = (hi - idx) / (hi - mid + 1e-6)
        fb[b] = torch.clamp(torch.minimum(rise, fall), min=0.0)
    fb = fb / (fb.sum(dim=1, keepdim=True) + 1e-6)
    out = torch.einsum("bf,ncft->ncbt", fb, spec)
    return torch.log1p(out)


_SPECS = {"stft": lambda x, **kw: stft_spectrogram(x, kw.get("n_fft", 32)),
          "mel": lambda x, **kw: mel_spectrogram(x, kw.get("n_fft", 32),
                                                 kw.get("n_bands", 16)),
          "cwt": lambda x, **kw: cwt_scalogram(x, kw.get("n_scales", 32))}


class SpecFront(nn.Module):
    """One or more (frequency, time) representations -> a 2-D CNN.

    Same role as `Rep2DFront` on the other geometry, and it takes the same
    `imageops.ImagePipeline`, so every image op and combination rule is
    available on spectrograms too. Images are resized to a square by the
    pipeline's `size` when one is given, because an STFT of a 128-sample span
    is 15x33 and a conv stack that pools twice leaves 3x8 -- enough to train on,
    but the pretrained backbones want something squarer.
    """

    accepts_tokens = True

    def __init__(self, c_in: int, seg: int, d: int = 128, hidden: int = 32,
                 kinds=("stft",), n_fft: int = 32, n_bands: int = 16,
                 n_scales: int = 32, cbam: bool = False,
                 backbone: str | None = None, mix=None, pipeline=None):
        super().__init__()
        bad = [k for k in kinds if k not in _SPECS]
        if bad:
            raise ValueError(f"unknown spectrogram kind(s) {bad}; have {sorted(_SPECS)}")
        self.kinds = tuple(kinds)
        self.c_in, self.seg, self.mix = c_in, seg, mix
        self.kw = {"n_fft": n_fft, "n_bands": n_bands, "n_scales": n_scales}
        self.pipeline = pipeline
        k = pipeline.out_channels if pipeline is not None else c_in * len(self.kinds)
        self.trunk = (PretrainedTrunk2D(k, d, backbone) if backbone
                      else Conv2DTrunk(k, d, hidden, cbam=cbam))

    def to_image(self, x: torch.Tensor) -> torch.Tensor:
        imgs = [_SPECS[k](x, **self.kw) for k in self.kinds]
        # Different kinds give different frequency-axis heights (an STFT's
        # n_fft/2 bins vs `n_bands` vs `n_scales`). Concatenating them as
        # channels requires one height, so everything is resized to the FIRST
        # kind's grid -- named first in --spec-kinds, which is therefore the one
        # whose resolution is preserved.
        h, w = imgs[0].shape[-2], imgs[0].shape[-1]
        imgs = [im if im.shape[-2:] == (h, w)
                else F.interpolate(im, size=(h, w), mode="bilinear", align_corners=False)
                for im in imgs]
        return torch.cat(imgs, dim=1)

    def forward(self, x: torch.Tensor, n_tokens: int | None = None) -> torch.Tensor:
        img = self.to_image(x)
        if self.pipeline is not None:
            img = self.pipeline(img)
        img = mix_images(img, n_tokens, self.mix, self.training)
        return self.trunk(img)


class MultiGeomFront(nn.Module):
    """A (time, time) front and a (frequency, time) front on the same window,
    concatenated at the EMBEDDING level rather than the pixel level.

    This is the only correct way to combine the two geometries: each keeps its
    own convolution stack, so a kernel never has to mean two things, and the
    fusion happens where both branches are already vectors. The cost is two
    trunks -- roughly double the encoder parameters -- which on 10 participants
    is a real risk, so `d` is SPLIT between the branches rather than doubled.
    """

    accepts_tokens = True

    def __init__(self, rep: nn.Module, spec: nn.Module, d: int):
        super().__init__()
        self.rep, self.spec = rep, spec
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, n_tokens: int | None = None) -> torch.Tensor:
        a = self.rep(x, n_tokens) if getattr(self.rep, "accepts_tokens", False) else self.rep(x)
        b = self.spec(x, n_tokens) if getattr(self.spec, "accepts_tokens", False) else self.spec(x)
        return self.proj(torch.cat([a, b], dim=-1))

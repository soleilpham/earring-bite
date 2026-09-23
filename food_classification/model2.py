"""Rebuilt architectures, after the audit in AUDIT.md.

WHAT WAS WRONG WITH model.py, and what this changes. Each numbered item is a
confirmed finding, reproduced by a test before the fix was written.

  (5) WITHDRAWN. I claimed the old global-average readout destroyed chew order,
      based on a random-init probe. Two learned probes refuted it: old ChewGram
      scores 1.000 on "is the sequence ramping up or down" AND 1.000 on "is the
      single marked chew in the first or second half" (pure absolute position,
      no gradient cue), both against chance 0.500. Its conv spans adjacent chew
      rows before pooling. The per-chew encoder here is therefore NOT justified
      by order-awareness -- it is justified by (3), (6), (7) and (19) below.
      It does buy an explicit, inspectable per-chew attention distribution,
      which the old readout could not provide.
  (6) Zero-padded chews became a nonzero constant after z-scoring and were
      convolved as real signal, because ChewGram has no mask.
      FIX: `valid` mask threaded end to end; padded chews are excluded from
      attention and from pooling.
  (3) Two `MaxPool2d(2)` over the chew axis collapsed it to ONE row for
      tcpb<=7 and CRASHED for tcpb<=3.
      FIX: pooling now happens only inside a chew (over the 25-sample axis).
      The chew axis is never pooled by the CNN, so every chew count >=1 works
      and none of them degenerate.
  (4) The three "resolutions" were nested prefixes at an identical 500ms
      per-chew window -- the 12-chew tensor was byte-identical to the first 12
      rows of the 16-chew tensor. Nothing differed in temporal resolution.
      FIX: `MultiScaleChewNet` takes genuinely different views (see data2.py's
      `zoom` and `stride` scales) and fuses them with a per-sample gate.
  (8) Inter-chew interval was discarded entirely (median 268ms of every gap
      unseen). FIX: optional `dt` input, projected and added to each chew token.
  (18) A "frozen" encoder still updated its BatchNorm running stats.
      FIX: `JEPAClassifier.train()` is overridden to keep a frozen encoder in
      eval mode.
  (19) JEPA targets silently became ZERO vectors whenever the interpolated mask
      missed every feature-map row -- 62% of samples at the configuration
      reported on the 13-08 page.
      FIX: the chew axis is preserved, so a chew mask indexes chew tokens
      DIRECTLY with no interpolation and no possible vanishing. An assertion
      makes a zero target impossible rather than silent.
  (7) The old encoder silently accepted the wrong chew count.
      FIX: explicit shape validation.

LATER ADDITIONS (2026-08-13, four invariance features). All are OFF by default,
so every pre-existing configuration behaves bit-identically:

  * `GradientReversal` / `DomainClassifier` -- DANN-style adversarial removal of
    participant identity from the embedding. The roadblock this package keeps
    hitting is that 10 participants is not enough for LOSO to be stable, and a
    plausible mechanism is that the encoder is using per-person physiology as a
    shortcut. This makes that shortcut actively costly.
  * `PerChewEncoder(intra_attn=True)` -- a self-attention block over the WITHIN-
    chew sample axis before the average pool, so where in the micro-window the
    informative morphology sits can vary per sample instead of being blurred by
    a uniform mean.
  * `augment_batch_torch` -- SpecAugment-style masking + time warp as torch ops,
    used to build the two views the contrastive objective needs (data2.py holds
    the numpy versions used for static dataset expansion).
  * `ProjectionHead` / `nt_xent` -- SimCLR contrastive pretraining as an
    alternative to `ChewJEPA`, learning augmentation-invariance before any
    label is attached.
"""
from __future__ import annotations

import copy
import os
import sys

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Feature 1: gradient reversal (DANN)
# ---------------------------------------------------------------------------
class _GradReverse(torch.autograd.Function):
    """Identity forward, negated-and-scaled gradient backward."""

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Second return is None: `lambd` is a plain float, not a tensor input.
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class DomainClassifier(nn.Module):
    """Predicts WHICH PARTICIPANT an embedding came from, from behind a
    gradient-reversal layer. It is trained to succeed; the reversal means the
    encoder is simultaneously trained to make it fail."""

    def __init__(self, d: int, n_domains: int, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_domains))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _pick_nhead(d: int, prefer: int = 4) -> int:
    """Largest head count <= `prefer` that divides `d` (nn.MultiheadAttention
    requires embed_dim % num_heads == 0, and --dim is user-settable)."""
    for h in (prefer, 2, 1):
        if d % h == 0:
            return h
    return 1


class PerChewEncoder(nn.Module):
    """(B, T, C, seg) -> (B, T, d). Encodes each chew independently.

    The CNN pools ONLY along the within-chew sample axis, never along the chew
    axis -- that is what fixes finding (3): the chew count can be 1 or 400 and
    the geometry is unaffected, nothing degenerates, nothing crashes.

    Conv1d rather than Conv2d because a chew micro-window is a short 1D signal
    per channel (25 samples at 500ms/50Hz); treating the (chew, sample) grid as
    an image was what invited pooling across chews in the first place.

    `intra_attn` inserts a self-attention block over the within-chew sample
    axis before that pool. `AdaptiveAvgPool1d` weights every position in the
    micro-window equally, so a sharp bite at the start of the window and a slow
    grind across the middle average to something similar. Self-attention lets
    the model decide WHERE in the window the informative morphology is, per
    sample, before collapsing it.

    `front` swaps the learned conv trunk for a deterministic transform
    (`minirocket`, `scattering`, `gaf` -- see encoders.py). With those, the
    only trainable parameters in the per-chew stage are a single projection,
    which is the point: a CNN trained on 10 people can learn a per-person
    filter bank, a fixed transform cannot.
    """

    def __init__(self, c_in: int, seg: int, d: int = 128, hidden: int = 64,
                intra_attn: bool = False, front: str = "cnn",
                front_opts: dict | None = None):
        super().__init__()
        self.c_in, self.seg, self.d = c_in, seg, d
        self.front = front
        if front != "cnn":
            import encoders as _E
            self.alt = _E.build_front(front, c_in, seg, d, hidden,
                                      **(front_opts or {}))
            self.intra_attn = False       # attention is over conv time-steps only
            return
        self.intra_attn = intra_attn
        # Split from the old single Sequential so attention can sit between the
        # conv trunk and the pool. Same layers, same order, same behaviour when
        # intra_attn is off.
        self.conv = nn.Sequential(
            nn.BatchNorm1d(c_in),
            nn.Conv1d(c_in, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden, hidden * 2, 3, padding=1), nn.BatchNorm1d(hidden * 2), nn.GELU(),
            nn.Conv1d(hidden * 2, d, 3, padding=1), nn.BatchNorm1d(d), nn.GELU(),
        )
        if intra_attn:
            self.attn = nn.TransformerEncoderLayer(
                d_model=d, nhead=_pick_nhead(d), dim_feedforward=2 * d, dropout=0.1,
                activation="gelu", batch_first=True, norm_first=True)
        self.pool = nn.AdaptiveAvgPool1d(1)   # pools WITHIN a chew only

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[2] != self.c_in or x.shape[3] != self.seg:
            raise ValueError(f"expected (B, T, {self.c_in}, {self.seg}), got {tuple(x.shape)}")
        b, t, c, s = x.shape
        if self.front != "cnn":
            flat = x.reshape(b * t, c, s)
            # The 2-D fronts need the token count to mix per SAMPLE rather than
            # per chew; the 1-D fronts neither need nor accept it.
            out = (self.alt(flat, n_tokens=t)
                   if getattr(self.alt, "accepts_tokens", False) else self.alt(flat))
            return out.reshape(b, t, self.d)
        h = self.conv(x.reshape(b * t, c, s))          # (B*T, d, L)
        if self.intra_attn:
            h = self.attn(h.transpose(1, 2)).transpose(1, 2)   # attend over L
        return self.pool(h).squeeze(-1).reshape(b, t, self.d)


class MaskedAttnPool(nn.Module):
    """Order-aware, mask-respecting pooling over chew tokens.

    Replaces the global average that made the old readout order-blind.

    THE POSITION EMBEDDING MUST REACH THE VALUES, NOT JUST THE SCORES. Attention
    pooling computes sum_i w_i * v_i. If the values carry no position
    information, the operation is permutation-COVARIANT: reverse the chews and
    the weights reverse with them, leaving the sum identical. The first version
    of this class added `pos` only inside the score and pooled the raw tokens,
    and it measured 0.001 relative change under a full sequence reversal --
    MORE order-blind than the global average it was written to replace. Pooling
    the position-augmented tokens `h` is the fix.

    `pos_scale` multiplies the embedding because at std=0.02 the position term
    is negligible against the token magnitudes at initialization, so the
    readout starts out effectively order-free and has to learn its way out.

    Padded chews get -inf attention logits so they cannot contribute. Returns
    the pooled vector and the attention weights, so which chews the model used
    is inspectable rather than assumed.
    """

    def __init__(self, d: int, max_chews: int, hidden: int = 64, pos_scale: float = 1.0):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(max_chews, d) * 0.02)
        self.pos_scale = pos_scale
        self.score = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, tok: torch.Tensor, valid: torch.Tensor | None = None):
        b, t, d = tok.shape
        h = tok + self.pos_scale * self.pos[:t][None]
        logit = self.score(h).squeeze(-1)                       # (B, T)
        if valid is not None:
            # An all-invalid row would make softmax NaN; treat it as all-valid,
            # the same repair food_prediction.zoo.ChewNet documents.
            valid = valid | (~valid.any(dim=1, keepdim=True))
            logit = logit.masked_fill(~valid, float("-inf"))
        w = torch.softmax(logit, dim=1)
        # Pool `h` (token + position), NOT `tok` -- see the class docstring.
        return (h * w.unsqueeze(-1)).sum(dim=1), w


class ChewSeqEncoder(nn.Module):
    """Per-chew CNN -> optional rhythm bias -> order-aware masked pooling.

    `readout`:
      `attn` -- masked attention pooling (default)
      `gru`  -- bidirectional GRU over the chew sequence, masked via
                packed sequences; strictly order-sensitive
    """

    def __init__(self, c_in: int, seg: int, max_chews: int, d: int = 128,
                hidden: int = 64, readout: str = "attn", use_dt: bool = True,
                intra_attn: bool = False, front: str = "cnn",
                front_opts: dict | None = None, token_delta: bool = False):
        super().__init__()
        if readout not in ("attn", "gru", "mamba"):
            raise ValueError(f"readout must be attn|gru|mamba, got {readout!r}")
        self.token_delta = bool(token_delta)
        if self.token_delta:
            # Concatenate-then-project rather than widening the readout, so
            # feat_dim stays d and MaskedAttnPool, the GRU, SelectiveSSM,
            # SeqClassifier and the JEPA/contrastive heads all need no change.
            self.delta_proj = nn.Linear(2 * d, d)
        self.enc = PerChewEncoder(c_in, seg, d, hidden, intra_attn=intra_attn,
                                  front=front, front_opts=front_opts)
        self.readout, self.use_dt = readout, use_dt
        self.feat_dim = d
        if use_dt:
            # Finding (8): the inter-chew interval was thrown away entirely.
            # A 2-layer MLP so the response can be non-monotonic (very short and
            # very long gaps can both be informative, differently).
            self.dt_proj = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, d))
        if readout == "attn":
            self.pool = MaskedAttnPool(d, max_chews)
        elif readout == "mamba":
            # Selective SSM over the chew sequence, then a masked mean over
            # the valid chews. Pure PyTorch -- see encoders.SelectiveSSM for
            # why mamba_ssm itself is not usable here.
            import encoders as _E
            self.ssm = _E.SelectiveSSM(d)
        else:
            self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)

    def tokens(self, x, dt=None, valid=None):
        tok = self.enc(x)
        if self.use_dt and dt is not None:
            tok = tok + self.dt_proj(dt.unsqueeze(-1))
        if self.token_delta:
            # THE BOLUS TRAJECTORY. A food is not the same object at chew 1 and
            # chew 30 -- a carrot starts hard and ends a paste -- so what
            # separates foods may be the RATE at which the embedding moves, not
            # where it sits. The readout does see the sequence, but a GRU has to
            # infer a difference across its own nonlinearity; handing it
            # E_t - E_{t-1} directly makes the trajectory a first-class input.
            #
            # Two things MUST be masked or the delta is worse than nothing:
            # position 0 has no predecessor, and a step from a padded chew into
            # a real one is a difference against zeros. Both are zeroed, so the
            # projection sees "no information" rather than a fabricated jump --
            # bursts are ragged and `--max-chews 32` pads most of them.
            d = torch.zeros_like(tok)
            d[:, 1:] = tok[:, 1:] - tok[:, :-1]
            if valid is not None:
                v = valid.to(tok.dtype)
                pair = torch.zeros_like(v)
                pair[:, 1:] = v[:, 1:] * v[:, :-1]
                d = d * pair.unsqueeze(-1)
            tok = self.delta_proj(torch.cat([tok, d], dim=-1))
        return tok

    def forward_tokens(self, x, valid=None, dt=None):
        """PER-CHEW representations: (B, T, feat_dim), one vector per chew.

        `forward` collapses the chew sequence into ONE vector per sample; this
        keeps the sequence. It is what makes a tile a per-chew prediction while
        `--readout` still means something: the GRU and the selective SSM are
        both run over the whole sequence, so chew t's representation is
        contextualised by its neighbours, and only the reduction is dropped.

        NOTE ON `--readout attn`. MaskedAttnPool exists to REDUCE, so there is
        no per-token output to take from it -- this returns the raw tokens,
        which are contextualised only when `--intra-attn` is on. Under sequence
        labelling `gru` and `mamba` are the readouts that actually carry
        context; `attn` degenerates to a per-chew classifier.

        Output width is `feat_dim` (= d) on every path: the GRU is bidirectional
        with d//2 per direction, and SelectiveSSM preserves d.
        """
        tok = self.tokens(x, dt, valid)
        if self.readout == "attn":
            return tok
        if self.readout == "mamba":
            return self.ssm(tok, valid)
        lens = (valid.sum(dim=1).clamp(min=1).cpu() if valid is not None
                else torch.full((tok.shape[0],), tok.shape[1]))
        packed = nn.utils.rnn.pack_padded_sequence(tok, lens, batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.gru(packed)
        # total_length pins the padded width to T. Without it a batch whose
        # longest row is shorter than max_chews comes back narrower than
        # `valid`, and the per-chew loss silently misaligns.
        seq, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                  total_length=tok.shape[1])
        return seq

    def forward(self, x, valid=None, dt=None, return_attn: bool = False):
        tok = self.tokens(x, dt, valid)
        if self.readout == "attn":
            out, w = self.pool(tok, valid)
            return (out, w) if return_attn else out
        if self.readout == "mamba":
            h = self.ssm(tok, valid)
            if valid is None:
                out = h.mean(dim=1)
            else:
                # Masked mean: padded chews must not dilute the average. An
                # all-invalid row is treated as all-valid (same repair as
                # MaskedAttnPool) rather than dividing by zero.
                m = (valid | (~valid.any(dim=1, keepdim=True))).unsqueeze(-1).to(h.dtype)
                out = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            return (out, None) if return_attn else out
        lens = (valid.sum(dim=1).clamp(min=1).cpu() if valid is not None
                else torch.full((tok.shape[0],), tok.shape[1]))
        packed = nn.utils.rnn.pack_padded_sequence(tok, lens, batch_first=True,
                                                   enforce_sorted=False)
        _, h = self.gru(packed)
        out = torch.cat([h[0], h[1]], dim=1)
        return (out, None) if return_attn else out


class MultiScaleChewNet(nn.Module):
    """Genuinely multi-scale: one encoder per VIEW, fused by a per-sample gate.

    Unlike the old `MultiResChewGram`, the views handed in here are not nested
    prefixes of one another -- data2.py builds them at different temporal zooms
    (different micro-window widths) or different chew strides, so the branches
    actually see different things. The gate is unchanged in spirit: a softmax
    over per-branch scores, computed per sample.
    """

    def __init__(self, c_in: int, segs: list[int], max_chews: int, n_classes: int,
                d: int = 128, hidden: int = 64, readout: str = "attn",
                use_dt: bool = True, dropout: float = 0.3, gate_hidden: int = 64,
                intra_attn: bool = False, front: str = "cnn"):
        super().__init__()
        self.branches = nn.ModuleList([
            ChewSeqEncoder(c_in, s, max_chews, d, hidden, readout, use_dt, intra_attn, front)
            for s in segs])
        self.segs = list(segs)
        self.gate = nn.Sequential(nn.Linear(d, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 128), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, xs, valid=None, dts=None, return_gate: bool = False):
        embs = []
        for i, br in enumerate(self.branches):
            dt = dts[i] if dts is not None else None
            embs.append(br(xs[i], valid, dt))
        pyr = torch.stack(embs, dim=1)                       # (B, n_branch, d)
        w = torch.softmax(self.gate(pyr), dim=1)             # per-sample
        fused = (pyr * w).sum(dim=1)
        out = self.head(fused)
        return (out, w.squeeze(-1)) if return_gate else out


class BurstFCN(nn.Module):
    """Fully-convolutional net over a WHOLE BURST of continuous signal.

    This bypasses chew tokenization completely: no per-chew windows, no tiling,
    no `n_chews`. The input is (B, C, L) of raw contiguous signal for a burst,
    zero-padded to the batch's longest burst, with a (B, L) sample mask. A
    stack of dilated 1D convolutions slides over the whole thing and a masked
    global average pool collapses the variable length to one vector.

    Why a MASKED pool rather than AdaptiveAvgPool1d: bursts differ in length by
    more than 10x here, so padding to the longest and averaging over the full
    padded length would scale every short burst's activations down by its
    padding fraction -- turning "how long was this burst" into a feature. The
    mask makes the pool an average over real samples only.
    """

    def __init__(self, c_in: int, n_classes: int, hidden: int = 64, d: int = 128,
                dropout: float = 0.3):
        super().__init__()
        self.c_in = c_in
        self.net = nn.Sequential(
            nn.BatchNorm1d(c_in),
            nn.Conv1d(c_in, hidden, 7, padding=3), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Conv1d(hidden, hidden * 2, 5, padding=8, dilation=4), nn.BatchNorm1d(hidden * 2), nn.GELU(),
            nn.Conv1d(hidden * 2, d, 3, padding=8, dilation=8), nn.BatchNorm1d(d), nn.GELU(),
        )
        self.feat_dim = d
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 128), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(128, n_classes))

    def features(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # Zero the padded samples BEFORE the convolutions, not just before the
        # pool. The conv stack has a receptive field of ~50 samples, so
        # whatever sits in the padded region bleeds into the last real
        # samples' activations; masking only at the pool leaves that leak in
        # place. Zeroing here makes the leak a leak of zeros -- the ordinary,
        # unavoidable boundary behaviour of a padded convolution.
        if mask is not None:
            x = x * (mask > 0.5).unsqueeze(1).to(x.dtype)
        h = self.net(x)                                     # (B, d, L')
        if mask is None:
            return h.mean(dim=2)
        # The conv stack is length-preserving (padding matches dilation), so
        # the sample mask still lines up; assert rather than assume.
        if mask.shape[1] != h.shape[2]:
            m = F.interpolate(mask.unsqueeze(1).float(), size=h.shape[2], mode="nearest").squeeze(1)
        else:
            m = mask.to(h.dtype)
        m = (m > 0.5).to(h.dtype)
        m = torch.where(m.sum(dim=1, keepdim=True) > 0, m, torch.ones_like(m))
        return (h * m.unsqueeze(1)).sum(dim=2) / m.sum(dim=1, keepdim=True).clamp_min(1.0)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.features(x, mask))


class ChewJEPA(nn.Module):
    """JEPA over chew TOKENS, which removes the zero-target failure entirely.

    Finding (19): the old version pooled the target off a conv feature map
    whose row count no longer matched the chew count, so the mask had to be
    interpolated -- and when it landed between rows it vanished, producing a
    zero target for up to 62% of samples at the reported configuration.

    Here the encoder keeps one token PER CHEW, so a chew mask indexes tokens
    directly. No interpolation, no vanishing; `forward` asserts the mask is
    non-empty rather than silently degrading.
    """

    def __init__(self, c_in: int, seg: int, max_chews: int, d: int = 128,
                hidden: int = 64, ema: float = 0.996, use_dt: bool = True):
        super().__init__()
        self.ema, self.d = ema, d
        self.context = ChewSeqEncoder(c_in, seg, max_chews, d, hidden, "attn", use_dt)
        self.target = copy.deepcopy(self.context)
        self.target.requires_grad_(False)
        self.mask_token = nn.Parameter(torch.zeros(c_in, seg))
        nn.init.normal_(self.mask_token, std=0.02)
        self.pos = nn.Parameter(torch.randn(max_chews, d) * 0.02)
        self.predictor = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, d))

    def apply_mask(self, x, mask):
        """x (B, T, C, seg); mask (B, T) bool. Masked chews are REPLACED by the
        learnable token -- a CNN needs a dense grid, and a learnable token is
        distinguishable from genuinely quiet signal in a way zeros are not."""
        m = mask[:, :, None, None]
        return torch.where(m, self.mask_token[None, None].expand_as(x), x)

    @torch.no_grad()
    def update_target(self):
        for tp, cp in zip(self.target.parameters(), self.context.parameters()):
            tp.mul_(self.ema).add_(cp.detach(), alpha=1.0 - self.ema)
        for tb, cb in zip(self.target.buffers(), self.context.buffers()):
            tb.copy_(cb)

    def forward(self, x, mask, valid=None, dt=None):
        if not bool(mask.any(dim=1).all()):
            raise ValueError("every sample must have at least one masked chew")
        with torch.no_grad():
            self.target.eval()
            ttok = self.target.tokens(x, dt)                    # (B, T, d) -- per CHEW
            w = mask.float().unsqueeze(-1)
            tgt = (ttok * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        ctx = self.context(self.apply_mask(x, mask), valid, dt)
        pw = mask.float()
        pos = (pw @ self.pos[:mask.shape[1]]) / pw.sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.predictor(torch.cat([ctx, pos], dim=1)), tgt


#: Which modality a feature channel belongs to. Used only to split channels
#: into late-fusion branches -- everything else in this package treats the
#: channel list as flat.
_OPTICAL_PREFIX = ("ppg",)


def split_modalities(feature_names: list[str]) -> tuple[list[int], list[int]]:
    """(optical indices, inertial indices) into the channel axis.

    ppg_* is optical; acc/jerk/pos are inertial. A name matching neither is put
    with the optical group rather than dropped, because silently discarding a
    requested channel is worse than fusing it in the wrong branch -- the branch
    assignment is a modelling choice, losing a channel is a bug.
    """
    opt, iner = [], []
    for i, nm in enumerate(feature_names):
        (opt if nm.startswith(_OPTICAL_PREFIX) or not nm.startswith(("acc", "jerk", "pos"))
         else iner).append(i)
    return opt, iner


class LateFusionSeqEncoder(nn.Module):
    """One ChewSeqEncoder per modality, concatenated AFTER each has pooled.

    WHY THIS EXISTS. The default path is early fusion: every requested channel
    is stacked on the channel axis of one encoder, and with `--front 2d_fusion`
    C signal channels become C*3 image channels feeding one 2-D CNN. The
    stage-3 sweep measured what that costs -- `ppg_green` alone scored 0.3043
    pooled block macro-F1 and `jerk_mag` alone 0.2898, but the two TOGETHER
    dropped to 0.2540, the only configuration whose confidence interval covered
    zero on the strength of a change that merely ADDED information. Two
    modalities with unrelated noise (PPG carries heart rate, the IMU carries
    footsteps) sharing one set of early conv filters is the standard reason for
    that shape.

    Late fusion gives each modality its own front, readout and pooled
    embedding, and only then concatenates, so the classifier can weight them
    instead of the first conv layer having to. The inertial branch is
    deliberately narrower (`d_aux`, default d//2): on 10 participants it is
    there to confirm jaw movement, not to be a second full model.

    Drop-in for ChewSeqEncoder -- exposes `feat_dim` and the same
    forward(x, valid, dt) -- so SeqClassifier, the JEPA/contrastive paths and
    the GRL head need no changes.
    """

    def __init__(self, groups: list[list[int]], seg: int, max_chews: int,
                 fronts: list[str], dims: list[int], hidden: int = 64,
                 readout: str = "gru", use_dt: bool = True,
                 intra_attn: bool = False, front_opts: list | None = None,
                 token_delta: bool = False):
        super().__init__()
        if not groups or any(not g for g in groups):
            raise ValueError("late fusion needs at least one non-empty channel group")
        if not (len(groups) == len(fronts) == len(dims)):
            raise ValueError("groups, fronts and dims must line up")
        self.groups = [list(g) for g in groups]
        opts = front_opts or [None] * len(groups)
        self.branches = nn.ModuleList([
            # dt goes to the FIRST branch only. Every branch sees the same chew
            # sequence, so adding the rhythm embedding to each would inject one
            # signal several times and let the head double-count it.
            ChewSeqEncoder(len(g), seg, max_chews, d=dm, hidden=hidden,
                           readout=readout, use_dt=(use_dt and i == 0),
                           intra_attn=intra_attn, front=fr, front_opts=op,
                           # Each branch has its own token sequence, so each gets
                           # its own trajectory. Passing it to the primary only
                           # would make --token-delta mean something different
                           # under late fusion than under early.
                           token_delta=token_delta)
            for i, (g, fr, dm, op) in enumerate(zip(self.groups, fronts, dims, opts))])
        self.feat_dim = sum(b.feat_dim for b in self.branches)

    def freeze_primary(self, freeze: bool = True) -> None:
        """Freeze ONLY the optical branch, leaving the inertial one trainable.

        This is what makes "frozen pretrained optical + a new inertial branch"
        expressible. `SeqClassifier(freeze=True)` freezes the whole encoder,
        which for late fusion would freeze a randomly-initialised inertial
        branch too and leave nothing to train but the head.

        `train()` is overridden alongside it, because requires_grad_(False) does
        NOT stop BatchNorm running statistics from updating -- that was audit
        finding 18, and it would silently let the "frozen" optical branch drift
        against the very data it is supposed to be fixed on.
        """
        self._primary_frozen = bool(freeze)
        self.branches[0].requires_grad_(not freeze)

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "_primary_frozen", False):
            self.branches[0].eval()
        return self

    def forward(self, x, valid=None, dt=None):
        # x is (B, T, C, seg); each branch sees only its own channels.
        outs = []
        for i, (b, idx) in enumerate(zip(self.branches, self.groups)):
            xi = x[:, :, idx, :]
            di = dt if i == 0 else None
            if i == 0 and getattr(self, "_primary_frozen", False):
                # no_grad as well as requires_grad_: it also saves the activation
                # memory, which is the point of freezing a branch you are not
                # training.
                with torch.no_grad():
                    outs.append(b(xi, valid, di))
            else:
                outs.append(b(xi, valid, di))
        return torch.cat(outs, dim=-1)


class SeqClassifier(nn.Module):
    """Encoder + head, with a `freeze` that actually freezes.

    Finding (18): the old `JEPAClassifier` left a frozen encoder in train mode,
    so its BatchNorm running statistics kept adapting to the training split.
    `train()` is overridden here to hold a frozen encoder in eval mode.

    Finding (15): the head is the SAME module used by the from-scratch
    baseline, so a pretrained-vs-scratch comparison differs only in the
    initial weights.

    `n_domains > 0` attaches a `DomainClassifier` behind a gradient-reversal
    layer (feature 1). `grl_lambda` is a plain attribute rather than a
    constructor constant so the training loop can ramp it per step -- DANN is
    unstable if the adversary is at full strength from step 0.
    """

    def __init__(self, encoder: ChewSeqEncoder, n_classes: int, dropout: float = 0.3,
                freeze: bool = False, n_domains: int = 0, grl_lambda: float = 1.0):
        super().__init__()
        self.encoder, self.frozen = encoder, freeze
        if freeze:
            self.encoder.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.feat_dim, 128),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(128, n_classes))
        self.grl_lambda = float(grl_lambda)
        self.domain_head = (DomainClassifier(encoder.feat_dim, n_domains, dropout=dropout)
                            if n_domains > 0 else None)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()          # keeps BN running stats fixed
        return self

    def forward_per_chew(self, x, valid=None, dt=None):
        """(B, T, n_classes) -- ONE PREDICTION PER CHEW.

        The head is the same module `forward` uses; nn.Linear applies to the
        last axis, so it broadcasts over T without a parameter change. That is
        deliberate: a per-chew run and a per-tile run differ in the reduction,
        not in capacity.
        """
        if self.frozen:
            with torch.no_grad():
                f = self.encoder.forward_tokens(x, valid, dt)
        else:
            f = self.encoder.forward_tokens(x, valid, dt)
        return self.head(f)

    def forward(self, x, valid=None, dt=None, return_domain: bool = False):
        if self.frozen:
            with torch.no_grad():
                f = self.encoder(x, valid, dt)
        else:
            f = self.encoder(x, valid, dt)
        out = self.head(f)
        if return_domain:
            if self.domain_head is None:
                raise ValueError("return_domain=True but this SeqClassifier has no domain head "
                                 "(construct it with n_domains > 0)")
            return out, self.domain_head(grad_reverse(f, self.grl_lambda))
        return out


# ---------------------------------------------------------------------------
# Features 2 + 4: torch-side augmentation and the contrastive objective
# ---------------------------------------------------------------------------
class ProjectionHead(nn.Module):
    """SimCLR projection head. The contrastive loss is applied to `z`, not to
    the encoder embedding itself -- keeping the invariance pressure one layer
    away from the representation that gets fine-tuned is the whole point of
    the design, and dropping it measurably hurts SimCLR."""

    def __init__(self, d: int, hidden: int = 256, out: int = 128):
        super().__init__()
        #: Exposed so a caller (the MoCo queue) can size itself to this head
        #: rather than re-deriving the width and getting it wrong.
        self.out_dim = int(out)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def augment_batch_torch(x: torch.Tensor, amp: float = 0.15, noise: float = 0.05,
                        chan_p: float = 0.2, time_frac: float = 0.2,
                        warp: float = 0.1, wander: float = 0.0) -> torch.Tensor:
    """SpecAugment-style view generation on an ALREADY-NORMALIZED batch.

    x: (B, T, C, S). Applies, per sample: per-channel amplitude scaling, a
    within-chew time warp, whole-channel dropout, a contiguous chew-axis time
    mask, additive Gaussian noise, and (optionally) a slow baseline drift.

    THE WARP IS THE CADENCE-INVARIANCE VIEW and it was already here -- the
    micro-window is resampled at a rate in [1-warp, 1+warp], so a hard bite that
    took 200 ms and one that took 300 ms become the same positive pair. The
    drift (`wander`) is the COUPLING-INVARIANCE view added on 2026-08-16: a
    half-cycle baseline shift, the same shape data2._baseline_wander applies
    offline, so the encoder is pushed to ignore the earring settling on the
    earlobe and read the micro-transient instead.

    Operates post-normalization on purpose, so "zero" means "the channel's
    mean" -- masking raw pre-normalization values would both leave a nonzero
    constant after z-scoring (audit finding 6) and shift the very statistics
    the normalizer is about to fit. Uses the global torch RNG, which
    `train2.run_fold` seeds per fold.
    """
    b, t, c, s = x.shape
    out = x
    if amp > 0:
        out = out * (1 + (torch.rand(b, 1, c, 1, device=x.device, dtype=x.dtype) * 2 - 1) * amp)
    if wander > 0 and s > 1:
        # Half-cycle sine, random phase and sign per (sample, channel), scaled
        # by that row's own std so one setting means the same on a PPG channel
        # and on an accelerometer one. Matches data2._baseline_wander.
        tt = torch.linspace(0.0, math.pi, s, device=x.device, dtype=x.dtype).view(1, 1, 1, s)
        ph = torch.rand(b, 1, c, 1, device=x.device, dtype=x.dtype) * math.pi
        sg = torch.where(torch.rand(b, 1, c, 1, device=x.device, dtype=x.dtype) < 0.5, -1.0, 1.0)
        amp_w = torch.rand(b, 1, c, 1, device=x.device, dtype=x.dtype) * wander
        sd = out.std(dim=(1, 3), keepdim=True).clamp_min(1e-6)
        out = out + sg * torch.sin(tt + ph) * amp_w * sd
    if warp > 0 and s > 1:
        # Resample each chew's micro-window at a stretched/compressed rate,
        # clamping at the edges (crop when faster, edge-pad when slower).
        f = 1 + (torch.rand(b, 1, 1, 1, device=x.device, dtype=x.dtype) * 2 - 1) * warp
        coords = (torch.arange(s, device=x.device, dtype=x.dtype).view(1, 1, 1, s) * f).clamp(0, s - 1)
        i0 = coords.floor()
        frac = coords - i0
        i0 = i0.long()
        i1 = (i0 + 1).clamp(max=s - 1)
        out = (out.gather(3, i0.expand(b, t, c, s)) * (1 - frac)
               + out.gather(3, i1.expand(b, t, c, s)) * frac)
    if chan_p > 0 and c > 1:
        keep = (torch.rand(b, 1, c, 1, device=x.device) >= chan_p).to(x.dtype)
        # Never drop every channel -- an all-zero sample carries no gradient
        # signal and would just be noise in the contrastive batch.
        keep = torch.where(keep.sum(dim=2, keepdim=True) == 0, torch.ones_like(keep), keep)
        out = out * keep
    if time_frac > 0 and t > 1:
        span = min(max(1, int(round(time_frac * t))), t - 1)
        start = torch.randint(0, t - span + 1, (b,), device=x.device)
        idx = torch.arange(t, device=x.device).view(1, t)
        masked = (idx >= start.view(b, 1)) & (idx < (start + span).view(b, 1))
        out = out * (~masked).to(x.dtype).view(b, t, 1, 1)
    if noise > 0:
        out = out + torch.randn_like(out) * noise
    return out


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """NT-Xent / InfoNCE over 2N views. z1[i] and z2[i] are the positive pair.

    Self-similarities are masked to -inf rather than zeroed: a zero on the
    diagonal is still a competitive logit at low temperature and would let the
    model score itself as its own negative.
    """
    n = z1.shape[0]
    if n < 2:
        raise ValueError(f"NT-Xent needs at least 2 samples for negatives, got {n}")
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    sim = (z @ z.t()) / temperature
    eye = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)



class MoCoQueue:
    """A FIFO of past embeddings, used as extra negatives for NT-Xent.

    THE POINT IS TO DECOUPLE THE NEGATIVE POOL FROM THE BATCH. At
    --batch-size 64 an anchor has 126 in-batch negatives, and on a 6-way
    problem with large between-participant variance that is not enough to force
    a uniformly spread latent space. Raising the batch raises the pool but also
    changes the optimisation; a queue raises the pool ALONE, which is the
    cleaner experiment and the reason both knobs exist here.

    Deliberately simpler than He et al.: there is no momentum encoder. Queued
    keys come from the same encoder a few steps earlier, are stored DETACHED,
    and never receive gradient. With a queue of a few thousand and an encoder
    that moves slowly under AdamW at 1e-3 that staleness is small, and adding a
    second momentum-updated copy of the encoder would double memory for an
    effect this dataset is far too small to resolve.
    """

    def __init__(self, dim: int, size: int, device=None):
        self.size = int(size)
        self.buf = torch.zeros(0, dim, device=device)

    def __len__(self) -> int:
        return self.buf.shape[0]

    @torch.no_grad()
    def push(self, z: torch.Tensor) -> None:
        self.buf = torch.cat([self.buf, F.normalize(z.detach(), dim=1)], 0)[-self.size:]

    def negatives(self) -> torch.Tensor | None:
        return self.buf if self.buf.shape[0] else None


def nt_xent_queue(z1: torch.Tensor, z2: torch.Tensor, queue=None,
                  temperature: float = 0.2) -> torch.Tensor:
    """NT-Xent with the in-batch negatives PLUS a queue of past embeddings.

    Falls back to exactly `nt_xent` when the queue is empty or absent, so the
    first steps of training -- before anything has been pushed -- are the
    unmodified objective rather than a degenerate one.
    """
    q = queue.negatives() if queue is not None else None
    if q is None:
        return nt_xent(z1, z2, temperature)
    a = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], 0)
    n = a.shape[0]
    t = max(temperature, 1e-8)
    logits_in = (a @ a.T) / t
    logits_in = logits_in.masked_fill(torch.eye(n, dtype=torch.bool, device=a.device),
                                      float("-inf"))
    logits_q = (a @ q.T) / t                     # (2B, Q), no positives in here
    logits = torch.cat([logits_in, logits_q], dim=1)
    b = n // 2
    # The positive for anchor i is its other view: i+b for the first half,
    # i-b for the second.
    pos = torch.cat([torch.arange(b, n, device=a.device),
                     torch.arange(0, b, device=a.device)])
    return F.cross_entropy(logits, pos)


def supcon(z1: torch.Tensor, z2: torch.Tensor, labels: torch.Tensor,
           temperature: float = 0.2) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al., L_out form).

    NT-XENT'S POSITIVE SET IS ONE VIEW OF THE SAME SAMPLE; here it is EVERY
    sample sharing a label. On 120 blocks that is the whole argument for using
    it: a self-supervised objective spends its capacity separating individual
    bursts from each other, including two bursts of the same food by the same
    person, which is a distinction the downstream task then has to unlearn.
    Pulling all `beef` together instead asks the encoder for the invariant.

    Both views of all B samples form one pool of 2B embeddings. For anchor i the
    positives are the other 2B-1 entries with the same label -- which always
    includes i's own second view, so this degrades gracefully to NT-Xent when
    every label in the batch is unique.

    Returns a mean over anchors that HAVE a positive. An anchor whose class is a
    singleton in the batch has none, and including it as a zero would silently
    scale the loss by how class-balanced the batch happened to be.
    """
    z = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], dim=0)
    y = torch.cat([labels, labels], dim=0)
    n = z.shape[0]
    logits = (z @ z.T) / max(temperature, 1e-8)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    # Self-similarity is excluded from BOTH the positive set and the
    # denominator; leaving it in the denominator adds a constant exp(1/T) that
    # dominates when T is small.
    logits = logits.masked_fill(eye, float("-inf"))
    pos = (y.unsqueeze(0) == y.unsqueeze(1)) & ~eye
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    has = n_pos > 0
    if not bool(has.any()):
        return logits.new_zeros(())
    mean_lp = (log_prob.masked_fill(~pos, 0.0).sum(1)[has] / n_pos[has])
    return -mean_lp.mean()

def contiguous_mask(batch: int, n_chews: int, span: int, generator=None, device=None):
    """(batch, n_chews) bool, one contiguous run of `span` masked chews.

    Contiguous rather than scattered so the task stays temporal: a scattered
    mask lets a CNN inpaint each hidden chew from its neighbours. `span` is
    clamped so at least one chew stays visible AND at least one is masked --
    the old version could mask n_chews-1 of n_chews at small windows.
    """
    span = max(1, min(span, max(1, n_chews - 1)))
    starts = torch.randint(0, n_chews - span + 1, (batch,), generator=generator)
    idx = torch.arange(n_chews)[None, :]
    m = (idx >= starts[:, None]) & (idx < (starts + span)[:, None])
    return m.to(device) if device is not None else m

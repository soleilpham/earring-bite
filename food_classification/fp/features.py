"""Derive the candidate feature channels from the 9 raw arrays on disk.

Everything here is vectorized over the whole (N, C, T) batch -- no per-window
Python loop -- so building all 20 channels for a window size costs one pass.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def _detrend(x: np.ndarray) -> np.ndarray:
    """Remove a per-window least-squares linear trend along the time axis.
    x: (N, T). Used between the two integration steps below."""
    n, t = x.shape
    idx = np.arange(t, dtype=np.float64)
    idx_c = idx - idx.mean()
    denom = float((idx_c ** 2).sum())
    if denom <= 0:
        return x - x.mean(axis=1, keepdims=True)
    slope = (x * idx_c).sum(axis=1, keepdims=True) / denom
    return x - slope * idx_c[None, :] - x.mean(axis=1, keepdims=True)


def _cumtrapz(x: np.ndarray, dt: float) -> np.ndarray:
    """Cumulative trapezoidal integral along time, same length as input
    (leading 0). x: (N, T)."""
    steps = (x[:, 1:] + x[:, :-1]) * (0.5 * dt)
    out = np.zeros_like(x)
    np.cumsum(steps, axis=1, out=out[:, 1:])
    return out


def _jerk(acc: np.ndarray, fs: int) -> np.ndarray:
    """d(acc)/dt by forward difference. acc: (N, T). The first sample has no
    backward neighbour, so it repeats the first real derivative rather than
    being a discontinuous 0 -- same convention as
    machine_learning_/chew_count/cnn_attn_jerk_loso.py's compute_jerk()."""
    out = np.zeros_like(acc)
    out[:, 1:] = (acc[:, 1:] - acc[:, :-1]) * fs
    out[:, 0] = out[:, 1]
    return out


def _position(acc: np.ndarray, fs: int) -> np.ndarray:
    """Double-integrate one acceleration axis into a displacement estimate.

    Gravity is removed as the per-window mean (over a few seconds of a
    roughly-stationary head, the DC component is dominated by the constant
    gravity projection onto that axis), then velocity and position are each
    detrended after integration to stop integrator drift from swamping the
    signal. This is the standard damage-control recipe and it still does NOT
    make this a true displacement; the pos_* channels are drift-suspect.
    """
    dt = 1.0 / fs
    a = acc - acc.mean(axis=1, keepdims=True)
    vel = _detrend(_cumtrapz(a, dt))
    return _detrend(_cumtrapz(vel, dt))


def _zscore_window(x: np.ndarray) -> np.ndarray:
    """Per-window z-score along time. x: (N, T).

    Needed before differencing IR against green: the two LEDs run at different
    drive currents and sit on different DC pedestals, so a raw ir-minus-green
    is dominated by that fixed offset rather than by any moment-to-moment
    divergence between them. Z-scoring each first makes the difference mean
    "these two optical paths disagree here", which is the quantity of interest.
    Residual channels (raw minus filtered on the SAME LED) are not rescaled --
    those are already in the same units and their amplitude is the signal.
    """
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / np.maximum(std, 1e-9)


def _envelope(x: np.ndarray, fs: int, span_s: float = 0.5) -> np.ndarray:
    """Moving-average of |x| over span_s. x: (N, T). Edge samples use the
    partial window (cumulative-sum form with clipped bounds) rather than being
    zero-padded, which would fake a dip at both ends of every window."""
    k = max(1, int(round(span_s * fs)))
    csum = np.cumsum(np.abs(x), axis=1)
    csum = np.concatenate([np.zeros((x.shape[0], 1)), csum], axis=1)
    t = x.shape[1]
    idx = np.arange(t)
    lo = np.maximum(0, idx - k // 2)
    hi = np.minimum(t, idx + k // 2 + 1)
    return (csum[:, hi] - csum[:, lo]) / (hi - lo)[None, :]


def _delay_geometry(x: np.ndarray, fs: int, tau_ms: float = 60.0,
                    win_ms: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
    """Phase-space geometry of a 1D signal, as two full-length channels.

    Takes Takens' delay embedding E(t) = [x(t), x(t-tau), x(t-2tau)] and
    measures the local shape of the resulting trajectory in a rolling window:

      volume -- sqrt(det(cov(E))) over the window. A chew whose jerk traces a
                genuinely 3D loop in phase space (rattling, multi-phase
                fracture) has a large attractor volume; one that is nearly a
                straight line in phase space (smooth, single-mode motion) has
                a near-zero one. This is a texture descriptor that no amount
                of amplitude scaling changes, which is what makes it worth
                adding alongside jerk_mag.
      spread -- sqrt(trace(cov(E))), the trajectory's radius.

    Both are computed with cumulative sums (O(T) per channel, not O(T*W)), and
    both are log1p-compressed since determinants span many orders of magnitude.
    """
    tau = max(1, int(round(tau_ms / 1000.0 * fs)))
    win = max(4, int(round(win_ms / 1000.0 * fs)))
    n, t = x.shape
    # Edge-hold the lags rather than zero-filling: a zero lag value would be a
    # fake excursion in phase space at every block boundary.
    e = np.stack([x,
                  np.concatenate([np.repeat(x[:, :1], tau, axis=1), x[:, :-tau]], axis=1),
                  np.concatenate([np.repeat(x[:, :1], 2 * tau, axis=1), x[:, :-2 * tau]], axis=1)],
                 axis=1) if t > 2 * tau else np.stack([x, x, x], axis=1)   # (n, 3, t)

    def _roll(a):
        cs = np.cumsum(a, axis=-1)
        cs = np.concatenate([np.zeros(a.shape[:-1] + (1,)), cs], axis=-1)
        lo = np.maximum(np.arange(t) - win + 1, 0)
        hi = np.arange(t) + 1
        return (cs[..., hi] - cs[..., lo]) / (hi - lo)

    m = _roll(e)                                                   # (n, 3, t)
    cov = np.empty((n, 3, 3, t))
    for i in range(3):
        for j in range(i, 3):
            c = _roll(e[:, i] * e[:, j]) - m[:, i] * m[:, j]
            cov[:, i, j] = c
            cov[:, j, i] = c
    cov = np.moveaxis(cov, -1, 1)                                  # (n, t, 3, 3)
    det = np.linalg.det(cov)
    tr = np.trace(cov, axis1=-2, axis2=-1)
    vol = np.log1p(np.sqrt(np.clip(det, 0.0, None)))
    spread = np.log1p(np.sqrt(np.clip(tr, 0.0, None)))
    return np.nan_to_num(vol), np.nan_to_num(spread)


def build_features(raw: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """raw: (N, 9, T) in config.RAW_CHANNELS order.
    Returns (N, len(config.FEATURES), T) float32 in config.FEATURES order."""
    ri = {name: i for i, name in enumerate(C.RAW_CHANNELS)}
    raw = raw.astype(np.float64, copy=False)

    ppg_green = raw[:, ri["ppg_green"]]
    ppg_ir = raw[:, ri["ppg_ir"]]
    acc_x, acc_y, acc_z = raw[:, ri["acc_x"]], raw[:, ri["acc_y"]], raw[:, ri["acc_z"]]
    ir_nw = raw[:, ri["ppg_ir_no_wander"]]
    gr_nw = raw[:, ri["ppg_green_no_wander"]]
    ir_nhw = raw[:, ri["ppg_ir_no_heartbeat_and_wander"]]
    gr_nhw = raw[:, ri["ppg_green_no_heartbeat_and_wander"]]

    jerk_x, jerk_y, jerk_z = _jerk(acc_x, fs), _jerk(acc_y, fs), _jerk(acc_z, fs)
    pos_x, pos_y, pos_z = _position(acc_x, fs), _position(acc_y, fs), _position(acc_z, fs)

    # What the filter took OUT, recovered by subtraction. add_filter.py writes
    # (raw - wander) and (raw - wander - heartbeat); differencing those three
    # gives the wander and the heartbeat back separately, and raw minus the
    # fully filtered signal is everything both stages removed.
    #
    # The wander and residual channels are MEAN-REMOVED PER WINDOW. Without
    # that they are ~99.9% DC pedestal: measured on 8s windows, raw-minus-
    # filtered has mean 2.3e5 and std 2.7e3, so the constant part is a hundred
    # times the varying part. That constant is the LED's operating point for
    # this person on this day -- pure session identity, the exact confound this
    # package exists to control for, and z-scoring per channel over the whole
    # training set (which is what zoo._standardize does) would NOT remove it.
    # Subtracting the per-window mean leaves the fluctuation, which is the part
    # that can plausibly track jaw force.
    #
    # Note also that the plan's framing has the sign backwards: raw minus
    # filtered is what was REMOVED (wander + heartbeat, i.e. the physiology),
    # while the motion artifact and jaw compression are what SURVIVES filtering
    # -- that is ppg_*_no_heartbeat_and_wander, already channels 13 and 15.
    # Both are kept and both are measured; explore.py reports which one
    # actually carries target information.
    ir_wander = ppg_ir - ir_nw
    gr_wander = ppg_green - gr_nw
    ir_wander = ir_wander - ir_wander.mean(axis=1, keepdims=True)
    gr_wander = gr_wander - gr_wander.mean(axis=1, keepdims=True)
    ir_hb, gr_hb = ir_nw - ir_nhw, gr_nw - gr_nhw
    ir_res = ppg_ir - ir_nhw
    gr_res = ppg_green - gr_nhw
    ir_res = ir_res - ir_res.mean(axis=1, keepdims=True)
    gr_res = gr_res - gr_res.mean(axis=1, keepdims=True)
    dist_nhw = _zscore_window(ir_nhw) - _zscore_window(gr_nhw)
    dist_hb = _zscore_window(ir_hb) - _zscore_window(gr_hb)

    computed = {
        "ppg_ir": ppg_ir,
        "ppg_green": ppg_green,
        "acc_x": acc_x, "acc_y": acc_y, "acc_z": acc_z,
        "pos_x": pos_x, "pos_y": pos_y, "pos_z": pos_z,
        "jerk_x": jerk_x, "jerk_y": jerk_y, "jerk_z": jerk_z,
        "ppg_ir_no_wander": ir_nw,
        "ppg_ir_no_heartbeat_and_wander": ir_nhw,
        "ppg_green_no_wander": gr_nw,
        "ppg_green_no_heartbeat_and_wander": gr_nhw,
        "ppg_mag_no_wander": np.hypot(ir_nw, gr_nw),
        "ppg_mag_no_heartbeat_and_wander": np.hypot(ir_nhw, gr_nhw),
        "pos_mag": np.sqrt(pos_x ** 2 + pos_y ** 2 + pos_z ** 2),
        "acc_mag": np.sqrt(acc_x ** 2 + acc_y ** 2 + acc_z ** 2),
        "jerk_mag": np.sqrt(jerk_x ** 2 + jerk_y ** 2 + jerk_z ** 2),
        "ppg_ir_wander": ir_wander, "ppg_green_wander": gr_wander,
        "ppg_ir_heartbeat": ir_hb, "ppg_green_heartbeat": gr_hb,
        "ppg_ir_residual": ir_res, "ppg_green_residual": gr_res,
        "ppg_residual_mag": np.hypot(ir_res, gr_res),
        "ppg_irgreen_dist_nhw": dist_nhw,
        "ppg_irgreen_dist_hb": dist_hb,
        "ppg_irgreen_dist_env": _envelope(dist_nhw, fs),
    }
    # --- delay-coordinate (phase-space) geometry, appended 2026-08-14 --------
    if any(n.endswith(("_delay_vol", "_delay_spread")) for n in C.FEATURES):
        jm = computed["jerk_mag"]
        pm = computed["pos_mag"]
        jv, js = _delay_geometry(jm, fs)
        pv, ps = _delay_geometry(pm, fs)
        computed.update({"jerk_delay_vol": jv, "jerk_delay_spread": js,
                         "pos_delay_vol": pv, "pos_delay_spread": ps})
    missing = set(C.FEATURES) - set(computed)
    if missing:
        raise AssertionError(f"features.py does not compute {sorted(missing)}")

    out = np.empty((raw.shape[0], len(C.FEATURES), raw.shape[2]), dtype=np.float32)
    for i, name in enumerate(C.FEATURES):
        out[:, i] = computed[name]
    return out


def build_subset(raw: np.ndarray, names: list[str], fs: int = C.FS) -> np.ndarray:
    """Just the requested feature channels, in the order given.

    Fast path: when every requested name is already a raw channel on disk
    (which covers config.STAGE1_FEATURES entirely), this slices instead of
    deriving all 20 -- stage 1 never pays for the double integration that
    pos_* needs.
    """
    unknown = [n for n in names if n not in C.FEATURES]
    if unknown:
        raise KeyError(f"unknown feature(s): {unknown}")

    raw_pos = {n: i for i, n in enumerate(C.RAW_CHANNELS)}
    if all(n in raw_pos for n in names):
        idx = np.array([raw_pos[n] for n in names], dtype=np.int64)
        return np.ascontiguousarray(raw[:, idx]).astype(np.float32)

    full = build_features(raw, fs)
    return np.ascontiguousarray(full[:, feature_indices(names)])


def feature_indices(names: list[str]) -> np.ndarray:
    """Positions of `names` within config.FEATURES, for slicing a (N, 20, T)
    tensor down to a chosen subset."""
    pos = {n: i for i, n in enumerate(C.FEATURES)}
    unknown = [n for n in names if n not in pos]
    if unknown:
        raise KeyError(f"unknown feature(s): {unknown}")
    return np.array([pos[n] for n in names], dtype=np.int64)


# ---------------------------------------------------------------------------
# Summary statistics -- what the tree models (XGBoost/LightGBM/CatBoost) see,
# since they can't consume a raw 400-sample series directly.
# ---------------------------------------------------------------------------

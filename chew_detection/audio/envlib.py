"""Band envelopes for the rule-based detector (chew_rules.py; repo .venv).  Per recording, 100 frames/s
(frame k centred at k/100 s):
  L  30-250 Hz  log energy (dB), 20 ms RMS window  -> the jaw-closing rumble
  H  1-8 kHz    log energy (dB), 20 ms RMS window  -> the food crack
  M  250-1000 Hz log energy (dB)                    -> voice / handling band
  pk sample-peak level of the raw signal (dB)       -> taps / clipping
  bL, bH, bM  local background = running 30th percentile over 2 s (dB): between-chew level, robust to the chews
Reads cache/<rid>.npz (build_cache.py); cached to env_cache/env_<rid>.npz.  `python envlib.py` builds all."""
import os, numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d, percentile_filter
import common as C
HERE = os.path.dirname(os.path.abspath(__file__))
ENV_CACHE = os.path.join(HERE, "env_cache")
FPS = 100; HOP = C.SR // FPS
BANDS = {"L": (30, 250), "H": (1000, 7900), "M": (250, 1000)}


def _env(y, win=320):
    e = uniform_filter1d(y.astype(np.float64) ** 2, win)
    n = len(y) // HOP
    return 10 * np.log10(e[np.arange(n) * HOP + HOP // 2] + 1e-12)


def build(rid):
    out = f"{ENV_CACHE}/env_{rid}.npz"
    if os.path.exists(out): return rid
    os.makedirs(ENV_CACHE, exist_ok=True)
    x, _ = C.load(rid); x = x - x.mean()
    d = {}
    for k, (lo, hi) in BANDS.items():
        sos = butter(4, [lo, hi], btype="band", fs=C.SR, output="sos")
        d[k] = _env(sosfiltfilt(sos, x))
    n = len(d["L"])
    d["pk"] = 20 * np.log10(np.abs(x[:n * HOP]).reshape(n, HOP).max(1) + 1e-6)
    for k in BANDS:
        d["b" + k] = percentile_filter(d[k], 30, size=201, mode="nearest")
    np.savez(out, **{k: v.astype(np.float32) for k, v in d.items()})
    return rid


_cache = {}
def env(rid):
    if rid not in _cache:
        build(rid)
        z = np.load(f"{ENV_CACHE}/env_{rid}.npz"); _cache[rid] = {k: z[k].astype(np.float64) for k in z.files}
    return _cache[rid]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(build, [r for r, _ in C.recordings()]): print(r, flush=True)

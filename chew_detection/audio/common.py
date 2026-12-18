"""Shared helpers: recordings, features, peak picking and event-level evaluation.

Every method in this folder turns a recording into a list of predicted chew times (s)
and is scored with `evaluate` against the Audacity point labels:

  * a prediction is a hit if it lies within +-TOL s of a not-yet-matched label
    (one-to-one, greedy on distance); TOL = 0.15 s by default (median chew
    interval is 0.68 s, so +-0.15 s cannot match the neighbouring chew),
  * precision / recall / F1 pooled over all recordings,
  * per-recording count error |n_pred - n_true| / n_true,
  * per-10 s window count MAE (what a chew counter would report).

Learned methods are always scored participant-held-out (GBM 14 folds, CNN 7 folds of 2), so no
participant's audio is ever used to fit the model that scores it.
"""
import glob, os
import numpy as np
from scipy.signal import stft, find_peaks
from scipy.ndimage import uniform_filter1d, median_filter, gaussian_filter1d


def dedupe_labels(lab, min_gap=0.2):
    """Drop key-repeat labels (< min_gap s after the previous one). 64 labels in 13 recordings come in
    runs exactly 85.33 ms apart (one 4096-sample Audacity playback block); no real chew interval is
    < 0.25 s (found in the 2026-11-23 label-sync audit)."""
    lab = np.sort(np.asarray(lab, np.float64))
    return lab[np.r_[True, np.diff(lab) >= min_gap]] if len(lab) > 1 else lab

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
FEATS = os.path.join(HERE, "features")
OUT = os.path.join(HERE, "outputs")
SR = 16000
FPS = 100            # feature frame rate (10 ms hop)
HOP = SR // FPS
TOL = 0.15


def recordings():
    """[(rec_id, pid)] for every cached recording, sorted."""
    out = []
    for f in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        rid = os.path.basename(f)[:-4]
        out.append((rid, rid.split("_")[0]))
    return out


def load(rid):
    d = np.load(os.path.join(CACHE, rid + ".npz"))
    return d["audio"].astype(np.float32), dedupe_labels(d["labels"])


# ----------------------------------------------------------------------------- features
def mel_filterbank(n_mels=64, n_fft=512, sr=SR, fmin=20, fmax=8000):
    hz2mel = lambda h: 2595 * np.log10(1 + h / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        l, c, r = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((bins - l) / (c - l), (r - bins) / (r - c)), 0, None)
    return fb


def frame_power_spectrum(x, n_fft=512):
    """|STFT|^2, frames centred on t = k / FPS. Returns (n_frames, n_fft/2+1)."""
    xp = np.pad(x, (n_fft // 2, n_fft // 2), mode="reflect")
    _, _, Z = stft(xp, SR, nperseg=n_fft, noverlap=n_fft - HOP, boundary=None, padded=False)
    return (np.abs(Z) ** 2).T.astype(np.float32) * (n_fft / 2) ** 2


def logmel(rid, n_mels=64):
    """Cached log-mel spectrogram (n_frames, n_mels), 25-ish ms window (512 @16k = 32 ms)."""
    os.makedirs(FEATS, exist_ok=True)
    p = os.path.join(FEATS, f"{rid}_mel{n_mels}.npy")
    if os.path.exists(p):
        return np.load(p)
    x, _ = load(rid)
    S = frame_power_spectrum(x) @ mel_filterbank(n_mels).T
    M = np.log10(S + 1e-10).astype(np.float16)
    np.save(p, M)
    return M


def robust_norm(M, axis=0):
    """Per-recording, per-band normalisation: subtract median, divide by IQR."""
    med = np.median(M, axis=axis, keepdims=True)
    q1, q3 = np.percentile(M, [25, 75], axis=axis, keepdims=True)
    return (M - med) / (q3 - q1 + 1e-6)


def labels_to_frames(labels, n_frames):
    idx = np.round(labels * FPS).astype(int)
    return idx[(idx >= 0) & (idx < n_frames)]


# ----------------------------------------------------------------------------- peak picking
def pick_peaks(score, thresh, min_dist=0.3, adaptive=None, smooth=0.0):
    """score: per-frame detection function at FPS.
    adaptive: None -> absolute threshold; float w -> threshold relative to a rolling
    median over w seconds (score - rolling_median > thresh)."""
    s = score.astype(np.float64)
    if smooth > 0:   # Gaussian, sigma = smooth/2 s (audit: +0.05 held-out F1 vs a box of width smooth)
        s = gaussian_filter1d(s, smooth * FPS / 2.0)
    if adaptive:
        s = s - median_filter(s, size=int(adaptive * FPS) | 1, mode="nearest")
    pk, _ = find_peaks(s, height=thresh, distance=max(1, int(min_dist * FPS)))
    return pk / FPS


# ----------------------------------------------------------------------------- evaluation
def match(pred, true, tol=TOL):
    """Greedy one-to-one matching by distance. Returns (tp, fp, fn, matched_offsets)."""
    pred = np.sort(np.asarray(pred)); true = np.sort(np.asarray(true))
    if len(pred) == 0 or len(true) == 0:
        return 0, len(pred), len(true), np.array([])
    pairs = []
    j0 = 0
    for i, p in enumerate(pred):
        lo = np.searchsorted(true, p - tol); hi = np.searchsorted(true, p + tol, "right")
        for j in range(lo, hi):
            pairs.append((abs(true[j] - p), i, j))
    pairs.sort()
    up, ut, offs = set(), set(), []
    for d, i, j in pairs:
        if i in up or j in ut:
            continue
        up.add(i); ut.add(j); offs.append(pred[i] - true[j])
    tp = len(up)
    return tp, len(pred) - tp, len(true) - tp, np.array(offs)


def window_count_mae(pred, true, dur, win=10.0):
    edges = np.arange(0, dur + win, win)
    a, _ = np.histogram(pred, edges); b, _ = np.histogram(true, edges)
    return np.abs(a - b).mean(), b.mean()


def evaluate(preds, tol=TOL, verbose=False, name=""):
    """preds: {rid: array of predicted times}. Labels/duration read from cache."""
    TP = FP = FN = 0
    per_pid, cnt_err, wmae, offs = {}, [], [], []
    for rid, p in preds.items():
        x, lab = load_labels_dur(rid)
        tp, fp, fn, o = match(p, lab, tol)
        TP += tp; FP += fp; FN += fn; offs.append(o)
        pid = rid.split("_")[0]
        a = per_pid.setdefault(pid, [0, 0, 0]); a[0] += tp; a[1] += fp; a[2] += fn
        cnt_err.append(abs(len(p) - len(lab)) / max(len(lab), 1))
        wmae.append(window_count_mae(p, lab, x)[0])
    P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1); F = 2 * P * R / max(P + R, 1e-9)
    pf = {k: 2 * v[0] / max(2 * v[0] + v[1] + v[2], 1) for k, v in per_pid.items()}
    offs = np.concatenate(offs) if offs else np.array([])
    res = dict(name=name, precision=P, recall=R, f1=F, count_err=float(np.mean(cnt_err)),
               win10_mae=float(np.mean(wmae)), per_pid_f1=pf,
               f1_pid_mean=float(np.mean(list(pf.values()))), f1_pid_min=float(min(pf.values())),
               offset_median=float(np.median(offs)) if len(offs) else 0.0)
    if verbose:
        print(fmt(res))
    return res


_dur_cache = {}
def load_labels_dur(rid):
    if rid not in _dur_cache:
        d = np.load(os.path.join(CACHE, rid + ".npz"))
        _dur_cache[rid] = (len(d["audio"]) / SR, dedupe_labels(d["labels"]))
    return _dur_cache[rid]


def fmt(r):
    return (f"{r['name']:<38s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
            f"(pid mean {r['f1_pid_mean']:.3f}, min {r['f1_pid_min']:.3f})  "
            f"count err {100*r['count_err']:.1f}%  10s-MAE {r['win10_mae']:.2f}  "
            f"offset {1000*r['offset_median']:+.0f} ms")

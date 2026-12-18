"""Video audio track <-> study .wav offset (audited 2026-11-23).

Changes vs the pre-audit version:
  1. Adds the container start time of the video's audio stream (first decoded audio frame PTS,
     48-95 ms on these iPhone .movs, median 64.5 ms). ffmpeg's raw s16le output begins at that PTS,
     not at video t=0, so the current offsets put labels ~65 ms too early in video time.
  2. Searches +-45 s (not +-15 s): P13_noodle (+17.81 s) and P14_chicken (+28.98 s) lie outside +-15 s.
     The aliasing worry from P10_beef is handled by (3) instead of by narrowing the window.
  3. Reports a second, independent estimate (GCC-PHAT on 1 kHz onset strength) and flags
     disagreement > 20 ms as unreliable instead of silently returning the argmax.
  4. Optional linear clock-drift fit from 60 s windows (measured drift is ~1-11 ppm, i.e. <= 7 ms over
     the longest session, so `video_time = wav_time + offset_s` without drift is adequate; the fit is
     kept as a diagnostic).

video_time (PTS seconds, same clock as frame i / fps) = wav_time + offset_s  [+ drift_ppm*1e-6*wav_time]
"""
import subprocess

import numpy as np
from scipy import signal

SR = 8000
ENV_HZ = 100
FHZ = 1000


def _load(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def audio_start_pts(video_path):
    """PTS (s) of the first decoded audio frame = time of raw-output sample 0 on the video clock."""
    p = subprocess.Popen(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "frame=pts_time",
                          "-of", "csv=p=0", video_path], stdout=subprocess.PIPE, text=True)
    line = p.stdout.readline(); p.kill(); p.wait()
    line = line.strip().strip(",")
    try:
        return float(line)
    except ValueError:      # empty or "N/A": no audio PTS -> assume the stream starts with the video
        return 0.0


def _envelope(x):
    b, a = signal.butter(4, 300 / (SR / 2), "high")
    x = signal.lfilter(b, a, x)
    hop = SR // ENV_HZ
    n = len(x) // hop
    e = np.log(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-10)
    e = e - signal.medfilt(e, 101)
    e[:50] = np.median(e)              # kill filter start-up transient (creates a spurious 0-lag peak)
    return (e - e.mean()) / (e.std() + 1e-9)


def _onset(x):
    b, a = signal.butter(4, [300 / (SR / 2), 3500 / (SR / 2)], "band")
    x = signal.lfilter(b, a, x)
    hop = SR // FHZ
    n = len(x) // hop
    e = np.convolve(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1), np.ones(5) / 5, "same")
    le = np.log(e + 1e-10)
    d = np.maximum(np.diff(le, prepend=le[0]), 0)
    d = np.convolve(d, np.hanning(9) / np.hanning(9).sum(), "same")
    d = d - signal.medfilt(d, 501)
    d = (d - d.mean()) / (d.std() + 1e-9)
    # taper both ends: with PHAT whitening the common data->zero-padding edge at t=0 otherwise
    # produces a spurious peak at exactly lag 0 (seen in ~15 sessions)
    return d * signal.windows.tukey(len(d), min(1.0, 2 * 5.0 * FHZ / len(d)))


def _xcorr_env(ev, ew, max_lag_s):
    c = signal.correlate(ev, ew, mode="full", method="fft")
    lags = signal.correlation_lags(len(ev), len(ew), mode="full") / ENV_HZ
    keep = np.abs(lags) <= max_lag_s
    c, lags = c[keep] / min(len(ev), len(ew)), lags[keep]
    k = int(np.argmax(c))
    away = np.abs(lags - lags[k]) > 1.0
    return float(lags[k]), float((c[k] - c[away].mean()) / (c[away].std() + 1e-9))


def _gcc_phat(v, w, max_lag_s):
    n = 1 << int(np.ceil(np.log2(len(v) + len(w))))
    R = np.fft.rfft(v, n) * np.conj(np.fft.rfft(w, n))
    R /= np.abs(R) + 1e-12
    cc = np.fft.irfft(R, n)
    m = int(max_lag_s * FHZ)
    cc = np.concatenate([cc[-m:], cc[: m + 1]])
    lags = np.arange(-m, m + 1) / FHZ
    k = int(np.argmax(cc))
    far = np.abs(lags - lags[k]) > 0.5
    return float(lags[k]), float((cc[k] - cc[far].mean()) / (cc[far].std() + 1e-12)), cc, lags


def _drift(v, w, center, win=60.0, hop=15.0, search=1.5, zmin=5.0):
    W, S, c0 = int(win * FHZ), int(search * FHZ), int(round(center * FHZ))
    t, lag, wt = [], [], []
    for s in range(0, len(w) - W, int(hop * FHZ)):
        a, b = s + c0 - S, s + c0 + W + S
        if a < 0 or b > len(v):
            continue
        seg = w[s:s + W] - w[s:s + W].mean()
        ref = v[a:b]
        cc = signal.correlate(ref, seg, mode="valid")
        cc /= np.sqrt(np.convolve(ref ** 2, np.ones(W), "valid")) * np.linalg.norm(seg) + 1e-9
        k = int(np.argmax(cc))
        far = np.abs(np.arange(len(cc)) - k) > 0.25 * FHZ
        z = (cc[k] - cc[far].mean()) / (cc[far].std() + 1e-9)
        if z < zmin or not (0 < k < len(cc) - 1):
            continue
        y0, y1, y2 = cc[k - 1:k + 2]
        frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
        t.append(s / FHZ + win / 2); lag.append((k + frac - S) / FHZ + center); wt.append(cc[k] ** 2)
    if len(t) < 4:
        return None
    t, lag, wt = map(np.asarray, (t, lag, wt))
    keep = np.ones(len(t), bool)
    for _ in range(5):
        A = np.c_[np.ones(keep.sum()), t[keep]]
        coef = np.linalg.lstsq(A * np.sqrt(wt[keep])[:, None], lag[keep] * np.sqrt(wt[keep]), rcond=None)[0]
        r = lag - (coef[0] + coef[1] * t)
        new = np.abs(r) < 3 * (1.4826 * np.median(np.abs(r[keep])) + 1e-4)
        if (new == keep).all() or new.sum() < 4:
            break
        keep = new
    return dict(intercept_s=float(coef[0]), drift_ppm=float(coef[1] * 1e6), n_windows=int(keep.sum()))


def _estimate(xv, xw, max_lag_s, agree_tol_s):
    lag_env, z_env = _xcorr_env(_envelope(xv), _envelope(xw), max_lag_s)
    v, w = _onset(xv), _onset(xw)
    lag_gcc, z_gcc, cc, lags = _gcc_phat(v, w, max_lag_s)
    return dict(xcorr_lag_s=lag_env, xcorr_z=z_env, gcc_offset_s=lag_gcc, gcc_z=z_gcc,
                reliable=bool(abs(lag_env - lag_gcc) <= agree_tol_s)), v, w


def find_offset(video_path, wav_path, max_lag_s=15.0, wide_lag_s=45.0, agree_tol_s=0.02):
    """Returns dict(offset_s, ..., reliable, drift). offset_s maps wav time to video PTS time
    (the frame_i / fps clock): video_time = wav_time + offset_s.
    Two independent estimators (100 Hz log-energy xcorr, 1 kHz onset GCC-PHAT) must agree within
    agree_tol_s. Search +-15 s first; if they disagree, retry +-45 s and accept only on agreement
    (recovers P13_noodle +17.8 s and P14_chicken +29.0 s without re-admitting the P10_beef -40.7 s alias,
    on which the two estimators disagree)."""
    xv, xw = _load(video_path), _load(wav_path)
    a0 = audio_start_pts(video_path)
    r, v, w = _estimate(xv, xw, max_lag_s, agree_tol_s)
    if not r["reliable"] and wide_lag_s > max_lag_s:
        r2, _, _ = _estimate(xv, xw, wide_lag_s, agree_tol_s)
        if r2["reliable"]:
            r = r2
    base = r["gcc_offset_s"] if r["reliable"] else r["xcorr_lag_s"]
    r.update(offset_s=base + a0, offset_decoded_audio_s=base, audio_start_s=a0,
             drift=_drift(v, w, base) if r["reliable"] else None)
    return r


def load_labels(txt):
    """Point labels (s, wav time). Drops key-repeat bursts: labels < 0.2 s after the previous one
    (85.33 ms = one 4096-sample Audacity playback block; 64 such labels in 13 sessions)."""
    t = []
    with open(txt) as f:
        for line in f:
            p = line.split()
            if p:
                try:
                    t.append(float(p[0]))
                except ValueError:
                    pass
    t = np.asarray(sorted(t))
    if len(t) > 1:
        keep = np.r_[True, np.diff(t) >= 0.2]
        t = t[keep]
    return t


if __name__ == "__main__":
    import sys
    print(find_offset(sys.argv[1], sys.argv[2]))

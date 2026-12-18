"""Step 1: decimate every study wav (48 kHz int16) to 16 kHz float16 and store it with its
chew labels, so every later experiment reads a small .npz instead of a 50 MB wav.

Labels (P#_<food>.txt) are Audacity point labels: one chew time (s) per row."""
import glob, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.io import wavfile
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "data", "raw_data"))   # repo data/raw_data/Study_data_P#/
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
SR_OUT = 16000

def one(f):
    pid, food = os.path.basename(f)[:-4].split("_", 1)
    out = os.path.join(CACHE, f"{pid}_{food}.npz")
    if os.path.exists(out): return out
    sr, x = wavfile.read(f)
    if x.ndim > 1: x = x.mean(1)
    x = x.astype(np.float32) / 32768.0
    y = resample_poly(x, 1, sr // SR_OUT).astype(np.float16)
    lab = np.loadtxt(f[:-4] + ".txt", usecols=0, ndmin=1).astype(np.float64)
    # labels stored raw; key repeats are dropped at load time (common.dedupe_labels)
    np.savez(out, audio=y, sr=SR_OUT, labels=np.sort(lab), pid=pid, food=food)
    return out

if __name__ == "__main__":
    files = sorted(glob.glob(f"{ROOT}/Study_data_P*/P*_*.wav"))
    with ProcessPoolExecutor(6) as ex:
        for o in ex.map(one, files): print(os.path.basename(o), flush=True)

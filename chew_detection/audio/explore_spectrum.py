"""Exploration: which frequency bands carry the chew events, and where (in time)
relative to the label do they peak?  Event-locked mean of per-band log energy,
averaged over every recording in cache/ (16 kHz)."""
import glob, os, numpy as np
from scipy.signal import stft
from common import dedupe_labels
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "outputs")
SR, HOP, NFFT, W = 16000, 160, 1024, 60   # 10 ms hop, +-0.6 s window
edges = np.geomspace(30, 8000, 25)
acc, inout = [], []
for f in sorted(glob.glob(f"{HERE}/cache/*.npz")):
    d = np.load(f); x = d["audio"].astype(np.float32); lab = dedupe_labels(d["labels"])
    fr, t, Z = stft(x, SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    P = np.log10(np.abs(Z) ** 2 + 1e-12)
    B = np.stack([P[(fr >= a) & (fr < b)].mean(0) for a, b in zip(edges[:-1], edges[1:])])
    B -= np.median(B, 1, keepdims=True)
    idx = np.searchsorted(t, lab)
    acc.append(np.mean([B[:, i - W:i + W + 1] for i in idx if W <= i < B.shape[1] - W], 0))
    ins = np.zeros(B.shape[1], bool); ins[idx.min():idx.max()] = True
    inout.append(B[:, ins].mean(1) - B[:, ~ins].mean(1))
M = np.mean(acc, 0); lagt = np.arange(-W, W + 1) / 100
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
im = ax[0].imshow(M, aspect="auto", origin="lower", extent=[-.6, .6, 0, len(edges) - 1], cmap="magma")
ax[0].set_yticks(np.arange(len(edges) - 1) + .5); ax[0].set_yticklabels([f"{e:.0f}" for e in edges[:-1]], fontsize=7)
ax[0].set_xlabel("time relative to label (s)"); ax[0].set_ylabel("band low edge (Hz)"); plt.colorbar(im, ax=ax[0])
ax[0].set_title("event-locked mean log10 energy, all 84 recordings")
for b in range(0, len(edges) - 1, 3): ax[1].plot(lagt, M[b] - M[b].mean(), label=f"{edges[b]:.0f}-{edges[b+1]:.0f} Hz")
ax[1].legend(fontsize=7); ax[1].set_xlabel("s"); ax[1].set_title("per-band response around a chew label")
plt.tight_layout(); plt.savefig(f"{OUT}/event_locked_spectrum.png", dpi=110)
for b in range(len(edges) - 1):
    print(f"{edges[b]:6.0f}-{edges[b+1]:6.0f} Hz  peak lag {lagt[M[b].argmax()]:+.2f}s  peak-median {M[b].max()-np.median(M[b]):.3f}  in-vs-outside-chew-span {np.mean(inout,0)[b]:+.2f}")

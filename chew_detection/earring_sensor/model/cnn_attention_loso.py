"""Small 1D-CNN + self-attention-pooling chew_count regressor, trained
LOSO directly on raw acc_x/y/z + residual2_ir/residual2_green waveforms
(build_raw_residual2_cache.py). Motivation for attention pooling instead of
plain global-average-pool: the burst/hot-subwindow features in
residual2_features.py were built on the hypothesis that chewing shows up as
a few short bursts in an otherwise flat window, not uniformly-distributed
energy -- global average pooling weighs every timestep equally, which
dilutes exactly the sparse-burst signal that motivated this whole line of
work. A single learned query attending over the conv feature sequence lets
the network itself decide which timesteps to weight, which is the same
idea as the tabular "hot subwindow" features but learned end-to-end instead
of hand-designed.

Uses MPS (Apple GPU) if available. No eating_label/chew_times_ms is read
anywhere -- input is exactly the 5-channel raw/residual2 array cache plus
the chew_count regression target.

Usage:
  python3 cnn_attention_loso.py --window-sec 8 --epochs 40 --participants P2,P3   # smoke test
  python3 cnn_attention_loso.py --window-sec 8 --epochs 40                          # full LOSO
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(THIS_DIR, "cache")
RESULTS_DIR = os.path.join(THIS_DIR, "results")

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class CNNAttnRegressor(nn.Module):
    def __init__(self, n_channels: int, hidden: int = 64, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, hidden // 2, kernel_size=7, padding=3), nn.BatchNorm1d(hidden // 2), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden // 2, hidden, kernel_size=5, padding=2), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1), nn.BatchNorm1d(hidden), nn.GELU(),
        )
        self.query = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):  # x: (B, C, T)
        h = self.conv(x)  # (B, hidden, T')
        h = h.transpose(1, 2)  # (B, T', hidden)
        q = self.query.expand(x.shape[0], -1, -1)  # (B, 1, hidden)
        pooled, _ = self.attn(q, h, h)  # (B, 1, hidden)
        pooled = pooled.squeeze(1)
        out = self.head(pooled).squeeze(-1)
        return torch.relu(out)


def round_nonneg(pred):
    return np.maximum(0, np.round(pred)).astype(np.int64)


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": mae, "r2": r2, "n": int(len(y_true))}


def train_one_fold(X_train, y_train, X_val, y_val, epochs, patience, hidden, lr, batch_size, seed):
    torch.manual_seed(seed)
    n_channels = X_train.shape[1]
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr = ((X_train - mean) / std).astype(np.float32)
    Xv = ((X_val - mean) / std).astype(np.float32)

    model = CNNAttnRegressor(n_channels, hidden=hidden).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()

    Xtr_t = torch.tensor(Xtr)
    ytr_t = torch.tensor(y_train.astype(np.float32))
    Xv_t = torch.tensor(Xv).to(DEVICE)
    yv_np = y_val.astype(np.float32)

    n = Xtr_t.shape[0]
    best_val_mae, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = Xtr_t[idx].to(DEVICE)
            yb = ytr_t[idx].to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xv_t).cpu().numpy()
        val_mae = float(np.mean(np.abs(val_pred - yv_np)))
        if val_mae < best_val_mae - 1e-4:
            best_val_mae, bad_epochs = val_mae, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model, mean, std, best_val_mae


def participant_self_normalize_raw(X: np.ndarray, participants: np.ndarray) -> np.ndarray:
    """Per-channel z-score using each participant's OWN raw waveform
    statistics (mean/std pooled over every sample, every one of their own
    windows -- no label ever touched). Removes between-subject device-fit/
    skin-tone/orientation amplitude offsets at the INPUT level, before any
    conv filter sees the signal, so a filter tuned to a burst SHAPE on
    training participants is more likely to fire at the right amplitude
    scale for an unseen participant too."""
    out = np.empty_like(X)
    for p in np.unique(participants):
        mask = participants == p
        Xp = X[mask]  # (n, C, T)
        mu = Xp.mean(axis=(0, 2), keepdims=True)
        sd = Xp.std(axis=(0, 2), keepdims=True) + 1e-6
        out[mask] = (Xp - mu) / sd
    return out


def run_loso(window_sec, epochs, patience, hidden, lr, batch_size, val_frac, seed, participants_filter,
             participant_norm=False):
    t0 = time.time()
    with open(os.path.join(CACHE_DIR, f"raw_res2_{window_sec}s.pkl"), "rb") as f:
        cache = pickle.load(f)
    X, y, participants = cache["X"], cache["y"], cache["participants"]
    if participant_norm:
        X = participant_self_normalize_raw(X, participants)
    uniq = sorted(set(participants))
    if participants_filter:
        uniq = [p for p in uniq if p in participants_filter]

    per_fold = []
    rng = np.random.RandomState(seed)
    for i, held_out in enumerate(uniq, 1):
        fold_t0 = time.time()
        test_mask = participants == held_out
        train_full_mask = ~test_mask
        train_idx_all = np.where(train_full_mask)[0]
        perm = rng.permutation(len(train_idx_all))
        n_val = max(1, int(len(train_idx_all) * val_frac))
        val_idx = train_idx_all[perm[:n_val]]
        train_idx = train_idx_all[perm[n_val:]]

        model, mean, std, best_val_mae = train_one_fold(
            X[train_idx], y[train_idx], X[val_idx], y[val_idx], epochs, patience, hidden, lr, batch_size, seed)

        Xtest = ((X[test_mask] - mean) / std).astype(np.float32)
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(Xtest).to(DEVICE)).cpu().numpy()
        y_test = y[test_mask]
        rounded = round_nonneg(pred)
        m_raw = regression_metrics(y_test, pred)
        m_rounded = regression_metrics(y_test, rounded)
        per_fold.append({"participant": held_out, "n_test": int(test_mask.sum()), "val_mae": best_val_mae,
                          "metrics_raw": m_raw, "metrics_rounded": m_rounded})
        print(f"[{i}/{len(uniq)}] held_out={held_out} val_mae={best_val_mae:.3f} "
              f"test_mae={m_rounded['mae']:.3f} r2={m_rounded['r2']:.3f} ({time.time() - fold_t0:.0f}s)", flush=True)

    mean_mae = float(np.mean([f["metrics_rounded"]["mae"] for f in per_fold]))
    std_mae = float(np.std([f["metrics_rounded"]["mae"] for f in per_fold]))
    mean_r2 = float(np.mean([f["metrics_rounded"]["r2"] for f in per_fold]))
    result = {"window_sec": window_sec, "model": "cnn_attention", "hidden": hidden,
              "mean_rounded_mae": mean_mae, "std_rounded_mae": std_mae,
              "mae_per_sec": mean_mae / window_sec, "mean_rounded_r2": mean_r2,
              "per_fold": per_fold, "duration_seconds": round(time.time() - t0, 2),
              "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print(f"\n=== CNN-attention LOSO: mae={mean_mae:.4f}+/-{std_mae:.4f}  mae_per_sec={mean_mae / window_sec:.4f} "
          f"r2={mean_r2:.4f}  ({(time.time() - t0) / 60:.1f}m total) ===")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--participants", type=str, default=None)
    ap.add_argument("--participant-norm", action="store_true",
                     help="per-channel z-score each participant's raw waveforms using their own stats")
    ap.add_argument("--tag", type=str, default="cnn_attention")
    args = ap.parse_args()

    participants_filter = args.participants.split(",") if args.participants else None
    result = run_loso(args.window_sec, args.epochs, args.patience, args.hidden, args.lr, args.batch_size,
                       args.val_frac, args.seed, participants_filter, args.participant_norm)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"loso_clean_{args.tag}_{args.window_sec}s.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved -> {out_path}")

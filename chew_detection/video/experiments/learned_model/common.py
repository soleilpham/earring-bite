"""Shared: TCN model, peak picking, matching / scoring."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.signal import find_peaks

TOL, TOL2 = 0.15, 0.25


def match(det, lab, tol=TOL):
    """One-to-one two-pointer matching (= run_detect_all.match). Returns n true positives."""
    det, lab = np.sort(np.asarray(det, float)), np.sort(np.asarray(lab, float))
    i = j = tp = 0
    while i < len(det) and j < len(lab):
        if lab[j] < det[i] - tol:
            j += 1
        elif det[i] < lab[j] - tol:
            i += 1
        else:
            tp += 1; i += 1; j += 1
    return tp


def match_pairs(det, lab, tol=TOL):
    det, lab = np.sort(np.asarray(det, float)), np.sort(np.asarray(lab, float))
    i = j = 0; out = []
    while i < len(det) and j < len(lab):
        if lab[j] < det[i] - tol:
            j += 1
        elif det[i] < lab[j] - tol:
            i += 1
        else:
            out.append((det[i], lab[j])); i += 1; j += 1
    return out


def prf(tp, nd, nl):
    P = tp / max(1, nd); R = tp / max(1, nl)
    return P, R, 2 * tp / max(1, nd + nl)


def pick_peaks(score, t, th, min_dist_s, fps=30.0):
    d = max(1, int(round(min_dist_s * fps)))
    pk, _ = find_peaks(score, height=th, distance=d)
    out = []
    for p in pk:                                 # parabolic sub-frame refinement
        if 0 < p < len(score) - 1:
            a, b, c = score[p - 1], score[p], score[p + 1]
            den = a - 2 * b + c
            dx = 0.5 * (a - c) / den if den < 0 else 0.0
            dx = float(np.clip(dx, -0.5, 0.5))
            out.append(np.interp(p + dx, np.arange(len(t)), t))
        else:
            out.append(t[p])
    return np.array(out), score[pk]


class TCNBlock(nn.Module):
    def __init__(s, c, dil, p=0.15):
        super().__init__()
        s.c1 = nn.Conv1d(c, c, 3, padding=dil, dilation=dil); s.n1 = nn.BatchNorm1d(c)
        s.c2 = nn.Conv1d(c, c, 1); s.n2 = nn.BatchNorm1d(c); s.dp = nn.Dropout(p)

    def forward(s, x):
        h = F.gelu(s.n1(s.c1(x)))
        h = s.n2(s.c2(s.dp(h)))
        return F.gelu(x + h)


class Net(nn.Module):
    """Per-frame features (B,T,C) -> chew logit per frame (B,T). RF about +-2.1 s at 30 fps."""
    def __init__(s, n_in, ch=64, dils=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        s.inp = nn.Sequential(nn.Conv1d(n_in, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.GELU())
        s.tcn = nn.Sequential(*[TCNBlock(ch, d) for d in dils])
        s.head = nn.Conv1d(ch, 1, 1)

    def forward(s, x):
        return s.head(s.tcn(s.inp(x.transpose(1, 2)))).squeeze(1)


def gauss_target(t, times, sigma_s, w=None):
    y = np.zeros(len(t), np.float32)
    for k in times:
        j = np.searchsorted(t, k)
        lo, hi = max(0, j - 8), min(len(t), j + 9)
        y[lo:hi] = np.maximum(y[lo:hi], np.exp(-0.5 * ((t[lo:hi] - k) / sigma_s) ** 2))
    return y


def nms(t, p, th, gap):
    """Greedy non-maximum suppression over scored candidate times."""
    keep = []
    for i in np.argsort(-p):
        if p[i] < th:
            break
        if all(abs(t[i] - t[j]) >= gap for j in keep):
            keep.append(i)
    return np.sort(t[keep])

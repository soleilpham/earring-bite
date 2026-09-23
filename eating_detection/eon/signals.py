"""Sampling-rate, window and STFT constants shared by the feature builders.

The STFT parameters are identical to the published eating_or_not baseline, so
the spectrogram-derived features in features_v2.py are directly comparable to it.
"""
from __future__ import annotations


# ═══════════════════════════════════════════════════════════════════════════
# 1. Dataset geometry
# ═══════════════════════════════════════════════════════════════════════════


FS       = 50
WINDOW_S = 8


NPERSEG  = 128
HOP      = 8
FREQ_MAX = 12.5

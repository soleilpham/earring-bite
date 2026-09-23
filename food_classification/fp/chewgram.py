"""The torch device every model in this package runs on (CUDA, else Apple MPS,
else CPU). The ChewGram classes that used to live here were never used by
train2.py and were removed on 2026-09-23.
"""
from __future__ import annotations

import torch

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

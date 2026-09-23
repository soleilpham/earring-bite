"""Eating / not-eating detection from a wearable earring — the final model.

Layout
------
signals.py          sampling-rate, window and STFT constants
features.py         autocorrelation and Hjorth statistics
design.py           within-recording z-scoring and the +/-k context stack
splits.py           leave-one-subject-out and leave-one-food-out folds
model.py            the ExtraTrees factory
metrics.py          one scoring path for every table
"""

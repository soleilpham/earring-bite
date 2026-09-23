"""VENDORED copy of the parts of food_prediction/ this package needs.

Why a copy instead of an import: chewgram_2dcnn/ is self-contained on
purpose -- it reads its own session_dataset.txt, builds its own cache, and
writes its own results/ and logs/, so nothing it produces can be destroyed by
a sync of food_prediction/results/ (which has already happened once and took
a completed 120-fold sweep with it).

PINNED, NOT LIVE. config.py, features.py, session.py, evaluate.py and
ledger.py were byte-identical copies of food_prediction/ as of 2026-08-13
except for the three path constants in config.py (DATA_DIR, CACHE_DIR,
RESULTS_DIR), which point inside this package, and minus every definition this
package never calls (removed 2026-09-23). chewgram.py now holds only the torch
DEVICE choice.

The tradeoff this buys and costs: isolation, at the price of divergence. If
food_prediction/features.py changes how a channel is derived, this copy will
NOT follow, and the two packages' numbers stop being comparable. Re-copy
deliberately when that matters.
"""

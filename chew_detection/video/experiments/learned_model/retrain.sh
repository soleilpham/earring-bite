#!/bin/sh
# Re-train the deployable model from whatever annotation files exist, then write predictions.
# 1) edit reviewed_windows.json when a reviewer finishes a stretch ({sid: {INITIALS: [[t0, t1], ...]}});
#    files not listed there count as reviewed up to their last reviewer-touched chew + 0.7 s.
# 2) sh retrain.sh            (~2-4 min on MPS; CV evaluation: python train.py --variant tcn --cv, ~1 h)
cd "$(dirname "$0")"
PY=../../../../.venv/bin/python
$PY train.py --variant tcn_ann --use-annotations --final --cv_from tcn && \
$PY infer.py --model models/tcn_ann.pt && $PY infer.py --model models/tcn_ann.pt --audio_fill

#!/usr/bin/env bash
# The two training runs the whole battery is built on. Everything else in
# fewshot/ is offline numpy over what these two write into embeddings/.
#
#   S  the SUBSTRATE. `--burst-split drop_tail` instead of the reference's
#      truncate, because the protocols need EVERY chew: truncate keeps the
#      first 32 of each burst and discards 33.7% of all chews recorded, and
#      those discarded chews are exactly the late-in-the-meal query set.
#   R  the stage-8 REFERENCE, verbatim, for continuity with the 0.4335 headline.
#      Its own timing control differs from S's -- every split mode changes the
#      sampling scheme, so the two are scored against their own controls, never
#      each other's.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
cd "$HERE"

export CG2D_DUMP_EMBEDDINGS=1 CG2D_DUMP_SOURCE=1 CG2D_DUMP_CKPT=1
export CG2D_REQUIRE_EMBEDDINGS=1 CG2D_REQUIRE_LOGITS=1

COMMON="--target food --features ppg_green --mode contrastive --contrastive-epochs 20
        --front 2d_fusion --readout gru --bursts --seg-ms 250 --max-chews 32 --max-epochs 30"

echo "=== S: substrate (drop_tail, every chew kept) ==="
$PY train2.py $COMMON --burst-split drop_tail --split-min-tail 2 \
    2>&1 | tee "fewshot/logs/substrate_S.log"

echo "=== R: stage-8 reference (truncate) ==="
$PY train2.py $COMMON \
    2>&1 | tee "fewshot/logs/substrate_R.log"

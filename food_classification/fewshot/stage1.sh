#!/usr/bin/env bash
# The offline few-shot battery: every protocol x k x gap x pick x control x
# method cell, scored off the substrate-S dumps in embeddings/ and tile_logits/.
# No training, no GPU. Resumable: cells already in fewshot/results/battery.jsonl
# are skipped. The 0.44 headline is the cell
#   protocol=same_rec k=50 gap=0 pick=random control=none method=maha  (0.4444)
# against the no-support base of 0.2096 (protocol=whole method=base).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
cd "$HERE"
export PYTHONWARNINGS="ignore::UserWarning,ignore::FutureWarning"

echo "=== battery: protocols x k x gap x pick x control x method ==="
$PY fewshot/run.py --config S

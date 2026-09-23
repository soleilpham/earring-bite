# food_classification — few-shot 6-way food classifier

A per-chew 2-D chewgram encoder (PPG-green, `2d_fusion` front, GRU readout,
contrastive pre-training) trained leave-one-participant-out, then calibrated on a
held-out wearer with a handful of that wearer's own labelled "anchor" chews.

| | block macro-F1 (6 foods, chance 0.167) |
|---|---|
| no support set — the LOSO model alone (`whole`, `base`) | **0.2096** |
| 20 anchor chews, head fine-tune (`same_rec`, k=20, `head_ft`) | 0.4443 |
| 50 anchor chews, Mahalanobis prototypes (`same_rec`, k=50, `maha`) | **0.4444** |

**Read before quoting.** Each participant ate each food once per ear, so within a
participant *recording → food* is a bijection. The support set shares the recording
with the query in `same_rec`, and the gain collapses when support and query are
separated in time (60 s gap: significant cells 18/24 → 1/14). Most of the 0.21 → 0.44
lift is recording/temporal proximity, not food. Full argument, controls and 1,742
cells: web app → **/write-ups** (few-shot README/RESULTS/PREMISE) and the standalone
few-shot battery report linked there.

Code copied byte-for-byte from `CURR/eating_classify/` (now in `delete/`), except the
two shell scripts (interpreter default and the retired `evidence.py` calls removed).

## Layout

```
train2.py, data2.py, model2.py, encoders.py, context.py, pairing.py, presig.py,
imageops.py, data_v2_loader.py, fp/        the encoder and its LOSO training loop
fewshot/run.py, methods.py, episodes.py, controls.py, scoring.py, store.py, configs.py
                                             the offline few-shot battery
fewshot/substrate.sh   trains substrate S (the battery's) and R (stage-8 reference)
fewshot/stage1.sh      runs the battery over S's dumps
fewshot/test_fewshot.py  invariance / wiring checks
session_dataset.txt    the dataset (legacy per-bite session export; S uses --dataset v1)
cache/blocks.npz       the parsed block cache of session_dataset.txt
embeddings/, tile_logits/   substrate S's per-fold dumps (10 folds) -- the battery's input
reference/             the stored outputs: battery.jsonl, the ledger, S's training log,
                       and pristine copies of embeddings/ and tile_logits/
results/, fewshot/results/   empty; runs write here
```

`session_dataset.txt` is NOT the same data as `processed_outputs/session_dataset_v2`
(the later L/R-aligned rebuild); the numbers above were produced on this file, which
is why it is bundled.

## Reproduce

Interpreter: the repo `.venv` (torch 2.13, numpy 2.5.2, scikit-learn 1.9.0).

```bash
cd food_classification
export PY=../.venv/bin/python

# the battery, from the bundled substrate dumps (minutes, CPU)
bash fewshot/stage1.sh
# or just the headline cells
$PY fewshot/run.py --config S --protocols same_rec whole --controls none --methods maha head_ft base

# retrain substrate S (10 LOSO folds, ~50 min on Apple MPS); overwrites embeddings/ and
# tile_logits/ -- compare against reference/
CG2D_DUMP_EMBEDDINGS=1 CG2D_DUMP_SOURCE=1 CG2D_DUMP_CKPT=1 \
CG2D_REQUIRE_EMBEDDINGS=1 CG2D_REQUIRE_LOGITS=1 \
$PY train2.py --target food --features ppg_green --mode contrastive --contrastive-epochs 20 \
    --front 2d_fusion --readout gru --bursts --seg-ms 250 --max-chews 32 --max-epochs 30 \
    --burst-split drop_tail --split-min-tail 2
```

`train2.py` skips any configuration already present in `results/`'s ledger, which is
why the stored ledger lives in `reference/` and `results/` starts empty.

## Verification (2026-09-22)

* **Battery:** `fewshot/run.py` from this folder re-scored 79 cells (`same_rec` + `whole`,
  `maha`/`head_ft`/`base`, every k/gap/pick); all 79 rows are identical to
  `reference/battery.jsonl` apart from the wall-clock `seconds` field, including 0.4444,
  0.4443 and 0.2096.
* **Training:** one fold of substrate S (held-out P12) was retrained here. Its embedding,
  head and source dumps are byte-identical to the reference, and all 37 checkpoint tensors
  are equal; the `.net.pt` file differs by 65 bytes only because it pickles the module
  path, which changed with the folder name. The other nine folds were not retrained.

## Dead-code removal (2026-09-23)

Definitions unreachable from `train2.py`, `fewshot/run.py` and `fewshot/test_fewshot.py`
were removed (mostly unused constants/featurizers vendored into `fp/`); originals are
in `delete/pre_prune_2026-09-23/`. No CLI option or reachable code path was changed.
Check after pruning: the S/R/C/M fold keys (the embedding filenames) are unchanged,
`test_fewshot.py` passes, and the same 79 battery cells are again identical to
`reference/battery.jsonl` (0.4444 / 0.4443 / 0.2096).

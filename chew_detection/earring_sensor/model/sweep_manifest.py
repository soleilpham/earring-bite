"""Single source of truth for what the 28-07 sweep runs -- shared by
run_28_07_sweep.py (executes these) and generate_28_07_page.py (shows
planned-but-not-yet-run entries as pending, so the page's progress bar and
tables are correct even mid-sweep). Real baseline context: the user's cited
0.7145 mae / 0.0893 mae/sec number is a leaked, non-deployable result (see
CLEAN_LOSO_README.md) -- the real number to beat is 0.1533 mae/sec
(CNN+HistGBM-hurdle blend, full 10-participant LOSO). Target: < 0.077 mae/sec.
"""
from __future__ import annotations

KINEMATIC_KINDS = ["acc", "vel", "pos", "jerk"]
KINEMATIC_LABELS = {"acc": "acceleration", "vel": "velocity", "pos": "position", "jerk": "jerk"}
AXES = ["x", "y", "z"]

REAL_BASELINE_MAE_PER_SEC = 0.1533
REAL_BASELINE_MAE = 1.2264
REAL_BASELINE_R2 = 0.754
TARGET_MAE_PER_SEC = 0.077


def acc_kinematic_cnn_variants():
    """20 variants: {acc,vel,pos,jerk} x {x,y,z,combo,magnitude}."""
    variants = []
    for kind in KINEMATIC_KINDS:
        for axis in AXES:
            variants.append({"tag": f"cnn_{kind}_{axis}", "category": "acc_kinematic_cnn",
                              "channels": [f"{kind}_{axis}"],
                              "label": f"{KINEMATIC_LABELS[kind]} — {axis} axis only"})
        variants.append({"tag": f"cnn_{kind}_combo", "category": "acc_kinematic_cnn",
                          "channels": [f"{kind}_x", f"{kind}_y", f"{kind}_z"],
                          "label": f"{KINEMATIC_LABELS[kind]} — x+y+z combined"})
        variants.append({"tag": f"cnn_{kind}_magnitude", "category": "acc_kinematic_cnn",
                          "channels": [f"{kind}_mag"],
                          "label": f"{KINEMATIC_LABELS[kind]} — magnitude only"})
    return variants


def ppg_residual_cnn_variants():
    """6 variants: ir/green x residual1/residual2, plus residual1/2 magnitude
    (sqrt(ir^2+green^2))."""
    specs = [
        ("res1_ir", "PPG IR — residual1"), ("res2_ir", "PPG IR — residual2"),
        ("res1_green", "PPG green — residual1"), ("res2_green", "PPG green — residual2"),
        ("res1_mag", "PPG residual1 — IR+green magnitude"), ("res2_mag", "PPG residual2 — IR+green magnitude"),
    ]
    return [{"tag": f"cnn_{ch}", "category": "ppg_residual_cnn", "channels": [ch], "label": label}
            for ch, label in specs]


def heuristic_channels():
    """Every channel gets a peak-counting-heuristic entry too (raw acc x/y/z
    /magnitude, all 4 kinematic derivatives x/y/z/magnitude, all 6 ppg
    residual variants) -- 22 total."""
    from kinematic_features import ALL_CHANNELS
    labels = {}
    for kind in KINEMATIC_KINDS:
        for axis in AXES:
            labels[f"{kind}_{axis}"] = f"{KINEMATIC_LABELS[kind]} — {axis} axis"
        labels[f"{kind}_mag"] = f"{KINEMATIC_LABELS[kind]} — magnitude"
    labels.update({
        "res1_ir": "PPG IR — residual1", "res2_ir": "PPG IR — residual2",
        "res1_green": "PPG green — residual1", "res2_green": "PPG green — residual2",
        "res1_mag": "PPG residual1 — IR+green magnitude", "res2_mag": "PPG residual2 — IR+green magnitude",
    })
    return [{"tag": f"heuristic_{ch}", "category": "heuristic", "channels": [ch], "label": labels[ch]}
            for ch in ALL_CHANNELS]


# Combo experiments are picked dynamically (they depend on which individual
# channels/heuristics won), but we pre-register their tags/labels here so the
# page can show them as "pending" slots before the orchestrator decides their
# exact channel lists.
COMBO_PLAN = [
    {"tag": "combo_top_channels_cnn", "category": "combo",
     "label": "CNN on the top-3 individually-best raw channels, fused"},
    {"tag": "combo_heuristic_weighted", "category": "combo",
     "label": "Weighted blend of the top heuristics (acc+ppg), weights tuned on train folds"},
    {"tag": "combo_cnn_plus_heuristic_blend", "category": "combo",
     "label": "Best CNN variant blended with best heuristic (per-fold validation-tuned weight)"},
    {"tag": "combo_lr_prediction_ensemble", "category": "combo",
     "label": "Left+right earring prediction-level ensemble (best CNN variant, paired by timestamp)"},
    {"tag": "combo_lr_channel_fusion", "category": "combo",
     "label": "Left+right earring channel-level fusion (2x channels into one CNN, paired by timestamp)"},
    {"tag": "combo_eating_gate_lr_fused", "category": "combo",
     "label": "Genuinely-LOSO eating-or-not model (raw_acc) gates the best CNN variant, left/right fused"},
    {"tag": "combo_heuristic_eating_gate_lr_fused", "category": "combo",
     "label": "LOSO PPG IR residual1 smooth peak counting; Eating-or-not fusion model (left/right calibrated average) informed"},
]

CATEGORY_LABELS = {
    "acc_kinematic_cnn": "Acc kinematic CNN+attention (position / velocity / acceleration / jerk)",
    "ppg_residual_cnn": "PPG residual CNN+attention (IR / green, residual1 / residual2)",
    "heuristic": "Curve-smoothing + peak-counting heuristics",
    "combo": "Combinations (heuristics x CNN, left/right fusion, eating-gate)",
    "sota": "State-of-the-art push (target < 0.077 mae/sec) — closed-loop LOSO iteration",
}

# Open-ended track: state-of-the-art time-series architectures/techniques
# aimed specifically at the < 0.077 mae/sec target, evaluated with the same
# leak-free full 10-participant LOSO contract as everything else on this
# page. New rows get appended here (and given a real "label"/"note") as each
# approach is tried -- unlike the other *_PLAN lists above, this one is
# expected to grow over the course of the session rather than being a fixed
# up-front manifest, since which approach to try next depends on what the
# previous ones showed (closed-loop iteration, not a static grid).
SOTA_PLAN = [
    {"tag": "sota_domain_adversarial", "category": "sota",
     "label": "Domain-adversarial CNN+attention (gradient-reversal participant classifier -- "
              "targets the diagnosed between-participant-heterogeneity bottleneck directly)"},
    {"tag": "sota_patch_transformer", "category": "sota",
     "label": "Patch-based Transformer encoder (PatchTST-style: window -> patch tokens -> "
              "full multi-head self-attention, not single-query pooling)"},
    {"tag": "sota_pretrain_finetune", "category": "sota",
     "label": "Self-supervised masked-reconstruction pretraining (all participants, unlabeled) "
              "+ per-fold LOSO fine-tune"},
]

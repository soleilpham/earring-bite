"""The site's page catalogue and its URL history.

Three things live here so that adding or renaming a page touches one file:

  REPORTS / ANALYSIS / TOOLS   the rows the index page and the hamburger menu
                               are both built from. Each row names an ENDPOINT
                               (`blueprint.view`), never a URL -- `url_for`
                               turns it into a path at render time, so a route
                               can be renamed in its blueprint without editing
                               a single template.

  LEGACY_URLS                  every URL this site has ever served that is no
                               longer the canonical one, mapped to the endpoint
                               that replaced it. routes/legacy.py registers a
                               301 for each, so old links and bookmarks keep
                               working.

WHY THE RENAME: the reports were routed by the date they were written
(/24-08, /16-08, /13-08 ...), which is unreadable in a browser history, a Slack
paste or a citation -- you cannot tell /16-08 from /18-08 without opening both.
The date is still shown on the index; it is just no longer the address. The old
URLs are permanent redirects, not deletions.
"""
from __future__ import annotations

# One row per report, newest first. `date` is display text only.
REPORTS = [
    {"endpoint": "reports.eating_final", "date": "final",
     "title": "Eating detection — the final model",
     "blurb": "0.964 LOSO macro-F1 at 96% daily-wear specificity: ear-agnostic acc/PPG ExtraTrees fusion, 12 s."},
    {"endpoint": "reports.chew_count_loso", "date": "final",
     "title": "Chew counting — every leak-free LOSO run",
     "blurb": "CNN, GBM, hurdle and blend leaderboard, per-channel sweep and the converged 6,000-trial search."},
    {"endpoint": "reports.write_ups", "date": "archive",
     "title": "Write-ups archive — every retired package's findings",
     "blurb": "READMEs, model cards, audits and results write-ups, plus the few-shot, suite and food-CNN reports."},
    {"endpoint": "reports.chew_spectrogram", "date": "chew-spectrogram",
     "title": "Chew spectrograms — every participant, and four attempts to remove them",
     "blurb": "Per-chew time-frequency signatures for all 10 participants, compared by food."},
    {"endpoint": "reports.feature_graph", "date": "tool",
     "title": "Feature graph — every knob, every value",
     "blurb": "Every setting ever varied in chewgram_2dcnn, ranked by its median margin."},
    {"endpoint": "reports.model_ledger", "date": "24-08",
     "title": "Every model and config, one table",
     "blurb": "Every configuration in the ledger, filterable, with all numbers recomputed from the raw records."},
    {"endpoint": "reports.stage_10_merge", "date": "20-08",
     "title": "Stage 10 — the five-way merge, and what it cost",
     "blurb": "Five stage-8 winners applied together lose to the reference on every seed."},
    {"endpoint": "reports.eating_power_sets", "date": "18-08",
     "title": "eating_or_not — the power sets, and the fusion model that did not exist",
     "blurb": "The ACC power set and the fusion model the write-up claimed but had never built."},
    {"endpoint": "reports.stage_8_sweep", "date": "16-08",
     "title": "Stage 8 — the comprehensive sweep, live",
     "blurb": "489 one-factor configurations around the stage-3 winner, all inside the seed band."},
    {"endpoint": "reports.exhaustive_search", "date": "15-08",
     "title": "The exhaustive transform search — in progress, and the test it does not run",
     "blurb": "96 spectrogram settings searched exhaustively; one survives a held-out re-test."},
    {"endpoint": "reports.image_classify", "date": "14-08",
     "title": "image_classify — 264 renderings of a chew, and none of them names the food",
     "blurb": "264 renderings of a chew as an image, and none of them names the food."},
    {"endpoint": "reports.chewgram_audit", "date": "13-08",
     "title": "chewgram_2dcnn — an audit, and what survived it",
     "blurb": "30 defects audited, and the published headline lost to a control containing no physiology."},
    {"endpoint": "reports.feature_correlation", "date": "12-08",
     "title": "Feature correlation — 30 channels vs. timing, and vs. each other",
     "blurb": "Every channel's correlation with elapsed time, block position and each other."},
    {"endpoint": "reports.anvil_scripts", "date": "11-08",
     "title": "Food prediction on Anvil — every script, explained",
     "blurb": "All six food_prediction scripts explained section by section."},
    {"endpoint": "reports.food_prediction_gcp", "date": "06-08",
     "title": "Food prediction — stage-1 sweep on GCP",
     "blurb": "Stage-1 model x window sweep for food and group, run on two GCE VMs."},
    {"endpoint": "reports.lr_ensembling", "date": "04-08",
     "title": "Left/right ensembling & the eating-gated chew count",
     "blurb": "Ten left/right earring ensembling techniques, and a 95.8% eating classifier."},
    {"endpoint": "reports.chew_count_sweep", "date": "28-07",
     "title": "Chew count — kinematic CNN & PPG residual sweep",
     "blurb": "Kinematic CNN, PPG residuals and heuristic baselines across window sizes."},
    {"endpoint": "reports.confound_audit", "date": "26-07",
     "title": "Feature confound audit & structure-aux eating detection",
     "blurb": "Every structure feature given a confound verdict, plus the clean-feature CNN results."},
    {"endpoint": "reports.food_classification", "date": "26-07",
     "title": "Food classification — can the exact food be recovered?",
     "blurb": "A timing-only control beats the 242-feature sensor model at naming the food."},
    {"endpoint": "reports.finalized_eating", "date": "26-07",
     "title": "Finalized eating detection — fusion model scorecard",
     "blurb": "The finalized fusion model scored on same-subject and unseen-subject splits."},
    {"endpoint": "reports.model_dashboard", "date": "25-07",
     "title": "Model dashboard — chew count, chew-or-not, eating-or-not",
     "blurb": "Chew count, chew-or-not and eating-or-not across window sizes."},
    {"endpoint": "reports.training_reports", "date": "23-07",
     "title": "ML training sessions — per-target model reports",
     "blurb": "Hub for the four per-target training reports."},
    {"endpoint": "reports.training_report", "date": "23-07", "sub": True,
     "args": {"slug": "eating"}, "title": "— Is eating",
     "blurb": "eating_or_not: classical and deep families over the 86-feature vector."},
    {"endpoint": "reports.training_report", "date": "23-07", "sub": True,
     "args": {"slug": "chewing"}, "title": "— Chew detection",
     "blurb": "chew_times: per-timestep chew-moment classification at ±150 ms tolerance."},
    {"endpoint": "reports.training_report", "date": "23-07", "sub": True,
     "args": {"slug": "food-texture"}, "title": "— Food texture",
     "blurb": "food_texture: 7-class classification over idle plus the six foods."},
    {"endpoint": "reports.combo_model", "date": "23-07",
     "title": "Combo model — greedy grid search for chew count",
     "blurb": "Greedy grid search over chew_times x chew_count x model x window."},
    {"endpoint": "reports.chew_window_sweep", "date": "17-07",
     "title": "Chew detection — window & architecture sweep",
     "blurb": "1D-CNN, GRU, LSTM and CNN-LSTM over six window sizes."},
]

# Live analysis tools. Not reports: they read the dataset on each request.
ANALYSIS = [
    {"endpoint": "outside.outside_dataset", "title": "Outside dataset (post-session tail)",
     "blurb": "The hours after the study: binary eating labels, bouts and coverage per participant."},
    {"endpoint": "viewer.signal_viewer_page", "title": "Signal viewer (participant \u00d7 device)",
     "blurb": "Any channel as a 1-D trace and a 2-D spectrogram, with the full STFT settings panel."},
    {"endpoint": "analysis.signals_page", "title": "Signal player",
     "blurb": "Scrub any session with chew ticks and food blocks over the raw signal."},
    {"endpoint": "analysis.chewing_page", "title": "Chewing behaviour",
     "blurb": "Chews per bite, burst duration and chew rate, per participant and food."},
    {"endpoint": "analysis.evolution_page", "title": "Chew evolution & representations",
     "blurb": "How chewing changes across a single food block."},
]

TOOLS = [
    {"endpoint": "tools.image_lab_page", "title": "Image manipulation (chew spectrograms)",
     "blurb": "The first N chews of any participant, ear, food and channel, as one image."},
    {"endpoint": "tools.food_roster_page", "title": "Food roster (all participants, both ears)",
     "blurb": "One food across all 10 participants and both earrings, stepped side by side."},
    {"endpoint": "tools.page_get_taps", "title": "Audio forensics (taps)",
     "blurb": "Tap detection and review across sessions."},
    {"endpoint": "tools.page_get_tap_data", "title": "Align data",
     "blurb": "Audio/sensor alignment and offset editing."},
]

# HIDDEN, NOT DELETED: reports.shirley_log is deliberately absent from REPORTS,
# so it appears neither on the index nor in the menu. The route resolves for
# anyone with the URL; leaving the row out is the whole mechanism.
HIDDEN_ENDPOINTS = ("reports.shirley_log",)

# Old URL -> the endpoint that now serves it. routes/legacy.py turns each into a
# 301. Nothing here may be deleted: these are addresses that exist in other
# people's notes and browser histories.
LEGACY_URLS = {
    "/17-07":                     "reports.chew_window_sweep",
    "/23-07":                     "reports.training_reports",
    "/23-07/combo-model":         "reports.combo_model",
    "/25-07":                     "reports.model_dashboard",
    "/26-07":                     "reports.confound_audit",
    "/26-07/food-classification": "reports.food_classification",
    "/26-07/finalized-eating":    "reports.finalized_eating",
    "/28-07":                     "reports.chew_count_sweep",
    "/04-08":                     "reports.lr_ensembling",
    "/06-08":                     "reports.food_prediction_gcp",
    "/11-08":                     "reports.anvil_scripts",
    "/12-08":                     "reports.feature_correlation",
    "/13-08":                     "reports.chewgram_audit",
    "/14-08":                     "reports.image_classify",
    "/15-08":                     "reports.exhaustive_search",
    "/16-08":                     "reports.stage_8_sweep",
    "/18-08":                     "reports.eating_power_sets",
    "/20-08":                     "reports.stage_10_merge",
    "/24-08":                     "reports.model_ledger",
}

# The three per-target training reports were /23-07/<slug> with these slugs.
# The slug is part of the URL, so renaming the prefix renames these too.
LEGACY_TRAINING_SLUGS = {
    "iseating":   "eating",
    "ischewing":  "chewing",
    "foodtexture": "food-texture",
}

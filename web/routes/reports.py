"""The dated report pages -- every page whose numbers are frozen.

Each was routed by the date it was written (/24-08, /16-08 ...). They are now
routed by what they are about; catalog.LEGACY_URLS keeps every old address
alive as a 301. See catalog.py for the rename table and the reasoning.
"""
from __future__ import annotations
from flask import Blueprint, abort, render_template, send_from_directory

from core import CHEW_VIDEO_OUT_DIR

bp = Blueprint("reports", __name__)


@bp.route("/eating-final")
def eating_final():
    """The released eating model (eating_detection/, train_v5 at 12 s): the
    operating points, curve, sensor split, span sweep, LOFO and ablations.
    Payload static/report_data/eating_final.json, baked once by
    bake_archive_reports.py from eating_or_not_final/results."""
    return render_template("eating_final.html")


@bp.route("/chew-count-loso")
def chew_count_loso():
    """chew_counting/'s leak-free LOSO leaderboard, the 28-07 per-channel
    sweep and the 6000-trial search trace. Payload
    static/report_data/chew_count_clean.json from bake_archive_reports.py."""
    return render_template("chew_count_loso.html")


@bp.route("/write-ups")
def write_ups():
    """Every markdown write-up from the packages retired in the 2026-09-22
    clean-up, plus links to their three standalone HTML reports (copied into
    static/archive/). Payload static/report_data/writeups.json."""
    return render_template("write_ups.html")


@bp.route("/chew-window-sweep")
def chew_window_sweep():
    """Static snapshot of the chew_times/chew_count sweep dashboard -- fallback
    route requested when the Artifact publish tool was temporarily unavailable.
    Update by regenerating web/templates/chew_sweep_results.html from the
    latest results_<w>s.json / feature_search_<w>s.json / hyperparam_search_
    <w>s.json files as more sweep combos complete."""
    return render_template("chew_sweep_results.html")


@bp.route("/training-reports/combo-model")
def combo_model():
    """Static snapshot of the greedy grid-search combo run on the GCE VM
    (chew-sweep-vm), covering chew_times + chew_count x {cnn1d,gru} x
    {5s,8s} x {v2,altered}. Update by pulling the latest gce_pipeline.log /
    greedy_grid_search_state.json from gs://eating-detection-earring/chew-
    sweep-results/_logs/. The machine_learning/models/_logs/ +
    machine_learning/results/generate_combo_model_chew_count.py pipeline that
    originally generated this page was retired in the ML suite refactor and
    no longer exists in this repo -- this route now only serves the frozen
    static snapshot in web/templates/combo_model_chew_count.html; producing
    a fresh one requires new tooling, not a script to re-run."""
    return render_template("combo_model_chew_count.html")


@bp.route("/feature-graph")
def feature_graph():
    """Marginal effect of every knob ever varied in chewgram_2dcnn: for each
    setting, the MEDIAN margin over the timing-only control at each value it has
    been run at, across every complete 10-fold LOSO configuration in the ledger.

    MARGIN, NOT BLOCK F1, because the control is not constant -- it is refitted
    per fold from two timing features and moves with the sampling scheme (0.1737
    to 0.2619 across these configurations). A knob that changes the tiling moves
    the bar and the score together, so raw score would rank several of these
    curves backwards. MEDIAN, not mean, because the groups contain collapsed
    runs scoring 0.0476 and one of those distorts a mean.

    THESE ARE MARGINALS, NOT EXPERIMENTS, and the page says so at the top. Every
    other setting varies freely inside each group, and the search was never
    balanced -- every bursts32 run is also a 2-D-front run because that is the
    order the work happened in. The `split by` control exists to hold the big
    confound (mode / front / readout / bursts / normalize) fixed and show
    whether a shape survives it.

    A knob is counted only where it is ACTIVE. The ledger stores a sentinel 0
    for settings that do not apply to a run, so an unguarded group-by put all
    456 non-contrastive runs on the NT-Xent temperature axis at x=0 and let them
    set the curve. GUARDS in the bake script gate each conditional knob on its
    enabling flag.

    Reads static/report_data/feature_graph.json only, baked by
    web/bake_feature_graph.py. Nothing is computed at request time."""
    return render_template("feature_graph.html")


@bp.route("/model-ledger")
def model_ledger():
    """One filterable table of every model and configuration behind /20-08,
    /16-08 and /13-08, recomputed from the raw ledger rather than concatenated
    from their three payloads.

    WHY IT IS RECOMPUTED. It no longer has to be, for the reason it originally
    did: as of 2026-08-25 all three pages publish the SAME statistic (pooled
    macro-F1 and accuracy from one summed confusion matrix, against a control
    pooled identically and built for that row's own sampling scheme), so
    /13-08's reference row reads 0.4158 where it used to read 0.3363. This page
    still rebuilds from the raw ledger rather than concatenating the three
    payloads, because they remain scoped differently -- see below -- and because
    a table assembled from three bakers drifts the moment one of them changes.

    THE SCOPES ARE SELECTED DIFFERENTLY, because the stages are. /20-08 reads
    `results_s10/` alone (its `N/ref` shares a unit_key with stage 8's, and the
    paired design is void if the reference comes from another machine); /16-08
    is selected by the stage-8 GRID matched on ledger key, NOT by `results_s8/`,
    which contains only a sampling sweep and none of the arms that page is
    about; /13-08 is the whole tree.

    Reads static/report_data/unified_2408.json only, baked by
    web/bake_2408_results.py using chewgram_2dcnn/anvil/surrogate.py for
    scoring, so this page cannot drift from that analysis. Nothing is computed
    at request time. Re-bake after any new run."""
    return render_template("24-08.html")


@bp.route("/stage-10-merge")
def stage_10_merge():
    """Stage 10: the five stage-8 cells applied TOGETHER, at four seeds, against
    a reference re-run in the same environment at the same four seeds.

    Stage 8 was one-factor-at-a-time and stage 9 tested four two-way merges of
    its leaders, none of which raised the result. This is the named five-way
    merge: 7/A/g2000/W64/drop_h + 6/T1/freeze/then5 + 8A/aug/noise0.02 +
    8B/norm/global + 8C/dim/256.

    THE PAGE'S ARGUMENT IS ABOUT WHERE THE FIVE CAME FROM. Each was picked off a
    table of 489 SINGLE DRAWS, and all five sit inside the reference's own seed
    band -- two of them LOST to it. So the page leads with that prior, then with
    the reproduction check (this run's N/ref against the stage-8 ledger's 0.4153),
    and only then with the delta. A paired test is worth exactly as much as its
    pairing, so if the reference does not reproduce, section 3 says so in red and
    the deltas below it are not to be read.

    THE HONEST n IS SEEDS, NOT FOLDS. The headline is a paired t over the four
    seeds, both arms scored on identical folds. An arm short of 10/10 folds is
    excluded rather than partially credited -- a pooled macro-F1 over 9
    participants is a different statistic from one over 10, which is the defect
    that made stage 9's m1 unreadable.

    Section 5 is the leave-one-out block, which is the only thing that can
    attribute a five-knob delta to one knob.

    Reads static/report_data/stage10_results.json only, baked by
    web/bake_stage10_results.py. Nothing is computed at request time, and the
    bake does not reimplement scoring: it imports food_ppg_green_stage10 and
    calls the same build_grid / S4.score the command-line report uses, so the
    page and the report cannot drift apart. The page polls the JSON every 60 s
    while the sweep runs and stops polling once every fold is in."""
    return render_template("20-08.html")


@bp.route("/eating-power-sets")
def eating_power_sets():
    """eating_or_not: the two power-set sweeps the write-up claims were run, and
    the fusion architecture it describes -- neither of which existed.

    optuna_8s.db is a 432-trial Optuna/Hyperband search over ONE fixed input
    (raw_acc, 8s) with no modality, axis, or fusion-architecture variable in it;
    all 19 sampled params are encoder/optimization knobs. And for a
    single-modality combo, FusionModel takes its mode="single" path -- one
    shared encoder, no second branch, no concatenation, and no tabular branch
    anywhere in the repo. So both experiments here are new.

    exp1 (21 runs): all 7 non-empty subsets of the three ACC axes. No
    two-of-three effect -- 2-axis subsets are the WORST group (.9602) against
    1-axis .9689 and 3-axis .9681, and best-to-worst spread (.0218) barely
    clears within-subset seed sd (.0166). Axis choice barely matters.

    exp2 (186 runs): 31 subsets of {ppg_green, ppg_ir, acc_x, acc_y, acc_z} x
    {cnn1d, DeepTabularFusion} x 3 seeds. The fusion model wins 29/31, but the
    effect is almost entirely PPG: +.0977 on ppg-only, +.0088 on mixed,
    +.0037 (not significant) on acc-only -- and +.0003 on the exact
    configuration the write-up describes. Best cell in the grid is IXY/fusion
    (.9807), which contains PPG.

    Validated against the existing sweep: the acc_x+acc_y+acc_z/seed-0 cell
    reproduces results/fusion_default/raw_acc/results_8s.json to six decimals.

    Reads static/report_data/eating_powerset.json only, baked by
    web/bake_eating_powerset.py from eating_or_not/results/*.json. Nothing is
    computed at request time.

    CAVEAT the page carries prominently: common_split.ratio_split_indices mixes
    every participant across train/val/test, so every number here (and every
    published one it is compared against) is unseen-TIME, not unseen-PERSON.
    loso_evaluation.py has never been run."""
    return render_template("18-08.html")


@bp.route("/stage-8-sweep")
def stage_8_sweep():
    """Stage 8: stages 6 and 7 merged into one grid, plus every flag neither of
    them varied. 489 configurations x 10 LOSO folds, on one NVIDIA L4 in
    us-east1-c (the 1-GPU project quota is what makes this a ~60 h job rather
    than a ~35 min array on Anvil).

    373 of the 489 are the SAMPLING MAP -- gap_ms x max_chews x nine chopping
    strategies. It exists because `--max-chews 32` truncates any longer burst
    and drops the remainder: 15,738 of 46,748 chews, 33.7%, across 528 of the
    1,304 bursts. The rest fills holes an audit found by diffing the two grids
    against train2's 75 flags (they varied 31): augmentation tested WITH
    pretraining for the first time, --grl participant invariance, and the
    --normalize / --no-dt ablations.

    EVERYTHING ON THE PAGE IS RANKED BY MARGIN over each configuration's OWN
    timing-only control, never by block F1. Sorted by score the table would rank
    close to backwards.

    THAT CONTROL WAS WRONG UNTIL 2026-08-25 for every arm that splits bursts.
    `pooled_report.pooled_control()` never received `--burst-split`, so all 311
    non-truncate cells in the sampling map were scored against the TRUNCATE
    control -- exactly what data2.sample_table_bursts' docstring warns against.
    Re-baked with each cell's own control, 282 of 431 rows moved and 69 block-7
    cells that appeared to beat their control no longer do (254 -> 185 of 312).
    The block-7 leader is unchanged (`7/A/g2000/W64/drop_h`, +0.2128 -> +0.2146,
    its control barely moves because drop_tail at W=64 emits 1388 tiles against
    truncate's 1304), but the runner-up is not: `7/A/g2000/W64/anchor_end` fell
    from +0.2119 to +0.1595 out of the top eight, because anchor_end emits 1504
    tiles and its control rises 0.1773 -> 0.2297. The whole-grid top eight is
    untouched, all of it truncate.

    The page also carries the reason not to trust its own top row: simulated at
    the measured seed sd (0.028), a search of 489 IDENTICAL configurations
    returns an apparent winner +0.085 above the truth, larger than the biggest
    real effect ever measured in this package (+0.061). So section 5 is the
    paired test -- both arms scored on the same participants and the same
    bootstrap resamples, which cancels fold difficulty instead of counting it
    twice.

    Reads static/report_data/stage8_results.json only, baked by
    web/bake_stage8_results.py. Nothing is computed at request time, and the
    bake does not reimplement scoring: it imports food_ppg_green_stage8 and
    calls the same build_grid / score / paired_table the cluster report uses,
    so the page and the report cannot drift apart.

    AUTO-UPDATING while the sweep runs. web/watch_stage8.py pulls the ledger off
    the VM on a timer and re-bakes; the page polls the JSON every 60 s and
    redraws in place, stopping once all folds are in."""
    return render_template("16-08.html")


@bp.route("/exhaustive-search")
def exhaustive_search():
    """image_classify/search_exhaustive.py: the staged-factorial transform search,
    scored for PER-FOOD one-vs-rest rather than the six-way global objective that
    search_transforms.py used on /14-08. 96 spectrogram settings x ~4,710
    candidates (ops x parameters x chains x self-combine x colour x post), with a
    max-statistic permutation null and a held-out participant set.

    THE SWEEP IS IN PROGRESS -- ~18-20 min per setting, ~30 h of wall clock
    remaining. The page reports what is in the ledger at bake time and says so;
    every count on it is derived, so re-baking is the only update needed.

    Headline so far, on 2 of 96 settings: both clear the SEARCH-SET null at
    p<0.05, which is nearly meaningless on its own -- it is a maximum over 4,710
    candidates. The number that matters is the held-out re-test with the food
    fixed in advance, added here by image_classify/confirm_held.py because
    search_exhaustive.py does not run it: the `db` setting fails it (beef 0.5192,
    p=0.31, held set prefers broccoli) and the `power` setting survives it (beef
    0.5599, p=0.046, held set independently picks beef). One p=0.046 from 3
    participants with 94 settings to go and ~4.8 expected by chance is not a
    finding yet, and the page says that in the same size type as the number.

    Reads static/report_data/exhaustive_results.json only, baked by
    web/bake_exhaustive_results.py from the ledger + held_confirm.json + the run
    log. Nothing is computed at request time.

    AUTO-UPDATING while the sweep runs, which is why `live` is still False in
    REPORTS: the route stays static and the freshness lives outside Flask.
    web/watch_exhaustive.py polls the ledger every 60 s and re-runs
    confirm_held.py (incremental) + the bake when it grows; the page polls the
    baked JSON on the same cadence and re-draws itself, stopping once 96 of 96
    settings are in. Every figure on the page is derived from the payload, so
    nothing in the template needs touching as settings land -- if a number here
    ever needs editing by hand, that is a bug in the bake script."""
    return render_template("15-08.html")


@bp.route("/image-classify")
def image_classify():
    """image_classify/: the per-chew spectrograms of /chew-spectrogram turned
    into a 6-way food IMAGE classification problem. build_dataset.py accumulates
    consecutive chews into one picture (4 statistics x 3 image-combines x 2
    normalisations = 24 renderings, 11 accumulation sizes), train_image.py
    trains a small CNN per (rendering, size) with BOTH a stratified random split
    and a 10-fold LOSO, and anvil/train_grid.sbatch runs one array task per
    rendering.

    Headline: nothing. 166 datasets, 1,826 trainings, and LOSO tile accuracy
    sits at 0.180 against a 0.167 chance level with no rendering, statistic or
    accumulation size moving it. The random split reads 0.267 -- that gap is the
    page's subject, not its result, because a random split over images puts a
    test image's own recording in training.

    The page reads static/report_data/imgcls_results.json only (baked by
    web/bake_imgcls_results.py from image_classify/results*/ plus the SLURM
    logs in image_classify/logs*/); nothing is computed at request time.
    Re-bake after any new drop. Note the grid is 15 of 24 renderings -- the
    array was submitted 0-23 and tasks 15-23 have not come back."""
    return render_template("14-08.html")


@bp.route("/chewgram-audit")
def chewgram_audit():
    """chewgram_2dcnn/: three architectures on chewing bursts -- multi-resolution
    TCPB with a per-sample softmax gate, a CNN JEPA (EMA target encoder,
    learnable mask token, latent cosine loss), and a feature-set sweep. All
    numbers read from chewgram_2dcnn/results/*.jsonl, that package's OWN ledger
    -- it is deliberately self-contained (own session_dataset.txt, cache,
    results, logs, and a pinned fp/ copy of food_prediction's modules) after a
    sync of food_prediction/results/ destroyed a finished 120-fold sweep on
    2026-08-13.

    Headline: neither architecture beats plain ChewGram, but the `residual` PPG
    channel set (0.3684, 8/10 folds above chance) beats the raw default (0.2858)
    by more than any architecture change here. NO confound control exists for
    this package, so that number is provisional. Re-baking means re-reading the
    package ledger; the chew-count sweeps (5-80) and the staged 240-unit feature
    search were still running when this was first baked.

    Section 16 is the 2026-08-14 stage-3 drop (chewgram_2dcnn/results3/ +
    logs3/, from anvil/food_ppg_green_stage3.py): 22 of 46 configurations
    ablating the 2-D representation itself. All 22 clear the POOLED timing
    control -- but they are 22 variants of the one bursts32+GRU family section
    14 already found, and four seeds of a single configuration span more
    macro-F1 (0.105) than the six representations do (0.088), so the ranking
    inside the table carries no information. Its tables are static HTML like
    every other prose section; regenerate the numbers with
    `python3 chewgram_2dcnn/anvil/food_ppg_green_stage3.py --report`.

    The per-chew spectrogram accumulations that used to be a section here
    now have their own page, /chew-spectrogram -- this page is the audit."""
    return render_template("13-08.html")


@bp.route("/chew-spectrogram")
def chew_spectrogram():
    """Per-chew spectrogram accumulation, all 10 participants, plus the
    statistics and de-biasing experiments built on top of them. Backed by
    experiment/video/: chew_spectrogram_video.py (per-participant videos),
    chew_spectrogram_compare.py (cross-participant and cross-group grids),
    chew_spectrogram_stats.py (eta^2 decomposition, controls, confusion
    matrices) and chew_spectrogram_debias.py (the four countermeasures).

    Frozen: the page now reads static/report_data/chew_spectrogram_manifest.json
    (baked by web/bake_chew_spectrogram_manifest.py) instead of listing
    experiment/video/out/ at request time -- that directory is still gitignored
    (~1.1 GB of GIFs meant to be regenerated, not committed) and still served by
    /chew-spectrogram/asset/<filename>, which does no computation of its own.
    The page still degrades to regeneration instructions when a piece is
    missing, so a fresh clone (with a stale/empty manifest) renders something
    useful rather than breaking. Re-bake after regenerating anything in
    experiment/video/out/."""
    return render_template("chew-spectrogram.html")


@bp.route("/chew-spectrogram/asset/<path:filename>")
def chew_video_asset(filename):
    return send_from_directory(CHEW_VIDEO_OUT_DIR, filename)


@bp.route("/feature-correlation")
def feature_correlation():
    """Static write-up of a fresh feature-correlation computation over
    food_prediction's 30 raw channels (food_prediction/config.py FEATURES):
    each channel's raw-sample Pearson r against the two timing_features()
    variables (elapsed_s, block_idx), the full 32x32 channel-to-channel
    correlation matrix (30 channels + the 2 timing variables), and two 10-panel
    small-multiple grids showing each of the top-10 timing-correlated channels'
    actual trend -- one grid binned by block_idx (section 3), one by elapsed_s
    deciles (section 4). Computed directly from food_prediction/cache/w8_raw.npy
    via harness.get_window(8) + evaluate.timing_features() + features.build_
    features() -- NOT read from any existing results/*.json, since explore's
    saved confound/redundant_pairs are a different (summary-statistic,
    per-participant-averaged) computation; see the page's own methodology
    callout. Re-baking means re-running the same ad-hoc script against the
    cache, there is no *_data.py reader for this one."""
    return render_template("12-08.html")


@bp.route("/shirley-log")
def shirley_log():
    """Full read of the two labmate result drops, outputs-feng/ and
    results-shirley/ -- ~1.9 GB, handed over as raw outputs and NOT committed
    here (see bake_shirley_log.py's header for what each contains). Supersedes
    the earlier version of this page, which predated the drops and was grepped
    from `shirley log/*.out` SLURM text alone; the artifacts answer several
    questions those logs could only raise.

    The page reads its numbers from static/report_data/shirley_log.json, baked
    by web/bake_shirley_log.py -- re-run that after either drop changes. Two
    things in it are computed rather than read: every outputs-feng metric
    (those files store only raw predicted label strings, no metrics), and the
    fold audit, recovered by cross-tabbing fold id against participant id in
    results-shirley's out-of-fold .npz. That audit is the load-bearing result
    -- results-shirley's 5 folds are NOT participant-grouped (all 10
    participants appear in all 5), so its 0.55-0.65 6-way food numbers are
    blocked-CV, not person-generalisation, and are not comparable to this
    repo's LOPO numbers at /26-07/food-classification."""
    return render_template("shirley-log.html")


@bp.route("/anvil-scripts")
def anvil_scripts():
    """Jargon-explained write-up of all 6 food_prediction Anvil scripts, one
    section each (explore, stage1_gpu, stage1_imaged, sides, aggregate,
    bites) -- account/partition/QOS debugging notes, then a shared glossary
    (LOSO/macro-F1/chance-level/window), then per-script: model(s) in plain
    English, data, methodology, metrics, purpose, results table, and
    per-participant multiline macro-F1 charts (faceted by model / window /
    target for the two stage-1 sections, by variant for sides/aggregate).
    Ranked and discussed purely by raw macro-F1 -- the timing-only-control /
    margin methodology was removed from the food_prediction package itself
    (evaluate.py's timing_features()/run_timing_control(), harness.py's
    control aggregation, explore.py's confound(), run_bites.py's
    ordinal_control(), session.py's block_ordinal()) at the user's explicit
    request, along with every control/margin reference on this page; the only
    reference point left is the plain 1/n_classes chance level, which is
    arithmetic, not a fitted model. Re-parsed from all 78 files in
    food_prediction/logs/ (updated 2026-08-12) -- 1,920 stage-1 LOSO folds
    (100% grid coverage), stage2/stage3/sides/aggregate/bites/explore all finished
    (bites' true array size is 0-3, not 0-9 -- confirmed complete, not
    partial, unlike an earlier version of this page). food_prediction/
    results/*.jsonl was checked and found to hold only earlier local pilot
    runs, not these Anvil array jobs, so logs remain the only source; there is
    NOW READ FROM THE LEDGER, NOT THE LOGS: food_prediction/results/*.jsonl
    holds the real Anvil results as of 2026-08-13 (it previously held only
    local pilot runs, which is why the earlier version of this page parsed log
    text). Stage 1 is complete at the full 1,920 folds, and stage2 (140 evals)
    and stage3 (72 units) finished and got their own sections 4 and 5, which
    renumbered the later sections to 6-9. Re-baking means re-reading those
    jsonl shards, not the .out files."""
    return render_template("11-08.html")


@bp.route("/food-prediction-gcp")
def food_prediction_gcp():
    """Static snapshot of the food_prediction/ stage-1 sweep that ran on two
    GCE VMs (fp-gpu us-central1-c, fp-cpu us-east1-c) plus a small local
    top-up after teardown -- stopped at 1333/1520 units (87.7%) when the VMs
    and staging bucket were deleted, so there is nothing left to refresh from.
    Baked from web/ml_data/food_prediction/ (stage1_gpu.jsonl, stage1_cpu.jsonl,
    stage1_local.jsonl, meta.json, driver logs) via food_prediction_progress_data.py,
    which this route no longer imports -- its reader functions and --refresh
    entrypoint are kept in case the sweep ever resumes on new VMs and the page
    needs re-baking."""
    return render_template("06-08.html")


@bp.route("/lr-ensembling")
def lr_ensembling():
    """Static write-up of the 2026-08-03/04 session: the 10-technique left/right
    ensembling sweep for eating_or_not, the eating-gated chew_count result (a
    95.8%-accurate gate makes MAE *worse* -- the error decomposition is on the
    page), the plain-vs-pretrained chew_count comparison, the four parallel
    chew_count experiment tracks, and the new food_prediction/ search.

    Fully static -- every number is already computed and written into the
    template, so there is no generator to re-run. Figures come from
    machine_learning_/eating_or_not/plot_lr_ensemble.py, copied into
    static/04_08_plots/."""
    return render_template("04-08.html")


@bp.route("/chew-count-sweep")
def chew_count_sweep():
    """Live-updating dashboard for the 2026-07-28 chew_count sweep: kinematic
    acc CNN (position/velocity/acceleration/jerk), PPG residual1/2 CNN,
    peak-counting heuristics, and combos, all LOSO. Regenerated by
    machine_learning_/chew_count_v2/generate_28_07_page.py, driven by
    run_28_07_sweep.py -- re-run that generator to refresh after new results
    land in results/sweep_28_07_log.jsonl."""
    return render_template("28-07.html")


@bp.route("/food-classification")
def food_classification():
    """Static results dashboard for the food_classification/ side-exploration
    (can exact food / food-group / texture characteristics be identified
    from the existing eating-detection PPG+accel data). Hand-written summary
    of food_classification/results/REPORT.md -- regenerate the underlying
    numbers via food_classification/experiments/*.py and update this
    template + REPORT.md together, not auto-generated from one source."""
    return render_template("food_classification_results.html")


@bp.route("/finalized-eating")
def finalized_eating():
    """Scorecard for the finalized eating_or_not fusion model
    (fusion_finetune/raw_acc, 8s window): held-out test-split metrics (same-
    subject generalization) plus LOSO metrics (unseen-subject generalization,
    via machine_learning_/eating_or_not/loso_evaluation.py) and the untuned
    fusion_default baseline across all 6 window sizes for context. Numbers
    via /api/finalized-eating-or-not/summary (eating_or_not_finalized_data.py);
    matplotlib plots (confusion matrices, per-participant LOSO bars, tuning/
    generalization-gap chart) via machine_learning_/eating_or_not/
    plot_finalized_results.py, served as static images below."""
    return render_template("finalized_eating_or_not.html")


@bp.route("/model-dashboard")
def model_dashboard():
    """Top of the page: live status of the 2 Anvil Optuna finetune searches
    (chew_count cnn1d w8, eating_or_not fusion raw_acc w8) -- best trial so
    far, param importance, leaderboard of past trials, vs. the *_default
    baseline -- via finetune_leaderboard_data.py / /api/finetune/*/status.

    Below that, the original sections: chew count (regression) cnn1d/
    acc_only_default: MAE/RMSE/R2/MAPE/SMAPE/WAPE vs. window size. chew_count
    is ~60% zero-actual windows, so the 3 percentage metrics use different
    zero-handling -- see machine_learning_/chew_count/add_more_metrics.py.
    Also has chew_or_not (gru/acc_ppg_default, 5 windows) and eating_or_not
    (fusion/fusion_default, 6 channel-combos x 6 windows) sections:
    accuracy/precision/recall/f1/f1_macro vs. window size + confusion
    matrices, with live done/total progress since both training sweeps may
    still be running.

    Bottom of the page: left/right-earring-informed ensembling results from
    machine_learning_/chew_count_v2/*.py (eating_or_not's 10 techniques,
    chew_count's 4 techniques, and the 49-combo chew_count x eating_or_not
    gating sweep) -- via lr_ensemble_data.py / /api/lr-ensemble/*.

    Very bottom: the MAE-improvements waterfall (round-to-int, poisson/
    negbinom count losses, soft gate weight schedule, post-gate temporal
    smoothing) from machine_learning_/chew_count_v2/mae_improvements_eval.py
    -- via /api/lr-ensemble/mae-improvements."""
    return render_template("new.html")


@bp.route("/confound-audit")
def confound_audit():
    """Feature-confound audit + structure-aux eating_or_not results.
    Was briefly an all-charts clone of /new; replaced per explicit request
    with a focused page: every structure feature from signal_structure_
    features.py listed with a clean/unclean verdict aggregated across all
    windows structure_feature_research.py has checked (feature_audit_data.py),
    plus the confound-clean-features-into-a-CNN/MLP eating_or_not results
    (train_fusion_structure_aux.py), auto-polling until all 12 runs land."""
    return render_template("26-07.html")


@bp.route("/training-reports")
def training_reports():
    """Hub linking the 4 ML training-session reports (each a static,
    self-contained page). These were originally generated by
    machine_learning/results/generate_session_reports.py, which was retired
    in the ML suite refactor and no longer exists in this repo -- the
    templates under web/templates/session_*.html are the current source of
    truth; there is no live regeneration script to run."""
    return render_template("ml_hub.html")


# Slug -> template. The slugs are URL segments, so they were renamed with the
# /23-07 -> /training-reports prefix; catalog.LEGACY_TRAINING_SLUGS maps the old
# spellings for the redirect.
_SESSION_REPORT_TEMPLATES = {
    "eating":       "session_iseating.html",
    "chewing":      "session_ischewing.html",
    "food-texture": "session_foodtexture.html",
}


@bp.route("/training-reports/<slug>")
def training_report(slug):
    """Static training-session report for this target (originally generated
    by machine_learning/results/generate_session_reports.py, itself retired
    in the ML suite refactor -- web/templates/session_*.html is the current
    source of truth). Per-model live drill-down pages were retired in favor
    of these (same data, one documentation system instead of two)."""
    template = _SESSION_REPORT_TEMPLATES.get(slug)
    if template is None:
        abort(404)
    return render_template(template)



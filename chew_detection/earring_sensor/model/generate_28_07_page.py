"""Regenerates results/page/28-07.html (copy to web_app/templates/ by hand) from results/sweep_28_07_log.jsonl +
sweep_manifest.py. Called after every single variant finishes by
run_28_07_sweep.py, so the live page always reflects exactly what's been
run so far (pending variants shown as pending, not hidden).

Multiple long-running sweep processes (acc-kinematic, ppg-residual, combos,
ad-hoc subagent experiments) all call generate() from their own
already-running Python interpreter, potentially hours after sweep_manifest.py
was last edited on disk -- a plain `import sweep_manifest` only happens once
per process, so without an explicit reload, an older process would keep
regenerating the page from a STALE in-memory manifest (missing new tags/
categories added after that process started), silently clobbering a newer
process's correct output every time both call generate(). importlib.reload
below makes every generate() call re-read both modules from disk, so any
process, however long-lived, always renders from the CURRENT manifest.
"""
from __future__ import annotations

import html
import importlib
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import results_io  # noqa: E402
import sweep_manifest as M  # noqa: E402

# Written inside this package (results/page/), not into the web app, so the
# package never reaches outside its own folder. Copy into web_app/templates by hand.
WEB_TEMPLATES_DIR = os.path.join(THIS_DIR, "results", "page")
OUT_PATH = os.path.join(WEB_TEMPLATES_DIR, "28-07.html")
PLOTS_URL_PREFIX = "/static/28_07_plots"


def _fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "—"


def _row(entry: dict, planned: dict, results: dict) -> str:
    tag = planned["tag"]
    r = results.get(tag)
    label = html.escape(planned.get("label", tag))
    channels = ",".join(planned.get("channels", []))
    if r is None:
        return (f'<tr class="pending"><td>{label}</td><td>{html.escape(channels)}</td>'
                f'<td colspan="4" style="text-align:center;color:var(--text-muted)">pending</td></tr>')
    mae = r.get("mean_rounded_mae")
    mae_ps = r.get("mae_per_sec")
    r2 = r.get("mean_rounded_r2")
    cls = ""
    badge = ""
    if isinstance(mae_ps, (int, float)):
        if mae_ps < M.TARGET_MAE_PER_SEC:
            cls, badge = "best", ' <span class="best-badge">BEATS 0.077 TARGET</span>'
        elif mae_ps < M.REAL_BASELINE_MAE_PER_SEC:
            cls, badge = "best", ' <span class="best-badge">BEATS 0.1533 BASELINE</span>'
    return (f'<tr class="{cls}"><td>{label}{badge}</td><td>{html.escape(channels)}</td>'
            f'<td>{_fmt(mae)}</td><td>{_fmt(mae_ps)}</td><td>{_fmt(r2, 3)}</td>'
            f'<td>{_fmt(r.get("duration_seconds"), 0)}s</td></tr>')


def _section(category: str, planned_list: list[dict], results: dict) -> str:
    label = M.CATEGORY_LABELS.get(category, category)
    # any logged result in this category not in the static planned list (e.g. a
    # subagent-run SOTA experiment appended straight to results_io without a
    # pre-registered sweep_manifest entry) still gets shown, using its OWN
    # logged "label" field as a fallback -- the dynamic "sota" track in
    # particular is expected to grow ad hoc rather than match a fixed manifest.
    planned_tags = {p["tag"] for p in planned_list}
    extra = [{"tag": tag, "label": r.get("label", tag), "channels": r.get("channels", [])}
             for tag, r in results.items() if r.get("category") == category and tag not in planned_tags]
    full_list = planned_list + extra

    done = sum(1 for p in full_list if p["tag"] in results)
    rows = "\n".join(_row(p, p, results) for p in full_list)
    # plot gallery: one thumbnail per unique single-channel variant that has a plot file
    thumbs = []
    seen = set()
    for p in full_list:
        chans = p.get("channels", [])
        if len(chans) == 1 and chans[0] not in seen:
            seen.add(chans[0])
            img_path = os.path.join(THIS_DIR, "results", "plots", f"{chans[0]}.png")
            if os.path.exists(img_path):
                thumbs.append(f'<div class="thumb"><img src="{PLOTS_URL_PREFIX}/{chans[0]}.png" '
                               f'loading="lazy"><div class="thumb-cap">{html.escape(chans[0])}</div></div>')
    gallery = f'<div class="thumb-grid">{"".join(thumbs)}</div>' if thumbs else ""
    return f"""
    <div class="card">
      <h2>{html.escape(label)}</h2>
      <p class="desc">{done}/{len(full_list)} complete.</p>
      <details class="tablewrap" open>
        <summary>Results table</summary>
        <table class="datatable">
          <thead><tr><th>Variant</th><th>Channel(s)</th><th>MAE</th><th>MAE/sec</th><th>R²</th><th>Time</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </details>
      {gallery}
    </div>"""


def generate() -> str:
    importlib.reload(M)
    importlib.reload(results_io)
    results = results_io.load_results()
    acc_variants = M.acc_kinematic_cnn_variants()
    ppg_variants = M.ppg_residual_cnn_variants()
    heur_variants = M.heuristic_channels()
    combo_variants = M.COMBO_PLAN
    sota_variants = M.SOTA_PLAN
    all_planned = acc_variants + ppg_variants + heur_variants + combo_variants + sota_variants
    n_done = sum(1 for p in all_planned if p["tag"] in results)
    n_total = len(all_planned)
    pct = 100.0 * n_done / n_total if n_total else 0.0

    # best-so-far overall
    completed = [r for tag, r in results.items() if isinstance(r.get("mae_per_sec"), (int, float))]
    best = min(completed, key=lambda r: r["mae_per_sec"]) if completed else None

    best_card = ""
    if best:
        vs_baseline = "beats" if best["mae_per_sec"] < M.REAL_BASELINE_MAE_PER_SEC else "does not beat"
        vs_target = "beats" if best["mae_per_sec"] < M.TARGET_MAE_PER_SEC else "does not reach"
        best_card = f"""
    <div class="hero-card">
      <div class="hero-tag"><span class="hero-dot" style="background:var(--series-1)"></span>Best so far ({html.escape(best.get('tag',''))})</div>
      <p class="hero-value">{_fmt(best['mae_per_sec'])}<sup>mae/sec</sup></p>
      <p class="hero-combo">mae={_fmt(best.get('mean_rounded_mae'))}, r²={_fmt(best.get('mean_rounded_r2'),3)} — {vs_baseline} the 0.1533 real baseline, {vs_target} the 0.077 target</p>
    </div>"""

    sections = (
        _section("sota", sota_variants, results)
        + _section("acc_kinematic_cnn", acc_variants, results)
        + _section("ppg_residual_cnn", ppg_variants, results)
        + _section("heuristic", heur_variants, results)
        + _section("combo", combo_variants, results)
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Chew Count — 28-07 Sweep (kinematic CNN, PPG residuals, heuristics)</title>
<link rel="stylesheet" href="/static/session_report.css">
<style>
.progress-bar-outer {{ background: var(--grid); border-radius: 999px; height: 8px; overflow: hidden; margin: 10px 0 4px; }}
.progress-bar-inner {{ background: var(--series-1); height: 100%; border-radius: 999px; transition: width .3s; }}
.progress-label {{ font-size: 12px; color: var(--text-muted); margin: 0 0 20px; }}
table.datatable tbody tr.pending td {{ color: var(--text-muted); font-style: italic; }}
.thumb-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; margin-top: 16px; }}
.thumb img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); display: block; }}
.thumb-cap {{ font-size: 11px; color: var(--text-muted); text-align: center; margin-top: 4px; font-family: monospace; }}
</style>
</head>
<body>
<div class="viz-root">
  <div class="wrap">
    <h1>Chew count — 28-07 sweep: kinematic CNN, PPG residual CNN, peak heuristics, combos</h1>
    <p class="subtitle">Self-attention CNN over derived acc kinematic channels (position/velocity/acceleration/jerk,
      per-axis + combined + magnitude), CNN over PPG IR/green residual1/residual2 (+ magnitude), curve-smoothing +
      peak-counting heuristics on every channel, and combination experiments (heuristic blends, CNN+heuristic blend,
      left/right earring fusion, eating-gate hurdle) — all evaluated as genuine 10-participant leave-one-subject-out.
      This page regenerates after every completed run.</p>
    <div class="progress-bar-outer"><div class="progress-bar-inner" style="width:{pct:.1f}%"></div></div>
    <p class="progress-label">{n_done} / {n_total} variants complete ({pct:.1f}%)</p>

    <div class="card issues">
      <h2>Important: the baseline you may have seen elsewhere (0.7145 mae / 0.0893 mae/sec) is invalid</h2>
      <p class="desc" style="color:var(--text-secondary)">That number comes from a heuristic that gates on
        <code>eating_label</code>, which turns out to be exactly <code>1{{chew_count&gt;0}}</code> — i.e. it leaks the
        regression target's own sign into the evaluation (see CLEAN_LOSO_README.md). It is not a legitimate,
        deployable number. The real best LOSO result prior to this sweep is <b>{M.REAL_BASELINE_MAE_PER_SEC} mae/sec</b>
        (mae={M.REAL_BASELINE_MAE}, r²={M.REAL_BASELINE_R2} — CNN+HistGBM-hurdle blend), which is what every result
        below should be compared against. Target: <b>&lt;{M.TARGET_MAE_PER_SEC} mae/sec</b>. A prior session's
        6000-trial search and 3 rounds of escalation already concluded the gap from 0.153 to 0.077 looks structural
        (between-participant heterogeneity at n=10), not an unexplored corner of feature/model space — this sweep
        tests the genuinely new angle (raw kinematic + residual1 channels as CNN input, systematic peak-counting,
        left/right fusion) that prior work hadn't covered.</p>
    </div>

    <div class="hero-row" style="grid-template-columns:1fr">{best_card or '<div class="hero-card"><p class="hero-label">No results yet</p></div>'}</div>

    {sections}

    <p class="footnote">Plots: a single representative 8-second window (~1 minute into a participant's recording,
      chosen for having ≥3 chews so bursts are visible), red dashed lines mark ground-truth chew-tick timestamps.
      LOSO = 10 held-out participants (P2,P3,P4,P5,P7,P8,P9,P10,P11,P12), both earrings pooled per model unless a
      combo explicitly splits them. MAE/sec is per-fold rounded MAE divided by window_sec=8. Heuristic hyperparameters
      (smoothing window, peak prominence, minimum peak spacing) are grid-searched per-fold using only the 9 training
      participants (subsampled for speed), never the held-out participant — same leak-free contract as the CNN/tabular
      pipelines in this directory.</p>
  </div>
</div>
</body>
</html>"""

    os.makedirs(WEB_TEMPLATES_DIR, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write(html_doc)
    return OUT_PATH


if __name__ == "__main__":
    print("wrote", generate())

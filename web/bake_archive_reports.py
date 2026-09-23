"""Bake the payloads for the reports that preserve results from retired packages.

The 2026-09-22 clean-up reduced the repo to web/, pipeline/, the three model
packages and the data. Every experiment package that was retired (the old
eating_or_not suite, eating_or_not_final's ablations, eating_classify's
separability / search / audit write-ups, chewgram_2dcnn, image_classify,
eating-detection's food CNN, chew_count_v2's leaderboard) was moved into
delete/. This script reads those results ONCE and writes static payloads into
static/report_data/ and static/archive/, so the site keeps every number after
delete/ itself is removed.

Writes:
  static/report_data/eating_final.json      /eating-final
  static/report_data/chew_count_clean.json  /chew-count-loso
  static/report_data/writeups.json          /write-ups  (+ static/archive/figs/)
  static/archive/*.html                     three self-contained legacy reports

Every source path is resolved against the repo root first and delete/ second,
so the bake still runs after the move and fails loudly once delete/ is gone.

Run: python3 web/bake_archive_reports.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DATA = os.path.join(HERE, "static", "report_data")
OUT_ARCHIVE = os.path.join(HERE, "static", "archive")


# ═══════════════════════════════════════════════════════════════════════════
# 1. Locating sources
# ═══════════════════════════════════════════════════════════════════════════

def _repo_root() -> str:
    """Why: this file lived at <repo>/CURR/web before the clean-up and at
    <repo>/web after it; walking up to the directory holding pipeline/ works
    from either.
    Uses: nothing.
    Returns: absolute repo root path (str)."""
    d = HERE
    while d != os.path.dirname(d):
        if os.path.isdir(os.path.join(d, "pipeline")) and os.path.isdir(os.path.join(d, "data")):
            return d
        d = os.path.dirname(d)
    raise SystemExit("[bake-archive] could not find the repo root (no pipeline/ + data/ above)")


REPO = _repo_root()


def src(rel: str) -> str:
    """Why: retired sources sit at their old path until the move and under
    delete/ after it; callers name the old path either way.
    Uses: REPO.
    Returns: absolute path of the first existing candidate (str)."""
    for base in (REPO, os.path.join(REPO, "delete")):
        p = os.path.join(base, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"[bake-archive] missing source: {rel} (looked in repo root and delete/)")


def _log(stage: str, msg: str) -> None:
    print(f"[bake-archive:{stage}] {msg}", flush=True)


def _load(rel: str):
    with open(src(rel)) as f:
        return json.load(f)


def _r(x, n=4):
    return None if x is None else round(float(x), n)


# ═══════════════════════════════════════════════════════════════════════════
# 2. Eating detection -- final model
# ═══════════════════════════════════════════════════════════════════════════

EON = "eating_or_not_final/results"


def _metrics_row(m: dict) -> dict:
    keep = ("accuracy", "balanced_accuracy", "precision", "recall", "f1_macro",
            "roc_auc", "pr_auc", "n", "n_eating", "threshold", "wild")
    return {k: (_r(m[k]) if isinstance(m.get(k), float) else m.get(k)) for k in keep if k in m}


def eating_final() -> dict:
    """Why: the released eating model's scorecard, operating curve, sensor
    split, span sweep, LOFO and ablations, from the result JSONs of
    eating_or_not_final (the package's own reference copies stay in
    eating_detection/reference/).
    Uses: eating_or_not_final/results/*.json.
    Returns: the payload dict for /eating-final."""
    fm = _load(f"{EON}/final_model.json")
    ops = {}
    for name, op in fm["operating_points"].items():
        im, wd = op["in_meal"], op["wild"]
        ops[name] = {
            "target": op["target"], "weight": op["weight"], "threshold": op["threshold"],
            "in_meal": _metrics_row(im), "cm": im["confusion_matrix"],
            "wild_accuracy": _r(wd["accuracy"]), "wild_n": wd["n"], "wild_fp": wd["fp"],
            "false_alarm_min_per_hour": _r(wd["false_alarm_min_per_hour"], 2),
            "per_participant": {p: {"n": v["n"], "f1_macro": _r(v["f1_macro"]),
                                    "accuracy": _r(v["accuracy"]),
                                    "wild": _r(wd["per_participant"].get(p, {}).get("accuracy"))}
                                for p, v in im["per_participant"].items()},
        }
    curve = [{"w": c["weight"], "t": c["threshold"], "f1": _r(c["f1_macro"]), "wild": _r(c["wild"])}
             for c in fm["curve"]]
    rules = _load(f"{EON}/v5_w12_v2b_bil.json")
    fusion = [{"rule": k, **_metrics_row(v["best_in_meal"]), "at_targets": v.get("at_targets")}
              for k, v in rules.items() if isinstance(v, dict) and "best_in_meal" in v]
    lofo = _load(f"{EON}/lofo_w12.json")
    lofo_rows = [{"food": f, **_metrics_row(v)} for f, v in lofo["per_food"].items()]
    abl = _load(f"{EON}/ablation_channels.json")
    side = _load(f"{EON}/ablation_sensor_side.json")
    ear = _load(f"{EON}/ear_wild_w12.json")
    gap = _load(f"{EON}/lofo_wild_gap_decomposition.json")

    def abl_rows(a):
        out = []
        for k, s in a["sets"].items():
            im = s["in_meal"].get("0.57") or next(iter(s["in_meal"].values()))
            wd = s["wild"].get("0.57") or next(iter(s["wild"].values()))
            out.append({"set": k, "n_features": s.get("n_base_features"),
                        "f1_macro": _r(im["f1_macro"]), "accuracy": _r(im["accuracy"]),
                        "wild": _r(wd["accuracy"])})
        return out

    ear_rows = []
    for cond, c in ear["conditions"].items():
        for ev, e in c["evals"].items():
            ear_rows.append({"train": cond, "eval": ev, **_metrics_row(e["best_in_meal"])})
    return {
        "span_s": fm["span_s"], "n_windows": fm["n_windows"], "n_wild_windows": fm["n_wild_windows"],
        "eating_frac": _r(fm["eating_frac"]), "participants": fm["participants"],
        "operating_points": ops, "curve": curve,
        "single_sensor": {k: {kk: _metrics_row(vv) for kk, vv in v.items()}
                          for k, v in fm["single_sensor"].items()},
        "disagreement": {k: _r(v) if isinstance(v, float) else v for k, v in fm["disagreement"].items()},
        "span_sweep_fused": {int(k): _r(v) for k, v in fm["span_sweep_fused"].items()},
        "span_sweep_single": {int(k): _r(v["f1_macro"]) for k, v in fm["span_sweep_in_meal"].items()},
        "fusion_rules": fusion,
        "lofo": {"pooled": _metrics_row(lofo["pooled"]), "per_food": lofo_rows,
                 "weight": lofo["weight"], "threshold": lofo["threshold"]},
        "ablation_channels": {"config": abl["base_config"], "rows": abl_rows(abl)},
        "ablation_sides": {"rows": abl_rows(side)},
        "ear_conditions": ear_rows,
        "lofo_wild_gap": {"decomposition_pp": gap["decomposition_pp"], "finding": gap["finding"]},
        "source": "eating_or_not_final/results/{final_model,v5_w12_v2b_bil,lofo_w12,"
                  "ablation_channels,ablation_sensor_side,ear_wild_w12,lofo_wild_gap_decomposition}.json",
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. Chew counting -- leak-free LOSO leaderboard
# ═══════════════════════════════════════════════════════════════════════════

CC = "chew_counting/reference"


def chew_count_clean() -> dict:
    """Why: chew_count_v2's leak-free LOSO runs, the 28-07 kinematic sweep and
    the 6000-trial mega search, as one leaderboard.
    Uses: chew_counting/reference/*.json(l) (the package's stored outputs).
    Returns: the payload dict for /chew-count-loso."""
    rows = []
    for p in sorted(glob.glob(os.path.join(src(CC), "loso_clean_*.json"))):
        j = json.load(open(p))
        tag = os.path.basename(p)[len("loso_clean_"):-len(".json")]
        rows.append({"run": tag, "model": j.get("model"), "features": j.get("feature_set"),
                     "window_s": j.get("window_sec"), "mae": _r(j["mean_rounded_mae"]),
                     "mae_sd": _r(j.get("std_rounded_mae")), "mae_per_sec": _r(j["mae_per_sec"]),
                     "r2": _r(j.get("mean_rounded_r2")),
                     "per_fold": {f["participant"]: _r(f["metrics_rounded"]["mae"])
                                  for f in j.get("per_fold", []) if "metrics_rounded" in f}})
    sweep = [json.loads(line) for line in open(os.path.join(src(CC), "sweep_28_07_log.jsonl"))]
    sweep_rows = [{"category": s["category"], "label": s["label"], "tag": s["tag"],
                   "mae": _r(s["mean_rounded_mae"]), "mae_per_sec": _r(s["mae_per_sec"]),
                   "r2": _r(s["mean_rounded_r2"])} for s in sweep]
    mega = json.load(open(os.path.join(src(CC), "mega_search_v3_summary_8s.json")))
    best, trace = float("inf"), []
    for line in open(os.path.join(src(CC), "mega_search_v3_log.jsonl")):
        t = json.loads(line)
        m = t.get("proxy_mae")
        if m is not None and m < best:
            best = m
            trace.append({"trial": t["trial"], "best": _r(best)})
    return {"loso": sorted(rows, key=lambda r: r["mae_per_sec"]),
            "sweep_28_07": sorted(sweep_rows, key=lambda r: r["mae_per_sec"]),
            "mega": {"n_trials": mega["n_trials"], "proxy": mega["proxy_participants"],
                     "subsample_frac": mega["subsample_frac"],
                     "hours": _r(mega["duration_seconds"] / 3600, 2),
                     "top": [{k: t[k] for k in ("trial", "feature_set", "n_features", "model",
                                                "strategy", "proxy_mae")} for t in mega["top_20"]],
                     "trace": trace},
            "source": "chew_counting/reference/ (loso_clean_*.json, sweep_28_07_log.jsonl, "
                      "mega_search_v3_{summary_8s.json,log.jsonl})"}


# ═══════════════════════════════════════════════════════════════════════════
# 4. Write-ups archive
# ═══════════════════════════════════════════════════════════════════════════

# (group, old path). Byte-identical duplicates (chewgram_2dcnn vs its
# eating_classify fork) are dropped by content hash, keeping the first listed.
WRITEUPS = [
    ("Eating detection", "eating_or_not_final/README.md"),
    ("Eating detection", "eating_or_not_final/MODEL.md"),
    ("Eating detection", "eating_or_not_final/EVALUATION.md"),
    ("Eating detection", "eating_or_not_final/ABLATION.md"),
    ("Eating detection", "eating_or_not/README.md"),
    ("Eating detection", "eating_or_not/suite/README.md"),
    ("Eating detection", "CURR/eating_or_not/README.md"),
    ("Food classification", "CURR/eating_classify/README.md"),
    # chewgram_2dcnn's copy first: the figures model.md links to live in ITS
    # figs/, and the eating_classify fork is the byte-identical duplicate.
    ("Food classification", "CURR/chewgram_2dcnn/model.md"),
    ("Food classification", "CURR/eating_classify/QUICKSTART.md"),
    ("Food classification", "CURR/eating_classify/AUDIT.md"),
    ("Food classification", "CURR/eating_classify/VERIFICATION.md"),
    ("Food classification", "CURR/eating_classify/SEARCH.md"),
    ("Food classification", "CURR/eating_classify/SCALE_ANALYSIS.md"),
    ("Food classification", "CURR/eating_classify/RESULTS_1308_1608.md"),
    ("Food classification", "CURR/eating_classify/fewshot/README.md"),
    ("Food classification", "CURR/eating_classify/fewshot/RESULTS.md"),
    ("Food classification", "CURR/eating_classify/fewshot/PREMISE.md"),
    ("Food classification", "CURR/eating_classify/separability/README.md"),
    ("Food classification", "CURR/eating_classify/separability/REPORT.md"),
    ("Food classification", "CURR/eating_classify/separability/study/STUDY.md"),
    ("Food classification", "CURR/eating_classify/separability/sweep/SWEEP.md"),
    ("Food classification", "CURR/eating_classify/anvil/SURROGATE.md"),
    ("Food classification", "CURR/chewgram_2dcnn/README.md"),
    ("Food classification", "CURR/chewgram_2dcnn/AUDIT.md"),
    ("Food classification", "CURR/chewgram_2dcnn/figs/README.md"),
    ("Food classification", "CURR/chewgram_2dcnn/results_s9/README.md"),
    ("Food classification", "CURR/image_classify/anvil/README.md"),
    ("Food classification", "eating-detection/README.md"),
    ("Food classification", "eating-detection/DATA_ACCESS.md"),
    ("Chew counting", "CURR/.claude/worktrees/chew-count-residual2-research/machine_learning_/chew_count_v2/CLEAN_LOSO_README.md"),
    ("Chew counting", "CURR/.claude/worktrees/chew-count-residual2-research/machine_learning_/README.md"),
]

# Self-contained HTML reports, copied verbatim: (old path, archive name, title, group).
STANDALONE = [
    ("CURR/eating_classify/fewshot/report.html", "fewshot_report.html",
     "Few-shot calibration battery (1,742 cells)", "Food classification"),
    ("eating_or_not/suite/suite_report.html", "eating_or_not_suite_report.html",
     "eating_or_not suite — 149-configuration architecture search", "Eating detection"),
    ("eating-detection/report/earring_eating_detection_summary.html",
     "food_cnn_user_dependent_summary.html",
     "Food CNN — 83% user-dependent, 14.9% LOSO", "Food classification"),
]

_IMG = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def _copy_figs(md: str, md_path: str) -> str:
    """Why: write-ups reference figures by path relative to themselves; those
    files are retired with the package, so each is copied into
    static/archive/figs/ under a content hash and the link rewritten.
    Uses: OUT_ARCHIVE.
    Returns: the markdown with image links pointing at /static/archive/figs/."""
    def repl(m):
        alt, rel = m.group(1), m.group(2)
        if rel.startswith(("http://", "https://", "/")):
            return m.group(0)
        p = os.path.normpath(os.path.join(os.path.dirname(md_path), rel))
        if not os.path.isfile(p):
            _log("writeups", f"figure missing, link left as-is: {rel} in {md_path}")
            return m.group(0)
        h = hashlib.sha1(open(p, "rb").read()).hexdigest()[:12]
        name = f"{h}{os.path.splitext(p)[1]}"
        os.makedirs(os.path.join(OUT_ARCHIVE, "figs"), exist_ok=True)
        shutil.copyfile(p, os.path.join(OUT_ARCHIVE, "figs", name))
        return f"![{alt}](/static/archive/figs/{name})"
    return _IMG.sub(repl, md)


def writeups() -> dict:
    """Why: every markdown write-up from a retired package, deduplicated, with
    its figures, so the findings survive the deletion of the code.
    Uses: WRITEUPS, STANDALONE.
    Returns: the payload dict for /write-ups."""
    docs, seen = [], set()
    for group, rel in WRITEUPS:
        p = src(rel)
        raw = open(p, encoding="utf-8").read()
        h = hashlib.sha1(raw.encode()).hexdigest()
        if h in seen:
            _log("writeups", f"duplicate skipped: {rel}")
            continue
        seen.add(h)
        title = next((ln.lstrip("# ").strip() for ln in raw.splitlines() if ln.startswith("#")),
                     os.path.basename(rel))
        short = rel.replace("CURR/.claude/worktrees/chew-count-residual2-research/", "")
        docs.append({"id": re.sub(r"[^a-z0-9]+", "-", short.lower()).strip("-"),
                     "group": group, "path": short, "title": title,
                     "markdown": _copy_figs(raw, p)})
    os.makedirs(OUT_ARCHIVE, exist_ok=True)
    pages = []
    for rel, name, title, group in STANDALONE:
        shutil.copyfile(src(rel), os.path.join(OUT_ARCHIVE, name))
        pages.append({"href": f"/static/archive/{name}", "title": title, "group": group,
                      "path": rel})
    return {"docs": docs, "standalone": pages}


# ═══════════════════════════════════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════════════════════════════════

def _write(name: str, payload: dict) -> None:
    os.makedirs(OUT_DATA, exist_ok=True)
    path = os.path.join(OUT_DATA, name)
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    _log("write", f"{name}: {os.path.getsize(path):,} bytes")


def main() -> None:
    _log("main", f"repo root {REPO}")
    _write("eating_final.json", eating_final())
    _write("chew_count_clean.json", chew_count_clean())
    _write("writeups.json", writeups())


if __name__ == "__main__":
    main()

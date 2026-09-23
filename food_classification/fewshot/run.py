"""The battery driver: every (protocol, k, gap, pick, control, method) cell.

Resumable. One JSON line per cell into `fewshot/results/battery.jsonl`, keyed by
the cell's own identity, so a re-run costs only the cells that are missing.

WHAT IS POOLED AND WHAT IS NOT. Every cell sums the confusion matrices of its
episodes and scores ONCE -- the pooled number. A per-episode mean of macro-F1
over six classes on a handful of recordings is a much smaller and much noisier
statistic than the pooled one (0.15 against 0.43 for the same fold set on this
data), and mixing the two is the easiest way in this project to invent an
effect. Per-episode chew accuracies are stored alongside so a paired test
against `base` on the SAME episodes is possible without re-running anything.

    python3 fewshot/run.py --config S
    python3 fewshot/run.py --config S --protocols whole     # the clean one only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import controls as CTL          # noqa: E402
import episodes as EP           # noqa: E402
import methods as MM            # noqa: E402
import scoring as SC            # noqa: E402
import store as ST              # noqa: E402

RESULTS = os.environ.get("FEWSHOT_RESULTS", os.path.join(_HERE, "results"))
LEDGER = os.path.join(RESULTS, "battery.jsonl")

K_GRID = [1, 2, 5, 10, 20, 50]
GAP_SAME = [0.0, 60.0, 300.0]
GAP_LATE = [60.0, 300.0]
#: the k at which the label-free methods are also run inside a labelled
#: protocol -- they ignore the support, so every other k would re-score a query
#: set that differs only in which handful of rows was removed.
K_UNLABELLED = 10


def grid(protocols: list[str]):
    for p in protocols:
        if p == "whole":
            yield p, 0, 0.0, "none"
        elif p == "same_rec":
            for k in K_GRID:
                for g in GAP_SAME:
                    for pick in ("first", "random"):
                        yield p, k, g, pick
        elif p == "cross_ear":
            for k in K_GRID:
                for pick in ("first", "random"):
                    yield p, k, 0.0, pick
        elif p == "cross_ear_late":
            for k in K_GRID:
                for g in GAP_LATE:
                    yield p, k, g, "first"


def methods_for(protocol: str, k: int, control: str) -> list[str]:
    if protocol == "whole":
        m = ["base"] + MM.UNLABELLED
    else:
        m = ["base"] + MM.LABELLED + (MM.UNLABELLED if k == K_UNLABELLED else [])
    return [x for x in m if not CTL.skip(control, x)]


def cell_key(**kw) -> str:
    return hashlib.blake2b(json.dumps(kw, sort_keys=True).encode(), digest_size=8).hexdigest()


def done_keys() -> set[str]:
    if not os.path.isfile(LEDGER):
        return set()
    out = set()
    with open(LEDGER) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.add(json.loads(line)["cell"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return out


def run_cell(folds, protocol, k, gap, pick, control, method, seed=0):
    rng = np.random.default_rng(seed)
    cms = [np.zeros((6, 6), np.int64) for _ in range(3)]
    per_ep, n_sup, n_qry = [], 0, 0
    for p in sorted(folds):
        f = folds[p]
        for ep in EP.build(f, protocol, k, gap, pick, seed=seed):
            emb, src_emb, src_y, sup_y, head = CTL.apply(control, f, ep, rng)
            ctx = MM.Ctx(sup_emb=emb[ep.sup], sup_y=sup_y,
                         sup_logits=f.logits[ep.sup],
                         qry_emb=emb[ep.qry], qry_logits=f.logits[ep.qry],
                         src_emb=src_emb, src_y=src_y, head=head)
            lg = MM.REGISTRY[method](ctx)
            c = SC.episode_cms(lg, f.y[ep.qry], f.block_id[ep.qry],
                               f.recording[ep.qry], 6)
            for i in range(3):
                cms[i] += c[i]
            per_ep.append({"tag": ep.tag,
                           "acc": float((lg.argmax(1) == f.y[ep.qry]).mean()),
                           "n": int(len(ep.qry))})
            n_sup += len(ep.sup); n_qry += len(ep.qry)
    if not per_ep:
        return None
    out = {"protocol": protocol, "k": k, "gap_s": gap, "pick": pick,
           "control": control, "method": method, "n_episodes": len(per_ep),
           "n_support": n_sup, "n_query": n_qry, "per_episode": per_ep}
    for name, cm in zip(("chew", "block", "recording"), cms):
        f1, acc = SC.f1_acc(cm)
        out[name] = {"macro_f1": round(f1, 4), "acc": round(acc, 4),
                     "n": int(cm.sum()), "cm": cm.tolist()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="S")
    ap.add_argument("--protocols", nargs="+", default=list(EP.PROTOCOLS))
    ap.add_argument("--controls", nargs="+", default=list(CTL.CONTROLS))
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    folds = ST.load_config(a.config)
    if not folds:
        raise SystemExit(f"no dumped folds for config {a.config} -- run fewshot/substrate.sh")
    print(f"[fewshot] config {a.config}: {len(folds)} folds "
          f"({', '.join(sorted(folds))})", flush=True)
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    seen = done_keys()
    n_new = 0
    for protocol, k, gap, pick in grid(a.protocols):
        for control in a.controls:
            for method in methods_for(protocol, k, control):
                if a.methods and method not in a.methods:
                    continue
                key = cell_key(config=a.config, protocol=protocol, k=k, gap=gap,
                               pick=pick, control=control, method=method,
                               seed=a.seed, folds=sorted(folds))
                if key in seen:
                    continue
                t = time.time()
                row = run_cell(folds, protocol, k, gap, pick, control, method, a.seed)
                if row is None:
                    print(f"[fewshot] no episodes: {protocol} k={k} gap={gap} {pick}", flush=True)
                    continue
                row.update({"cell": key, "config": a.config, "seed": a.seed,
                            "seconds": round(time.time() - t, 2)})
                with open(LEDGER, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                seen.add(key); n_new += 1
                print(f"[fewshot] {protocol:15s} k={k:<3d} gap={gap:<5g} {pick:<6s} "
                      f"{control:<8s} {method:<15s} block_f1={row['block']['macro_f1']:.4f} "
                      f"chew_f1={row['chew']['macro_f1']:.4f} ({row['seconds']:.1f}s)", flush=True)
    print(f"[fewshot] {n_new} new cells", flush=True)


if __name__ == "__main__":
    main()

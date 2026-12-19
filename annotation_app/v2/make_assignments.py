"""Randomly assign sessions to reviewers, with a blind overlap set for measuring agreement.

    ../../.venv/bin/python make_assignments.py [--reviewers FY SP] [--overlap 0.2] [--seed N] [--force]

Writes annotations/assignments.json (refuses to overwrite without --force):
  * overlap: round(overlap x n) sessions reviewed by every reviewer, spread over participants
    (1 per participant first, then extra ones from other participants) and over foods;
  * the rest split between the reviewers per participant as evenly as possible, then pairs of sessions
    of the same participant are swapped while that brings the reviewers' total flag counts closer;
  * each reviewer's queue is shuffled with its own seed, so shared and own sessions are interleaved.
The reviewer app only ever shows a reviewer their own list; `overlap` is read only by compare.py.
"""
import argparse, json, os, secrets, time
from collections import Counter, defaultdict

import numpy as np

import core

OUT = os.path.join(core.HERE, "annotations", "assignments.json")


def flag_counts():
    out = {}
    for sid in core.sessions():
        d = core.session_data(sid)
        out[sid] = len(core.compute_flags(d["keys"], d["chews"], d["bouts"], d["span"])[1])
    return out


def assign(reviewers, overlap_frac, seed):
    rng = np.random.default_rng(seed)
    sids = list(core.sessions())
    flags = flag_counts()
    by_p = defaultdict(list)
    for s in sids:
        by_p[s.split("_")[0]].append(s)
    parts = sorted(by_p, key=lambda p: int(p[1:]))
    n_over = int(round(overlap_frac * len(sids)))

    # overlap: one per participant (random participant order), then extras from other participants;
    # within a participant pick the food used least so far (ties at random)
    food_n = Counter()
    order = list(rng.permutation(parts))
    picks = []
    while len(picks) < n_over:
        for p in order:
            if len(picks) >= n_over:
                break
            cand = [s for s in by_p[p] if s not in picks]
            if not cand:
                continue
            low = min(food_n[s.split("_")[1]] for s in cand)
            cand = [s for s in cand if food_n[s.split("_")[1]] == low]
            s = cand[rng.integers(len(cand))]
            picks.append(s); food_n[s.split("_")[1]] += 1
        order = list(rng.permutation(parts))
    overlap = sorted(picks, key=lambda s: (int(s.split("_")[0][1:]), s))

    # unique split, per participant; odd leftovers alternate between reviewers in random order
    own = {r: [] for r in reviewers}
    odd_turn = list(rng.permutation(reviewers))
    k = 0
    for p in parts:
        rest = [s for s in by_p[p] if s not in overlap]
        rest = list(rng.permutation(rest))
        for i, s in enumerate(rest[: len(rest) - len(rest) % len(reviewers)]):
            own[reviewers[i % len(reviewers)]].append(s)
        for s in rest[len(rest) - len(rest) % len(reviewers):]:
            own[odd_turn[k % len(odd_turn)]].append(s); k += 1

    # balance flags with same-participant swaps (2 reviewers)
    if len(reviewers) == 2 and all(own[r] for r in reviewers):
        a, b = reviewers
        gap = lambda: sum(flags[s] for s in own[a]) - sum(flags[s] for s in own[b])
        for _ in range(5000):
            i, j = rng.integers(len(own[a])), rng.integers(len(own[b]))
            sa, sb = own[a][i], own[b][j]
            if sa.split("_")[0] != sb.split("_")[0]:
                continue
            g0 = gap(); g1 = g0 - 2 * (flags[sa] - flags[sb])
            if abs(g1) < abs(g0):
                own[a][i], own[b][j] = sb, sa

    queues = {}
    for n, r in enumerate(reviewers):
        q = own[r] + overlap
        queues[r] = [str(s) for s in np.random.default_rng(seed + 1 + n).permutation(q)]
    return dict(seed=int(seed), created=time.strftime("%Y-%m-%dT%H:%M:%S"), overlap_frac=overlap_frac,
                reviewers=queues, overlap=[str(s) for s in overlap],
                note="Blind: the reviewer app shows each reviewer only their own queue. 'overlap' is for compare.py only."), flags


def report(a, flags):
    ov = set(a["overlap"])
    print(f"seed {a['seed']}  overlap {len(ov)} sessions: {', '.join(a['overlap'])}")
    for r, q in a["reviewers"].items():
        print(f"{r}: {len(q)} sessions ({sum(s not in ov for s in q)} own + {sum(s in ov for s in q)} shared), "
              f"{sum(flags[s] for s in q)} flags ({sum(flags[s] for s in q if s not in ov)} on own sessions)")
    parts = sorted({s.split('_')[0] for s in flags}, key=lambda p: int(p[1:]))
    print("participant  " + "  ".join(f"{r}-own" for r in a["reviewers"]) + "  shared")
    for p in parts:
        row = [sum(1 for s in q if s.split("_")[0] == p and s not in ov) for q in a["reviewers"].values()]
        print(f"{p:<12} " + "  ".join(f"{n:>6}" for n in row) + f"  {sum(1 for s in ov if s.split('_')[0] == p):>6}")
    print("shared foods:", dict(Counter(s.split("_")[1] for s in ov)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewers", nargs="+", default=["FY", "SP"])
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--show", action="store_true", help="print the existing assignment and exit")
    args = ap.parse_args()
    if not 0 <= args.overlap <= 1:
        ap.error("--overlap must be between 0 and 1")
    if len(set(r.upper() for r in args.reviewers)) != len(args.reviewers) or len(args.reviewers) < 1:
        ap.error("--reviewers must be distinct initials")
    if args.show:
        a = json.load(open(OUT)); report(a, flag_counts()); raise SystemExit
    if os.path.exists(OUT) and not args.force:
        raise SystemExit(f"{OUT} exists; use --force to replace it (reviewers' work is not affected)")
    revs = [r.upper() for r in args.reviewers]
    seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
    a, flags = assign(revs, args.overlap, seed)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(a, f, indent=1)
    os.replace(tmp, OUT)
    report(a, flags)
    print("written", os.path.relpath(OUT, core.ROOT))

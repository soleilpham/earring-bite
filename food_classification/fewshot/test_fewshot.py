"""Checks that the offline battery reads the substrate correctly.

These are not unit tests of arithmetic; they are the assertions that would fail
if the battery were quietly scoring the wrong rows, the wrong labels or the
wrong pooling -- the failures that produce a plausible table rather than an
error.

    fewshot/../../.venv/bin/python fewshot/test_fewshot.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import episodes as EP       # noqa: E402
import methods as MM        # noqa: E402
import scoring as SC        # noqa: E402
import store as ST          # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def main():
    folds = ST.load_config("S")
    if not folds:
        raise SystemExit("no dumped folds yet -- run fewshot/substrate.sh first")
    p = sorted(folds)[0]
    f = folds[p]
    print(f"[test] fold {p}: {f.n} chews, {len(np.unique(f.recording))} recordings, "
          f"emb {f.emb.shape}, source {f.src_emb.shape}")

    # 1. the numpy head reproduces the torch head that wrote the logits
    lg = f.head(f.emb)
    err = float(np.abs(lg - f.logits).max())
    check("head(emb) == dumped logits", err < 2e-3, f"max abs err {err:.2e}")
    check("argmax agrees", float((lg.argmax(1) == f.logits.argmax(1)).mean()) > 0.999)

    # 2. mean pooling agrees with data2's single implementation
    import data2 as D
    u1, l1 = SC.pool(f.logits[:500], f.block_id[:500])
    u2, l2 = D.pool_logits(f.logits[:500], f.block_id[:500], "mean")
    check("pool == data2.pool_logits(mean)",
          np.array_equal(u1, u2) and np.allclose(l1, l2))

    # 3. one recording per (food, ear): the bijection the protocol design rests on
    ok = True
    for ear in ("L", "R"):
        recs = f.rec_ids(ear)
        foods = [int(f.y[f.recording == r][0]) for r in recs]
        ok &= len(set(foods)) == len(foods) == 6
    check("food <-> recording is a bijection within an ear", ok)

    # 4. episodes: disjoint, complete, and the gap is honoured
    for proto, gap in (("same_rec", 60.0), ("cross_ear", 0.0), ("cross_ear_late", 60.0)):
        eps = EP.build(f, proto, k=5, gap_s=gap)
        if not eps:
            check(f"{proto}: episodes built", False)
            continue
        e = eps[0]
        disjoint = not set(e.sup.tolist()) & set(e.qry.tolist())
        classes = len(np.unique(f.y[e.qry])) == 6 and len(np.unique(f.y[e.sup])) == 6
        ears = set(f.device[e.sup]) == {e.sup_ear} and set(f.device[e.qry]) == {e.qry_ear}
        check(f"{proto}: support/query disjoint, 6 classes both sides, ears correct",
              disjoint and classes and ears,
              f"{len(eps)} eps, |sup|={len(e.sup)} |qry|={len(e.qry)}")
        if gap:
            worst = min(f.t0[e.qry][f.y[e.qry] == c].min() - f.t0[e.sup][f.y[e.sup] == c].max()
                        for c in range(6))
            check(f"{proto}: every query chew >= gap after its support",
                  worst >= gap * 1000 - 1, f"tightest {worst/1000:.0f}s")

    # 5. the invariance that makes a shuffled-food control empty (episodes.py)
    e = EP.build(f, "cross_ear", k=5)[0]
    ctx = MM.Ctx(f.emb[e.sup], f.y[e.sup], f.logits[e.sup], f.emb[e.qry],
                 f.logits[e.qry], f.src_emb, f.src_y, f.head)
    perm = np.array([3, 5, 0, 2, 4, 1])
    ctx2 = MM.Ctx(f.emb[e.sup], perm[f.y[e.sup]], f.logits[e.sup], f.emb[e.qry],
                  f.logits[e.qry], f.src_emb, f.src_y, f.head)
    a1 = (MM.m_proto_l2(ctx).argmax(1) == f.y[e.qry]).mean()
    a2 = (MM.m_proto_l2(ctx2).argmax(1) == perm[f.y[e.qry]]).mean()
    check("relabelling food leaves a support-fitted method exactly invariant",
          abs(a1 - a2) < 1e-12, f"{a1:.4f} vs {a2:.4f}")

    # 6. every registered method runs and returns the right shape
    for name, fn in MM.REGISTRY.items():
        try:
            out = fn(ctx)
            shape_ok = out.shape == (len(e.qry), 6) and np.isfinite(out).all()
            check(f"method {name}", bool(shape_ok), str(out.shape))
        except Exception as exc:                              # noqa: BLE001
            check(f"method {name}", False, f"{type(exc).__name__}: {exc}")

    print(f"\n{len(FAIL)} failure(s)" + (": " + ", ".join(FAIL) if FAIL else ""))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

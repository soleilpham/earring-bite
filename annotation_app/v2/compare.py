"""Compare two reviewers on the blind overlap sessions (after review; reviewers never see this).

    ../../.venv/bin/python compare.py [FY SP]          (default: the reviewers in assignments.json)
    web: http://127.0.0.1:8770/compare                 (not linked from the reviewer app)

On every overlap session (annotations/assignments.json `overlap`) where both reviewers have a file:
  * flag decisions: % agreement and Cohen's kappa over accept / snap-move / delete / add, on the flags
    both decided, plus the confusion table;
  * corrected chews A vs B: greedy one-to-one match within ±0.10 s (and ±0.05 s): precision (of A,
    with B as reference), recall, F1, median |time difference| of the ±0.10 s matches, count difference;
  * unsure chews: how many each marked, how many both marked (same chew within ±0.10 s), and the
    ±0.10 s chew F1 again with every chew either reviewer marked unsure left out;
  * each reviewer vs the original predictions (moved / deleted / added; F1 at ±0.05 s) and vs the key
    presses (F1, median lag key − chew, SD), next to the original predictions vs key presses.
"""
import json, os, sys
from collections import Counter

import numpy as np

import core

ANN = os.path.join(core.HERE, "annotations")
CATS = ["accept", "snap/move", "delete", "add"]


def _settings():
    st = dict(core.DEFAULTS)
    try:
        st.update({k: float(v) for k, v in json.load(open(os.path.join(ANN, "_settings.json"))).items() if k in st})
    except (OSError, ValueError, AttributeError):
        pass
    return st


def _load(sid, who):
    try:
        a = json.load(open(os.path.join(ANN, sid, f"{who}.json")))
    except (OSError, ValueError):
        return None
    return a if isinstance(a, dict) and a.get("format") == "v2-chews" and isinstance(a.get("chews"), list) else None


def kappa(pairs):
    """Cohen's kappa of a list of (label_a, label_b)."""
    n = len(pairs)
    if not n:
        return None
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def band(k):
    if k is None:
        return "no shared decisions yet"
    return "poor" if k < 0.4 else "moderate" if k < 0.6 else "good" if k < 0.8 else "excellent"


def chew_agreement(ta, tb, tol):
    m = core.match_pairs(ta, tb, tol)
    n = len(m)
    dt = [abs(ta[i] - tb[j]) for i, j in m]
    return dict(matched=n, precision=round(n / len(ta), 4) if len(ta) else 0.0, recall=round(n / len(tb), 4) if len(tb) else 0.0,
                f1=round(2 * n / (len(ta) + len(tb)), 4) if len(ta) + len(tb) else 1.0,
                median_dt_ms=round(float(np.median(dt)) * 1000, 1) if dt else None), dt


def vs_original(ann, orig):
    ids = {c["id"]: c["t"] for c in ann["chews"]}
    moved = sum(1 for i, t in enumerate(orig) if f"o{i}" in ids and abs(ids[f"o{i}"] - t) >= 0.001)
    deleted = sum(1 for i in range(len(orig)) if f"o{i}" not in ids)
    added = sum(1 for k in ids if not str(k).startswith("o"))
    t = np.sort(np.array(list(ids.values()), float))
    m = len(core.match_pairs(t, orig, 0.05))
    return dict(moved=moved, deleted=deleted, added=added, n=len(t),
                f1_vs_original=round(2 * m / (len(t) + len(orig)), 4) if len(t) + len(orig) else 1.0)


def compare(a, b, sessions=None):
    a, b = a.upper(), b.upper()
    try:
        asg = json.load(open(os.path.join(ANN, "assignments.json")))
    except (OSError, ValueError):
        asg = {}
    if sessions is None:
        sessions = asg.get("overlap") or [s for s in core.sessions()
                                          if os.path.exists(os.path.join(ANN, s, f"{a}.json")) and os.path.exists(os.path.join(ANN, s, f"{b}.json"))]
    st = _settings()
    rows, pairs_all, dts, tot, status = [], [], [], Counter(), Counter()
    for sid in sessions:
        if sid not in core.sessions():
            continue
        d = core.session_data(sid)
        _, items = core.compute_flags(d["keys"], d["chews"], d["bouts"], d["span"], k=st["k"], floor_ms=st["floor_ms"])
        fa, fb = _load(sid, a), _load(sid, b)
        done = lambda f: f is not None and all(core.item_done(it, f.get("decisions", {})) for it in items)
        status[["none", "one", "both"][done(fa) + done(fb)]] += 1
        orig = d["chews"]
        row = dict(sid=sid, n_flags=len(items), started={a: fa is not None, b: fb is not None},
                   completed={a: done(fa), b: done(fb)}, original_vs_keys=core.agreement(d["keys"], orig, d["span"])[0])
        if fa is None or fb is None:
            rows.append(row); continue
        oa, ob = core.outcomes(items, fa.get("decisions", {})), core.outcomes(items, fb.get("decisions", {}))
        pairs = [(oa[u], ob[u]) for u in oa if u in ob]
        pairs_all += pairs
        k = kappa(pairs)
        row["decisions"] = dict(n_both=len(pairs), agree_pct=round(100 * sum(x == y for x, y in pairs) / len(pairs), 1) if pairs else None,
                                kappa=None if k is None else round(k, 3))
        ta = np.sort(np.array([c["t"] for c in fa["chews"]], float))
        tb = np.sort(np.array([c["t"] for c in fb["chews"]], float))
        c10, dt = chew_agreement(ta, tb, 0.10)
        c05, _ = chew_agreement(ta, tb, 0.05)
        dts += dt
        # unsure chews: overlap of the two sets, and agreement with them left out
        ua = np.sort(np.array([c["t"] for c in fa["chews"] if c.get("unsure")], float))
        ub = np.sort(np.array([c["t"] for c in fb["chews"] if c.get("unsure")], float))
        both_u = len(core.match_pairs(ua, ub, 0.10))
        allu = np.sort(np.concatenate([ua, ub]))
        near = lambda t: len(allu) > 0 and np.min(np.abs(allu - t)) <= 0.10
        sa = np.array([t for t in ta if not near(t)], float); sb = np.array([t for t in tb if not near(t)], float)
        c10s, _ = chew_agreement(sa, sb, 0.10)
        row["unsure"] = dict(n={a: len(ua), b: len(ub)}, both=both_u, f1_100ms_sure_only=c10s["f1"],
                             flags={a: len(fa.get("flag_notes") or {}), b: len(fb.get("flag_notes") or {}),
                                    "both": len(set(fa.get("flag_notes") or {}) & set(fb.get("flag_notes") or {}))})
        tot.update(ua=len(ua), ub=len(ub), uboth=both_u, sm10=c10s["matched"], sna=len(sa), snb=len(sb))
        row["chews"] = dict(n={a: len(ta), b: len(tb)}, count_diff=int(len(ta) - len(tb)), tol_100ms=c10, tol_50ms=c05)
        tot.update(m10=c10["matched"], m05=c05["matched"], na=len(ta), nb=len(tb))
        row["vs_original"] = {a: vs_original(fa, orig), b: vs_original(fb, orig)}
        row["vs_keys"] = {a: core.agreement(d["keys"], ta, d["span"])[0], b: core.agreement(d["keys"], tb, d["span"])[0]}
        rows.append(row)
    k = kappa(pairs_all)
    conf = {x: {y: sum(1 for p in pairs_all if p == (x, y)) for y in CATS} for x in CATS}
    na, nb = tot["na"], tot["nb"]
    f1_10 = 2 * tot["m10"] / (na + nb) if na + nb else None
    overall = dict(
        n_sessions=len(rows), n_compared=sum("chews" in r for r in rows),
        status=dict(both=status["both"], one=status["one"], none=status["none"]),
        decisions=dict(n_both=len(pairs_all), agree_pct=round(100 * sum(x == y for x, y in pairs_all) / len(pairs_all), 1) if pairs_all else None,
                       kappa=None if k is None else round(k, 3), band=band(k), confusion=conf, categories=CATS),
        chews=dict(f1_100ms=None if f1_10 is None else round(f1_10, 4),
                   f1_50ms=round(2 * tot["m05"] / (na + nb), 4) if na + nb else None,
                   precision_100ms=round(tot["m10"] / na, 4) if na else None, recall_100ms=round(tot["m10"] / nb, 4) if nb else None,
                   median_dt_ms=round(float(np.median(dts)) * 1000, 1) if dts else None, n={a: na, b: nb}),
        unsure=dict(n={a: tot["ua"], b: tot["ub"]}, both=tot["uboth"],
                    same_pct=round(100 * tot["uboth"] / (tot["ua"] + tot["ub"] - tot["uboth"]), 1) if tot["ua"] + tot["ub"] else None,
                    f1_100ms_including=None if f1_10 is None else round(f1_10, 4),
                    f1_100ms_excluding=round(2 * tot["sm10"] / (tot["sna"] + tot["snb"]), 4) if tot["sna"] + tot["snb"] else None))
    if not overall["n_compared"]:
        overall["verdict"] = "Nothing to compare yet: no overlap session has files from both reviewers."
    elif k is None:
        overall["verdict"] = f"Corrected chews: F1 {f1_10:.2f} at ±0.10 s on {overall['n_compared']} sessions; no flag decided by both yet."
    else:
        overall["verdict"] = (f"Decisions: {band(k)} agreement (kappa {k:.2f}, {overall['decisions']['agree_pct']}% identical on "
                              f"{len(pairs_all)} flags). Corrected chews: F1 {f1_10:.2f} at ±0.10 s, median difference "
                              f"{overall['chews']['median_dt_ms']} ms, on {overall['n_compared']} sessions.")
    return dict(a=a, b=b, sessions=rows, overall=overall)


if __name__ == "__main__":
    args = [x.upper() for x in sys.argv[1:]]
    if len(args) < 2:
        try:
            args = list(json.load(open(os.path.join(ANN, "assignments.json")))["reviewers"])[:2]
        except (OSError, ValueError, KeyError):
            raise SystemExit("usage: compare.py A B   (or create annotations/assignments.json)")
    r = compare(*args[:2])
    a, b, o = r["a"], r["b"], r["overall"]
    print(f"{a} vs {b}: overlap sessions completed by both {o['status']['both']}, one {o['status']['one']}, none {o['status']['none']}")
    print(f"{'session':14}{'flags':>6}{'both':>6}{'agree%':>8}{'kappa':>7}{'F1±.10':>8}{'F1±.05':>8}{'|dt|ms':>8}{'Δn':>5}"
          f"{'F1key '+a:>10}{'F1key '+b:>10}{'F1key orig':>11}")
    for s in r["sessions"]:
        if "chews" not in s:
            print(f"{s['sid']:14}{s['n_flags']:>6}   (files: {a} {'yes' if s['started'][a] else 'no'}, {b} {'yes' if s['started'][b] else 'no'})")
            continue
        dd, c = s["decisions"], s["chews"]
        print(f"{s['sid']:14}{s['n_flags']:>6}{dd['n_both']:>6}{str(dd['agree_pct']):>8}{str(dd['kappa']):>7}"
              f"{c['tol_100ms']['f1']:>8.3f}{c['tol_50ms']['f1']:>8.3f}{str(c['tol_100ms']['median_dt_ms']):>8}{c['count_diff']:>5}"
              f"{s['vs_keys'][a]['f1']:>10.3f}{s['vs_keys'][b]['f1']:>10.3f}{s['original_vs_keys']['f1']:>11.3f}")
    print(f"confusion (rows {a} / columns {b}):")
    print(" " * 11 + "".join(f"{c:>11}" for c in CATS))
    for x in CATS:
        print(f"{x:>11}" + "".join(f"{o['decisions']['confusion'][x][y]:>11}" for y in CATS))
    u = o["unsure"]
    print(f"unsure chews: {a} {u['n'][a]}, {b} {u['n'][b]}, same chew marked by both {u['both']}"
          f"{'' if u['same_pct'] is None else f' ({u["same_pct"]}% of the union)'}; chew F1 ±0.10 s including unsure "
          f"{u['f1_100ms_including']}, excluding {u['f1_100ms_excluding']}")
    print(o["verdict"])

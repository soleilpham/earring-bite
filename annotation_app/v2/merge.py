"""Combine several annotators' corrected chews for a session — on request only, never automatic.

    ../../.venv/bin/python merge.py <sid> [<sid> ...]     (or --all)

Reads annotations/<sid>/<INITIALS>.json (each annotator's own file; nothing is changed there) and
writes annotations/merged/<sid>.json:
  chews      merged chew list (video time): a change is applied only where EVERY annotator agrees;
             where they disagree the original prediction is kept (or a new chew left out) and the
             case is listed under `conflicts` for a person to settle.
  agreed     the changes everyone made the same way (moved / deleted / added).
  conflicts  per chew: what each annotator did.
  flags      per original flag: each annotator's decision and whether they agree.
Rules: an original chew is `kept` (time unchanged within 1 ms), `moved` (new time) or `deleted`;
moves agree when all new times are within 40 ms (their mean is used). Added chews are grouped
across annotators within 50 ms; a group agrees only when every annotator added one there.
A chew (or flag) that ANY annotator marked unsure goes to `conflicts` (with everyone's notes under
`unsure`) and is not applied: the prediction is kept / the added chew left out until a person decides.
"""
import argparse, glob, json, os, re, time

import numpy as np

import core

ANN = os.path.join(core.HERE, "annotations")
MERGED = os.path.join(ANN, "merged")
WHO_RE = re.compile(r"^[A-Z]{2,4}$")
MOVE_TOL, ADD_TOL, SAME_TOL = 0.04, 0.05, 0.001


def merged_path(sid):
    return os.path.join(MERGED, f"{sid}.json")


def _load(sid):
    out = {}
    for p in sorted(glob.glob(os.path.join(ANN, sid, "*.json"))):
        w = os.path.basename(p)[:-5]
        if not WHO_RE.fullmatch(w):
            continue
        try:
            a = json.load(open(p))
        except (ValueError, OSError):
            continue
        if isinstance(a, dict) and a.get("format") == "v2-chews" and isinstance(a.get("chews"), list):
            out[w] = a
    return out


def merge(sid, write=False):
    orig = core.session_data(sid)["chews"]
    anns = _load(sid)
    who = sorted(anns)
    agreed, conflicts, chews = [], [], []
    # original chews
    for i, t0 in enumerate(orig):
        cid = f"o{i}"
        st = {}
        for w in who:
            c = next((c for c in anns[w]["chews"] if c["id"] == cid), None)
            st[w] = ("deleted", None) if c is None else ("kept", t0) if abs(c["t"] - t0) < SAME_TOL else ("moved", c["t"])
        kinds = {v[0] for v in st.values()}
        un = {w: c.get("note", "") for w in who for c in anns[w]["chews"] if c["id"] == cid and c.get("unsure")}
        if un:
            chews.append(dict(id=cid, t=float(t0)))
            conflicts.append(dict(id=cid, t=float(t0), unsure=un,
                                  what={w: (v[0] if v[0] != "moved" else f"moved to {v[1]:.3f}") for w, v in st.items()}))
            continue
        if not who or kinds == {"kept"}:
            chews.append(dict(id=cid, t=float(t0))); continue
        if len(kinds) == 1 and "deleted" in kinds:
            agreed.append(dict(id=cid, t=float(t0), action="deleted", by=who)); continue
        if len(kinds) == 1 and "moved" in kinds:
            ts = [v[1] for v in st.values()]
            if max(ts) - min(ts) <= MOVE_TOL:
                t = float(np.mean(ts)); chews.append(dict(id=cid, t=t))
                agreed.append(dict(id=cid, t=float(t0), action="moved", to=t, by=who)); continue
        chews.append(dict(id=cid, t=float(t0)))          # disagreement: keep the prediction, list it
        conflicts.append(dict(id=cid, t=float(t0), what={w: (v[0] if v[0] != "moved" else f"moved to {v[1]:.3f}") for w, v in st.items()}))
    # added chews (ids not starting with "o"), grouped across annotators
    adds = sorted(((c["t"], w, c.get("note", "") if c.get("unsure") else None)
                   for w in who for c in anns[w]["chews"] if not str(c["id"]).startswith("o")), key=lambda x: (x[0], x[1]))
    groups = []
    for t, w, n in adds:
        if groups and t - groups[-1][0][0] <= ADD_TOL and w not in {x[1] for x in groups[-1]}:
            groups[-1].append((t, w, n))
        else:
            groups.append([(t, w, n)])
    for g in groups:
        ws = sorted({x[1] for x in g}); t = float(np.mean([x[0] for x in g]))
        un = {x[1]: x[2] for x in g if x[2] is not None}
        if un:
            conflicts.append(dict(t=t, unsure=un, what={w: ("added" if w in ws else "no chew") for w in who}))
        elif ws == who:
            chews.append(dict(id=f"m{len(chews)}", t=t)); agreed.append(dict(t=t, action="added", by=who))
        else:
            conflicts.append(dict(t=t, what={w: ("added" if w in ws else "no chew") for w in who}))
    chews.sort(key=lambda c: c["t"])
    # flag decisions
    st = dict(core.DEFAULTS)
    try:
        st.update({k: float(v) for k, v in json.load(open(os.path.join(ANN, "_settings.json"))).items() if k in st})
    except (OSError, ValueError, AttributeError):
        pass
    d = core.session_data(sid)
    _, items = core.compute_flags(d["keys"], orig, d["bouts"], d["span"], k=st["k"], floor_ms=st["floor_ms"])
    flags = []
    outc = {w: core.outcomes_all(items, anns[w]) for w in who}
    for it in items:
        dec = {w: outc[w].get(it["id"]) for w in who}
        fu = {w: anns[w]["flag_notes"][it["id"]].get("note", "") for w in who if it["id"] in (anns[w].get("flag_notes") or {})}
        done = [v for v in dec.values() if v]
        f = dict(id=it["id"], t=it["t"], text=it["text"], decisions=dec,
                 agree=not fu and bool(who) and len(done) == len(who) and len(set(done)) == 1)
        if fu:
            f["unsure"] = fu
            conflicts.append(dict(flag=it["id"], t=it["t"], text=it["text"], unsure=fu, what=dec))
        flags.append(f)
    out = dict(sid=sid, annotators=who, merged_at=time.strftime("%Y-%m-%dT%H:%M:%S"), clock="video time (s)",
               chews=chews, agreed=agreed, conflicts=sorted(conflicts, key=lambda c: c["t"]), flags=flags)
    if write:
        os.makedirs(MERGED, exist_ok=True)
        tmp = merged_path(sid) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, merged_path(sid))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sid", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    sids = [s for s in core.sessions() if os.path.isdir(os.path.join(ANN, s))] if a.all else a.sid
    for sid in sids:
        m = merge(sid, write=True)
        print(f"{sid}: annotators {','.join(m['annotators']) or '-'}  agreed {len(m['agreed'])}  "
              f"conflicts {len(m['conflicts'])}  -> {os.path.relpath(merged_path(sid), core.ROOT)}")

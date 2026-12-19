"""Check the implemented detect_chews.detect() (with H1) equals the H1 experiment on every session."""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common as C
from fill_eval import keep_h1


def one(s):
    f = pd.read_csv(os.path.join(C.RES, "feats", f"{s}.csv")); exp = f.t.values[keep_h1(f)]
    sig, ch, b = C.D.detect(os.path.join(C.OUT, s, "landmarks.npz"))
    return s, len(exp) == len(ch) and np.allclose(exp, ch.t.values, atol=1e-6), len(f), len(ch), len(b)


if __name__ == "__main__":
    with Pool(3) as p:
        r = p.map(one, C.sessions(eval_only=False))
    bad = [x for x in r if not x[1]]
    print(len(r) - len(bad), "/", len(r), "match the H1 experiment"); print(bad[:5])

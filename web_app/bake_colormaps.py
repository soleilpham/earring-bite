"""Bake matplotlib's colour maps into static/colormaps.js.

The spectrogram panels on /signal-viewer read level off colour, so the map has
to be the real thing: a hand-written CSS gradient or one of the circulating
polynomial approximations of viridis moves the perceptual lightness ramp, and a
panel read against a moved ramp reports the wrong relative dB. Baking the exact
256-entry lookup once removes both the approximation and a runtime dependency
on matplotlib -- the app itself never imports it.

Run after adding a map:  python3 web_app/bake_colormaps.py
"""
from __future__ import annotations

import os

import matplotlib
import numpy as np

# UI name -> (matplotlib name, reversed). The first six are the perceptually
# uniform maps; grey/grey_inv and bone/hot are here because print and the
# "classic" look are both things people ask a spectrogram for.
MAPS = [
    ("viridis",  "viridis", False),
    ("magma",    "magma",   False),
    ("inferno",  "inferno", False),
    ("plasma",   "plasma",  False),
    ("cividis",  "cividis", False),
    ("turbo",    "turbo",   False),
    ("grey",     "gray",    False),
    ("grey_inv", "gray",    True),
    ("bone",     "bone",    False),
    ("hot",      "hot",     False),
]

HEADER = """/* Colour maps for the signal viewer's spectrogram panels.
 *
 * GENERATED FILE -- do not hand-edit; run `python3 web_app/bake_colormaps.py`.
 * Every table is the exact 256-entry matplotlib lookup, because an eyeballed
 * gradient or a polynomial approximation of viridis is not the same map: it
 * moves the perceptual lightness ramp, and a spectrogram read against a moved
 * ramp reports the wrong relative level.
 *
 * Each entry is 256 packed RGB triples as a 1,536-character hex string,
 * decoded once into a Uint8Array(768) at load rather than per frame.
 */
(function (global) {
  'use strict';
  const RAW = {
"""

FOOTER = """  };

  const CMAPS = {};
  for (const k in RAW) {
    const s = RAW[k], a = new Uint8Array(768);
    for (let i = 0; i < 768; i++) a[i] = parseInt(s.substr(i * 2, 2), 16);
    CMAPS[k] = a;
  }
  CMAPS.names = Object.keys(RAW);
  global.CMAPS = CMAPS;
})(window);
"""


def main() -> None:
    out = [HEADER]
    for ui, name, rev in MAPS:
        rgba = matplotlib.colormaps[name](np.linspace(0.0, 1.0, 256))
        rgb = rgba[::-1, :3] if rev else rgba[:, :3]
        b = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
        out.append(f"    {ui}: '{b.tobytes().hex()}',\n")
    out.append(FOOTER)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "static", "colormaps.js")
    with open(path, "w") as f:
        f.write("".join(out))
    print(f"wrote {path} ({len(MAPS)} maps)")


if __name__ == "__main__":
    main()

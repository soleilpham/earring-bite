#!/usr/bin/env python3
"""Bake the /chew-spectrogram manifest, the last piece of that page computed
at request time (everything else it shows -- chew_spec_stats.json,
chew_spec_debias.json -- was already a static file served as-is).

experiment/video/out/ is ~1.1 GB of GIFs and is gitignored on purpose
("regenerate rather than commit"), so this bakes only the lightweight
manifest (filenames, sizes, per-file *_meta.json content) into
web/static/report_data/chew_spectrogram_manifest.json. The actual media is
still served from disk by /chew-spectrogram/asset/<filename> -- that route
does no computation, so it was already as "static" as a 1 GB directory of
media can be without committing it.

Re-run after regenerating anything in experiment/video/out/:
    python3 web/bake_chew_spectrogram_manifest.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# Must match web/core.CHEW_VIDEO_OUT_DIR: experiment/ is a REPO_ROOT package.
# This script and the route that serves what it bakes must stay in step.
_REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
CHEW_VIDEO_OUT_DIR = os.path.join(_REPO_ROOT, "experiment", "video", "out")
OUT_JSON = os.path.join(HERE, "static", "report_data", "chew_spectrogram_manifest.json")


def build_manifest() -> dict:
    if not os.path.isdir(CHEW_VIDEO_OUT_DIR):
        return {"available": False, "files": {}, "meta": {}, "stats": False, "debias": False}
    files, meta = {}, {}
    for name in sorted(os.listdir(CHEW_VIDEO_OUT_DIR)):
        path = os.path.join(CHEW_VIDEO_OUT_DIR, name)
        if not os.path.isfile(path):
            continue
        files[name] = os.path.getsize(path)
        if name.endswith("_meta.json"):
            try:
                with open(path) as fh:
                    meta[name[:-len("_meta.json")]] = json.load(fh)
            except (OSError, ValueError):
                pass
    return {"available": bool(files), "files": files, "meta": meta,
            "stats": "chew_spec_stats.json" in files,
            "debias": "chew_spec_debias.json" in files}


def main() -> None:
    manifest = build_manifest()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(manifest, fh, separators=(",", ":"))
    n = len(manifest["files"])
    print(f"[bake] {OUT_JSON}: {n} files, available={manifest['available']}, "
          f"stats={manifest['stats']}, debias={manifest['debias']}")


if __name__ == "__main__":
    main()

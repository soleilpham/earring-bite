"""Re-extract ALL 52 MediaPipe blendshapes per frame for a sample of sessions (same model, options,
810 px downscale and timestamps as extract_landmarks.py) -> results/blend/<sid>.npz (t, found, bs (N,52), names).
Run with the face venv:  ../../.venv/bin/python extract_blend.py [--workers 3] SID ...
Prints frames/s per session so the cost for all 83 sessions can be estimated."""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, VID)


def one(sid):
    import cv2
    import mediapipe as mp
    import pandas as pd
    from extract_landmarks import MODEL, PROC_WIDTH
    s = pd.read_csv(os.path.join(VID, "outputs", "summary.csv")).set_index("session")
    # summary.csv paths predate the folder move: take the file name, look in data/raw_data
    video = os.path.join(VID, "..", "..", "data", "raw_data", f"Study_data_{sid.split('_')[0]}", os.path.basename(s.loc[sid, "video"]))
    video = os.path.normpath(video)
    if not os.path.exists(video):
        import glob
        c = [v for v in glob.glob(os.path.join(os.path.dirname(video), sid + "*.mov")) if "copy" not in v]
        video = c[0] if c else video
    if not os.path.exists(video):
        raise FileNotFoundError(video)
    out = os.path.join(HERE, "results", "blend", f"{sid}.npz")
    if os.path.exists(out):
        return sid, 0, 0.0
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL), running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=False,
        min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4)
    cap = cv2.VideoCapture(video)
    ts, found, bs, names = [], [], [], None
    t0 = time.time()
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (PROC_WIDTH, int(round(h * PROC_WIDTH / w))), interpolation=cv2.INTER_AREA)
            tsec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            ms = int(round(tsec * 1000.0))
            if ts and ms <= int(round(ts[-1] * 1000.0)):
                ms = int(round(ts[-1] * 1000.0)) + 1
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), ms)
            ts.append(tsec)
            if res.face_blendshapes:
                c = res.face_blendshapes[0]
                if names is None:
                    names = [x.category_name for x in c]
                bs.append([x.score for x in c]); found.append(1)
            else:
                bs.append(None); found.append(0)
    cap.release()
    n = len(names)
    B = np.array([b if b is not None else [np.nan] * n for b in bs], np.float32)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, t=np.asarray(ts), found=np.asarray(found, np.uint8), bs=B, names=np.asarray(names))
    dt = time.time() - t0
    print(f"{sid}: {len(ts)} frames in {dt:.0f} s ({len(ts) / dt:.1f} fps)", flush=True)
    return sid, len(ts), dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); ap.add_argument("sids", nargs="+")
    a = ap.parse_args()
    t0 = time.time()
    with Pool(a.workers) as p:
        r = p.map(one, a.sids, chunksize=1)
    nf = sum(x[1] for x in r)
    print(f"total {nf} frames, wall {time.time() - t0:.0f} s, {nf / max(1e-9, time.time() - t0):.1f} frames/s overall with {a.workers} workers")

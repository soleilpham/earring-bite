"""Face-loss fill (a). MODE=crop (default; the plain black-band pad recovered only 19% of P5_rice's lost
frames and 4/38 at 24-30 s in the pilot, pilot/pad_pilot.py): a square crop around the LAST KNOWN face
(nearest tracked frame before, else after; side = 2 x CROP_MULT x face width), black where it leaves the frame,
resized to 512 px, conf 0.15 -> recovered 28/38 at 24-30 s. MODE=pad: the original variant below.
Re-run MediaPipe Face Landmarker on the face-LOST frames only, with a black band
(PAD_TOP x frame height) added above the frame, so a face cut off at the eyes/nose looks like a face lower
in a taller picture. IMAGE mode (no tracking across the lost frames), same model, 810 px width, conf 0.4.
Output results/pad/<sid>.npz: idx (lost frame indices), found, pts (n,19,3) in ORIGINAL-frame normalised coords,
jaw_open, mouth_close.  Run with the face venv:  ../../.venv/bin/python extract_pad.py [--workers 3] [SID ...]"""
import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.abspath(os.path.join(VID, "..", ".."))
sys.path.insert(0, VID)
PAD_TOP = 0.4
MODE = os.environ.get("FILL_MODE", "crop")
CROP_MULT, CROP_PX, CROP_CONF = 1.5, 512, 0.15


def video_of(sid):
    p = sid.split("_")[0]
    c = [v for v in sorted(glob.glob(os.path.join(ROOT, "data", "raw_data", f"Study_data_{p}", sid + "*.mov"))) if "copy" not in v]
    return c[0]


def one(sid):
    import cv2
    import mediapipe as mp
    from extract_landmarks import KEY_IDX, MODEL, PROC_WIDTH
    out = os.path.join(HERE, "results", MODE, f"{sid}.npz")
    if os.path.exists(out):
        return sid, 0, 0
    d = np.load(os.path.join(VID, "outputs", sid, "landmarks.npz"))
    lost = np.flatnonzero(d["found"] == 0)
    if len(lost) == 0:
        return sid, 0, 0
    lostset = set(lost.tolist())
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL), running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1, output_face_blendshapes=True, min_face_detection_confidence=CROP_CONF if MODE == "crop" else 0.4,
        min_face_presence_confidence=CROP_CONF if MODE == "crop" else 0.4)
    fnd = d["found"].astype(bool); Pn = d["pts"]
    good = np.flatnonzero(fnd)
    def anchor(i):
        if not len(good):
            return None
        j = np.searchsorted(good, i) - 1
        k = good[j] if j >= 0 else good[0]
        xs, ys = Pn[k, :, 0], Pn[k, :, 1]
        return float(np.mean(xs)), float(np.mean(ys)), float(xs.max() - xs.min())
    cap = cv2.VideoCapture(video_of(sid))
    res_found, res_pts, res_jo, res_mc = [], [], [], []
    t0 = time.time(); i = 0
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        while True:
            if i > lost[-1]:
                break
            if i in lostset:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if MODE == "crop":
                    a = anchor(i)
                    r = None
                    if a is not None:
                        cx, cy, fw = a; half = max(16, int(CROP_MULT * fw * w)); M = 2 * half
                        big = cv2.copyMakeBorder(frame, M, M, M, M, cv2.BORDER_CONSTANT, value=0)
                        x0, y0 = int(cx * w - half) + M, int(cy * h - half) + M
                        c = cv2.resize(big[y0:y0 + 2 * half, x0:x0 + 2 * half], (CROP_PX, CROP_PX), interpolation=cv2.INTER_AREA)
                        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                    if r is not None and r.face_landmarks:
                        L = r.face_landmarks[0]; S = 2 * half
                        res_pts.append([((x0 - M + L[k].x * S) / w, (y0 - M + L[k].y * S) / h, L[k].z) for k in KEY_IDX])
                        bs = {c.category_name: c.score for c in r.face_blendshapes[0]}
                        res_jo.append(bs.get("jawOpen", np.nan)); res_mc.append(bs.get("mouthClose", np.nan)); res_found.append(1)
                    else:
                        res_pts.append([(np.nan,) * 3] * len(KEY_IDX)); res_jo.append(np.nan); res_mc.append(np.nan); res_found.append(0)
                    i += 1
                    continue
                small = cv2.resize(frame, (PROC_WIDTH, int(round(h * PROC_WIDTH / w))), interpolation=cv2.INTER_AREA)
                H = small.shape[0]; top = int(round(PAD_TOP * H))
                padded = cv2.copyMakeBorder(small, top, 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
                r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)))
                if r.face_landmarks:
                    L = r.face_landmarks[0]; Hp = H + top
                    res_pts.append([(L[k].x, (L[k].y * Hp - top) / H, L[k].z) for k in KEY_IDX])
                    bs = {c.category_name: c.score for c in r.face_blendshapes[0]}
                    res_jo.append(bs.get("jawOpen", np.nan)); res_mc.append(bs.get("mouthClose", np.nan)); res_found.append(1)
                else:
                    res_pts.append([(np.nan,) * 3] * len(KEY_IDX)); res_jo.append(np.nan); res_mc.append(np.nan); res_found.append(0)
            else:
                if not cap.grab():
                    break
            i += 1
    cap.release()
    n = len(res_found)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, idx=lost[:n], found=np.asarray(res_found, np.uint8), pts=np.asarray(res_pts, np.float32),
                        jaw_open=np.asarray(res_jo, np.float32), mouth_close=np.asarray(res_mc, np.float32), pad_top=PAD_TOP)
    dt = time.time() - t0
    print(f"{sid}: {n} lost frames, recovered {int(np.sum(res_found))} ({np.mean(res_found):.0%}) in {dt:.0f} s", flush=True)
    return sid, n, dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); ap.add_argument("sids", nargs="*")
    a = ap.parse_args()
    sids = a.sids
    if not sids:
        import pandas as pd
        s = pd.read_csv(os.path.join(VID, "outputs", "summary.csv"))
        lost = {x: int((np.load(os.path.join(VID, "outputs", x, "landmarks.npz"))["found"] == 0).sum()) for x in s.session}
        sids = [x for x in sorted(lost, key=lambda k: -lost[k]) if lost[x] > 0]
    t0 = time.time()
    with Pool(a.workers) as p:
        r = p.map(one, sids, chunksize=1)
    print(f"ALL DONE {sum(x[1] for x in r)} frames, wall {time.time() - t0:.0f} s")

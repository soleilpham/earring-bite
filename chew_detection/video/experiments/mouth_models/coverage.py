"""Mouth-finding coverage on MediaPipe-lost frames (every STEP-th lost frame of the stress sessions).

Detectors compared (each: does it return a mouth inside the frame?):
  mp_pad      MediaPipe Face Landmarker (IMAGE mode, conf 0.3, 810 px), black band 40% of frame height above
  mp_padcrop  same model on the upper-centre 60%x50% of the frame, 2x upscaled, with the black band above
  yunet       OpenCV-zoo YuNet 2023mar (MIT) on the padded frame, score >= 0.5 (mouth corners = its 2 mouth points)
  yunet_lo    YuNet, score >= 0.3
  roi_mesh    this folder's tracker (results/track/<sid>.npz, `valid`)
Writes results/coverage.csv and figs/coverage_<sid>.jpg (a few frames with each detector's mouth points).
Run: .venv/bin/python coverage.py [SID ...]
"""
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mm_common import HERE, MODELS, RES, VID, frame_times, landmarks, lost_runs, video_of  # noqa: E402

STEP = 15
PAD = 0.4
SIDS = ["P5_rice", "P2_beef", "P2_broccoli", "P2_cabbage", "P2_chicken", "P2_rice", "P2_noodle", "P1_broccoli",
        "P1_cabbage", "P4_broccoli", "P8_noodle", "P1_chicken", "P1_noodle", "P5_chicken"]


def main(sids):
    import mediapipe as mp
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=os.path.join(VID, "models", "face_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    lmk = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
    yn = cv2.FaceDetectorYN.create(os.path.join(MODELS, "yunet", "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.3)
    rows = []
    tim = {k: 0.0 for k in ("mp_pad", "mp_padcrop", "yunet")}
    for sid in sids:
        d = landmarks(sid)
        t = frame_times(sid)
        found = d["found"].astype(bool)
        lost = np.zeros(len(found), bool)
        for i, j in lost_runs(found, t, 0.5):
            lost[i:j] = True
        idx = np.flatnonzero(lost)[::STEP]
        tp = os.path.join(RES, "track", f"{sid}.npz")
        trk = np.load(tp) if os.path.exists(tp) else None
        tv = dict(zip(trk["idx"], trk["valid"])) if trk is not None else {}
        cap = cv2.VideoCapture(video_of(sid))
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if not ok:
                continue
            H, W = fr.shape[:2]
            small = cv2.resize(fr, (810, int(round(H * 810 / W))), interpolation=cv2.INTER_AREA)
            h = small.shape[0]
            padded = cv2.copyMakeBorder(small, int(PAD * h), 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
            r = {"sid": sid, "i": int(i), "t": float(t[i])}
            t0 = time.time()
            res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)))
            tim["mp_pad"] += time.time() - t0
            r["mp_pad"] = bool(res.face_landmarks) and res.face_landmarks[0][14].y * padded.shape[0] > PAD * h
            # upper-centre crop, 2x
            x0, x1, y1 = int(0.2 * W), int(0.8 * W), int(0.5 * H)
            crop = cv2.resize(fr[:y1, x0:x1], None, fx=810 / (x1 - x0), fy=810 / (x1 - x0), interpolation=cv2.INTER_AREA)
            ch = crop.shape[0]
            pc = cv2.copyMakeBorder(crop, int(0.6 * ch), 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
            t0 = time.time()
            res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(pc, cv2.COLOR_BGR2RGB)))
            tim["mp_padcrop"] += time.time() - t0
            r["mp_padcrop"] = bool(res.face_landmarks) and res.face_landmarks[0][14].y * pc.shape[0] > 0.6 * ch
            t0 = time.time()
            yn.setInputSize((padded.shape[1], padded.shape[0]))
            _, faces = yn.detect(padded)
            tim["yunet"] += time.time() - t0
            best = 0.0
            if faces is not None:
                for f in faces:
                    if f[11] > PAD * h:   # mouth corner (right) below the black band
                        best = max(best, float(f[14]))
            r["yunet"] = best >= 0.5
            r["yunet_lo"] = best >= 0.3
            r["roi_mesh"] = bool(tv.get(int(i), False)) if tv else np.nan
            rows.append(r)
        cap.release()
        df = pd.DataFrame([x for x in rows if x["sid"] == sid])
        print(sid, len(df), df[["mp_pad", "mp_padcrop", "yunet", "yunet_lo", "roi_mesh"]].astype(float).mean().round(3).to_dict(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "coverage_frames.csv"), index=False)
    n = len(df)
    print("ms/frame", {k: round(v / max(n, 1) * 1000, 1) for k, v in tim.items()})
    g = df.groupby("sid")[["mp_pad", "mp_padcrop", "yunet", "yunet_lo", "roi_mesh"]].mean()
    g["n"] = df.groupby("sid").size()
    g.loc["ALL (frames)"] = df[["mp_pad", "mp_padcrop", "yunet", "yunet_lo", "roi_mesh"]].astype(float).mean().tolist() + [n]
    g.to_csv(os.path.join(RES, "coverage.csv"))
    print(g.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or SIDS)

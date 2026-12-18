"""Stage 1 - run MediaPipe Face Landmarker over every frame of a video.

Saves outputs/<session>/landmarks.npz with, per frame:
  t        timestamp (s)
  found    1 if a face was detected
  pts      (n_frames, K, 3) normalised x, y, z of the KEY landmarks below
  jaw_open MediaPipe blendshape score 'jawOpen' (0..1)
  mouth_close blendshape 'mouthClose'
  pitch, yaw, roll  head pose (deg) from the facial transformation matrix

Model: models/face_landmarker.task (MediaPipe, Apache-2.0, 478 landmarks + 52 blendshapes).
"""
import argparse
import os
import time

import cv2
import mediapipe as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "face_landmarker.task")

# name -> MediaPipe face-mesh index
KEY = {
    "nose_tip": 1, "nasion": 168, "chin": 152, "chin_up": 199,
    "lip_up_in": 13, "lip_lo_in": 14, "lip_up_out": 0, "lip_lo_out": 17,
    "mouth_l": 61, "mouth_r": 291,
    "eye_l_out": 33, "eye_r_out": 263, "eye_l_in": 133, "eye_r_in": 362,
    "forehead": 10, "jaw_l": 172, "jaw_r": 397, "cheek_l": 234, "cheek_r": 454,
}
KEY_NAMES = list(KEY)
KEY_IDX = [KEY[k] for k in KEY_NAMES]
PROC_WIDTH = 810  # frames are downscaled to this width before inference


def _euler(m):
    r = m[:3, :3]
    sy = np.hypot(r[0, 0], r[1, 0])
    pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    yaw = np.degrees(np.arctan2(-r[2, 0], sy))
    roll = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    return pitch, yaw, roll


def extract(video, out_npz, verbose=True):
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    ts, found, pts, jo, mc, pose = [], [], [], [], [], []
    t0 = time.time()
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (PROC_WIDTH, int(round(h * PROC_WIDTH / w))), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            # real presentation time (iPhone .movs are slightly variable-rate and can drop frames;
            # i/fps was 124 ms off in P14_broccoli). Timestamps passed to MediaPipe must increase.
            tsec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            ms = int(round(tsec * 1000.0))
            if ts and ms <= int(round(ts[-1] * 1000.0)):
                ms = int(round(ts[-1] * 1000.0)) + 1
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
            ts.append(tsec)
            if res.face_landmarks:
                L = res.face_landmarks[0]
                pts.append([(L[k].x, L[k].y, L[k].z) for k in KEY_IDX])
                bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
                jo.append(bs.get("jawOpen", np.nan))
                mc.append(bs.get("mouthClose", np.nan))
                pose.append(_euler(np.asarray(res.facial_transformation_matrixes[0])))
                found.append(1)
            else:
                pts.append([(np.nan,) * 3] * len(KEY_IDX))
                jo.append(np.nan); mc.append(np.nan); pose.append((np.nan,) * 3)
                found.append(0)
            i += 1
            if verbose and i % 1500 == 0:
                print(f"  {os.path.basename(video)} {i}/{n_est} frames ({i / (time.time() - t0):.0f} fps)", flush=True)
    cap.release()
    if not ts:
        raise RuntimeError(f"no frames decoded from {video} (unreadable or empty video)")
    pose = np.asarray(pose, np.float32)
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    tmp = os.path.splitext(out_npz)[0] + ".tmp.npz"   # write then rename: a reader never sees a partial file
    np.savez_compressed(
        tmp, t=np.asarray(ts, np.float64), found=np.asarray(found, np.uint8),
        pts=np.asarray(pts, np.float32), key_names=np.asarray(KEY_NAMES),
        jaw_open=np.asarray(jo, np.float32), mouth_close=np.asarray(mc, np.float32),
        pitch=pose[:, 0], yaw=pose[:, 1], roll=pose[:, 2],
        fps=fps, width=W, height=H, video=video,
    )
    os.replace(tmp, out_npz)
    return i, float(np.mean(found)) if found else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_npz")
    a = ap.parse_args()
    n, f = extract(a.video, a.out_npz)
    print(f"{n} frames, face found in {f:.1%}")

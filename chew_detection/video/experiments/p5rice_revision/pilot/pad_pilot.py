"""Pilot: recovery of face-lost frames in P5_rice 24-30 s under pad / crop variants."""
import os, sys, numpy as np, cv2, mediapipe as mp
VID = "/Users/sashimidabest/EarringBite/chew_detection/video"; sys.path.insert(0, VID)
from extract_landmarks import MODEL, PROC_WIDTH
d = np.load(f"{VID}/outputs/P5_rice/landmarks.npz"); t = np.load(f"{VID}/outputs/P5_rice/frame_times.npy")
found = d["found"].astype(bool); P = d["pts"]
idx = np.flatnonzero(~found & (t > 24) & (t < 30))[::3]
cap = cv2.VideoCapture("/Users/sashimidabest/EarringBite/data/raw_data/Study_data_P5/P5_rice_video.mov")
frames = {}
i = 0
while i <= idx[-1]:
    if i in set(idx):
        ok, f = cap.read(); frames[i] = f
    else:
        cap.grab()
    i += 1
# last known face box (normalised) before 24 s
k = np.flatnonzero(found & (t < 24))[-1]
xs, ys = P[k, :, 0], P[k, :, 1]
cx, cy, fw = xs.mean(), ys.mean(), xs.max() - xs.min()
print("last face centre", cx, cy, "width", fw)
def det(img, conf):
    o = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1, output_face_blendshapes=True,
        min_face_detection_confidence=conf, min_face_presence_confidence=conf)
    with mp.tasks.vision.FaceLandmarker.create_from_options(o) as lm:
        return lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
def small(f):
    h, w = f.shape[:2]; return cv2.resize(f, (PROC_WIDTH, int(round(h * PROC_WIDTH / w))), interpolation=cv2.INTER_AREA)
def pad(f, top):
    s = small(f); return cv2.copyMakeBorder(s, int(top * s.shape[0]), 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
def crop(f, mult, top):
    h, w = f.shape[:2]; half = mult * fw * w
    x0, x1 = int(cx * w - half), int(cx * w + half); y1 = int(cy * h + half)
    c = f[max(0, int(cy * h - half)):min(h, y1), max(0, x0):min(w, x1)]
    c = cv2.copyMakeBorder(c, max(0, int(2 * half) - c.shape[0]), 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(c, (512, 512))
V = {"pad0.4 c0.4": lambda f: (pad(f, .4), .4), "pad0.4 c0.15": lambda f: (pad(f, .4), .15),
     "pad0.8 c0.15": lambda f: (pad(f, .8), .15), "crop1.0 c0.15": lambda f: (crop(f, 1.0, 0), .15),
     "crop1.5 c0.15": lambda f: (crop(f, 1.5, 0), .15), "crop1.0 c0.4": lambda f: (crop(f, 1.0, 0), .4)}
for name, fn in V.items():
    n = 0
    for i in idx:
        img, c = fn(frames[i]); n += bool(det(img, c).face_landmarks)
    print(f"{name:16s} {n}/{len(idx)}")
cv2.imwrite("/private/tmp/claude-501/s/351276427279/scratchpad/crop_example.jpg", cv2.hconcat([crop(frames[idx[len(idx)//2]], 1.0, 0), crop(frames[idx[len(idx)//2]], 1.5, 0)]))

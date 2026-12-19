"""MediaPipe face-mesh model run directly on a hand-made ROI (no face detector).

The Face Landmarker loses cut-off faces because its BlazeFace detector needs the eyes, and its tracker
drops the face when the presence score falls. Here the mesh model (face_landmarks_detector.tflite, from
the same Apache-2.0 face_landmarker.task bundle) is fed a rotated square crop built from the previous
frame's landmarks; the part of the crop above the frame is black. Only the lower-face landmarks
(lips, chin, jaw line) are trusted afterwards.
"""
import os

import cv2
import numpy as np

from mm_common import MODELS, MOUTH_L, MOUTH_R

MESH = os.path.join(MODELS, "mp", "face_landmarks_detector.tflite")
SIZE = 256
SCALE = 1.5          # MediaPipe's landmarks->ROI scale (square, long side)


class Mesh:
    def __init__(self, threads=1):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=MESH, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        od = self.it.get_output_details()
        self.o_lm = [d["index"] for d in od if d["shape"][-1] == 1434][0]
        self.o_pr = [d["index"] for d in od if tuple(d["shape"]) == (1, 1, 1, 1)][0]

    def run(self, rgb, cx, cy, side, ang, border=cv2.BORDER_CONSTANT):
        """rgb: HxWx3 uint8. ROI centre (px), side (px), rotation ang (rad, image-space angle of the face's x axis).
        Returns landmarks (478,3) in image px (z in crop px scaled) and presence probability."""
        c, s = np.cos(ang), np.sin(ang)
        h = side / 2
        # ROI corners: top-left, top-right, bottom-left in the image
        src = np.float32([[cx + (-h) * c - (-h) * s, cy + (-h) * s + (-h) * c],
                          [cx + h * c - (-h) * s, cy + h * s + (-h) * c],
                          [cx + (-h) * c - h * s, cy + (-h) * s + h * c]])
        dst = np.float32([[0, 0], [SIZE, 0], [0, SIZE]])
        M = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(rgb, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)
        x = crop.astype(np.float32)[None] / 255.0
        self.it.set_tensor(self.inp, x)
        self.it.invoke()
        lm = self.it.get_tensor(self.o_lm).reshape(478, 3).copy()
        pr = float(1 / (1 + np.exp(-self.it.get_tensor(self.o_pr).ravel()[0])))
        Mi = cv2.invertAffineTransform(M)
        xy = lm[:, :2] @ Mi[:, :2].T + Mi[:, 2]
        out = np.c_[xy, lm[:, 2] * side / SIZE]
        return out, pr, crop


def roi_from_landmarks(P, idx=None, scale=SCALE, ang=None):
    """Rotated square ROI from landmarks P (n,2+) px. Rotation from the mouth corners when 478 points are given."""
    Q = P[:, :2] if idx is None else P[idx, :2]
    if ang is None:
        if len(P) == 478:
            d = P[MOUTH_R, :2] - P[MOUTH_L, :2]
            ang = float(np.arctan2(d[1], d[0]))
        else:
            ang = 0.0
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.array([[c, -s], [s, c]])
    q = Q @ R.T
    lo, hi = q.min(0), q.max(0)
    ctr = (lo + hi) / 2
    side = float(max(hi - lo)) * scale
    ctr_img = ctr @ np.linalg.inv(R).T
    return float(ctr_img[0]), float(ctr_img[1]), side, ang


BLEND = os.path.join(MODELS, "mp", "face_blendshapes.tflite")
# mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc kLandmarksSubsetIdxs
SUBSET = [0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
          81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
          154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249,
          251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314,
          317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
          384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473,
          474, 475, 476, 477]
BS_KEEP = {"jawOpen": 25, "mouthClose": 27, "mouthStretchLeft": 46, "mouthStretchRight": 47, "mouthRollLower": 40,
           "mouthShrugLower": 42, "mouthPressLeft": 36, "mouthPressRight": 37, "mouthFunnel": 32, "mouthPucker": 38}
BS_NAMES = list(BS_KEEP)


class Blend:
    def __init__(self, threads=1):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=BLEND, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]

    def run(self, L):
        """L: (478, >=2) landmarks in image px (as MediaPipe: normalised x image size)."""
        self.it.set_tensor(self.inp, np.float32(L[SUBSET, :2])[None])
        self.it.invoke()
        b = self.it.get_tensor(self.out).ravel()
        return np.float32([b[k] for k in BS_KEEP.values()])

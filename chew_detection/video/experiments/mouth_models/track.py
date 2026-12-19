"""Mouth tracker for face-lost stretches: MediaPipe face-mesh on a self-tracked ROI (roi_mesh.py) +
model-free optical flow inside the same face-aligned crop.

Per session, frames in the MediaPipe face-lost runs (plus MARGIN_S of tracked context on each side, used for
seeding and for checking the signal against MediaPipe) are processed. Seeds: every frame where the stored
MediaPipe landmarks exist resets the ROI. In lost frames the ROI follows the mouth (lip centre + a fixed
face-relative offset, constant scale from the last seed, smoothed rotation). If the mesh presence drops, a
local search (shift x scale) and, after LOST_GLOBAL_S, a coarse global search over the upper frame are tried.

Output results/track/<sid>.npz:
  idx, t              processed frame indices / real frame times (s, video time)
  mp_found            MediaPipe Face Landmarker found the face (from outputs/<sid>/landmarks.npz)
  presence            mesh presence probability (0 when no ROI)
  valid               presence >= PRES_TH and the lips + chin are inside the frame
  roi                 (n,4) cx, cy, side, angle used
  lm                  (n, len(LOWER), 3) lower-face mesh landmarks (image px)
  flow_jaw            per-frame vertical displacement increment, chin region minus upper-lip region (crop px / frame)
  flow_mouth          same for lower lip minus upper lip
  diff_energy         mean |frame difference| in the mouth box (crop, gray)
  bs, bs_names        MediaPipe blendshapes (face_blendshapes.tflite on the ROI-mesh landmarks): jawOpen, mouthClose, ...
Run: .venv/bin/python track.py [--workers 3] SID [SID ...]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mm_common import LOWER, OUT, RES, frame_times, landmarks, lost_runs, video_of  # noqa: E402

MARGIN_S = 3.0
CUT_FRAC = 0.25
MERGE_S = 6.0
PRES_TH = 0.5
LOST_GLOBAL_S = 1.0
FLOW_PX = 128
KI = [1, 168, 152, 199, 13, 14, 0, 17, 61, 291, 33, 263, 133, 362, 10, 172, 397, 234, 454]  # landmarks.npz KEY order


def seed_roi(P19):
    from roi_mesh import roi_from_landmarks
    # bbox of forehead / chin / cheeks / nasion etc. ~ the mesh bbox
    return roi_from_landmarks(P19, ang=0.0)


def mouth_centre(L):
    return L[[0, 17, 61, 291], :2].mean(0)


def mouth_angle(L):
    d = L[291, :2] - L[61, :2]
    return float(np.arctan2(d[1], d[0]))


class Tracker:
    def __init__(self, W, H):
        from roi_mesh import Blend, Mesh
        self.mesh, self.blend, self.W, self.H = Mesh(), Blend(), W, H
        self.roi = None          # cx, cy, side, ang
        self.off = None          # ROI centre - mouth centre, in face frame, / side
        self.lost_for = 0
        self.prev_gray = None

    def _set_from(self, L, side, ang):
        m = mouth_centre(L)
        c, s = np.cos(ang), np.sin(ang)
        ctr = m + np.array([[c, -s], [s, c]]) @ (self.off * side)
        return (float(ctr[0]), float(ctr[1]), side, ang)

    def _search(self, rgb, cands):
        best = (-1, None, None, None)
        for r in cands:
            L, pr, crop = self.mesh.run(rgb, *r)
            if pr > best[0]:
                best = (pr, L, crop, r)
        return best

    def step(self, rgb, seed19=None):
        from roi_mesh import roi_from_landmarks
        if seed19 is not None:
            r0 = seed_roi(seed19)
            L, pr, crop = self.mesh.run(rgb, *r0)
            if pr >= PRES_TH:
                # re-centre with MediaPipe's own landmarks->ROI rule, keep the face-relative mouth offset
                r = roi_from_landmarks(L)
                L, pr, crop = self.mesh.run(rgb, *r)
                if pr >= PRES_TH:
                    ang = r[3]
                    c, s = np.cos(-ang), np.sin(-ang)
                    self.off = np.array([[c, -s], [s, c]]) @ (np.array(r[:2]) - mouth_centre(L)) / r[2]
                    self.roi = r
                    self.lost_for = 0
                    return L, pr, crop, r
            if self.roi is None:
                self.roi = r0
                self.off = np.array([0.0, -0.2])
        if self.roi is None:
            return None, 0.0, None, None
        r = self.roi
        L, pr, crop = self.mesh.run(rgb, *r)
        if pr < PRES_TH and self.lost_for % 4 == 0:
            cx, cy, sd, an = r
            cands = [(cx + dx * sd, cy + dy * sd, sd * k, an) for dx, dy, k in
                     ((-0.12, 0, 1), (0.12, 0, 1), (0, -0.12, 1), (0, 0.12, 1), (0, 0, 0.85), (0, 0, 1.18))]
            if self.lost_for * (1 / 30.0) > LOST_GLOBAL_S and self.lost_for % 60 == 0:
                for gy in np.arange(-0.15, 0.6, 0.15) * sd:
                    for gx in np.arange(0.2, 0.81, 0.12) * self.W:
                        cands.append((gx, gy, sd, 0.0))
            pr2, L2, crop2, r2 = self._search(rgb, cands)
            if pr2 > pr:
                L, pr, crop, r = L2, pr2, crop2, r2
        if pr >= PRES_TH:
            self.lost_for = 0
            # smooth: rotation and side change slowly, centre follows the mouth
            ang = 0.7 * r[3] + 0.3 * np.clip(mouth_angle(L), r[3] - 0.15, r[3] + 0.15)
            side = r[2] * 0.97 + 0.03 * float(np.clip(roi_from_landmarks(L)[2], 0.8 * r[2], 1.25 * r[2]))
            self.roi = self._set_from(L, side, ang)
        else:
            self.lost_for += 1
        return L, pr, crop, r


def region_flow(flow, pts, rad):
    h, w = flow.shape[:2]
    out = []
    for p in pts:
        x0, x1 = int(max(0, p[0] - rad)), int(min(w, p[0] + rad + 1))
        y0, y1 = int(max(0, p[1] - rad)), int(min(h, p[1] + rad + 1))
        out.append(np.median(flow[y0:y1, x0:x1, 1]) if x1 > x0 and y1 > y0 else np.nan)
    return np.nanmean(out) if len(out) else np.nan


def process(sid, runs_override=None, cut=False):
    import cv2
    from roi_mesh import BS_NAMES, SIZE
    out = os.path.join(RES, "track_cut" if cut else "track", f"{sid}.npz")
    if os.path.exists(out):
        return sid, "exists"
    d = landmarks(sid)
    t = frame_times(sid)
    found = d["found"].astype(bool)
    W, H = float(d["width"]), float(d["height"])
    P = d["pts"][:, :, :2] * np.array([W, H], np.float32)
    fps = float(d["fps"])
    found_orig = found.copy()
    if cut:
        # synthetic face cut: black out everything above a line between the nose tip and the upper lip
        # (from the stored MediaPipe landmarks, interpolated over lost frames); MediaPipe seeds only the first frame
        yn = P[:, 0, 1].astype(float)
        yl = P[:, 6, 1].astype(float)
        ycut = yn + CUT_FRAC * (yl - yn)
        ok = np.isfinite(ycut)
        ycut = np.interp(np.arange(len(ycut)), np.flatnonzero(ok), ycut[ok])
        from scipy.ndimage import median_filter
        ycut = median_filter(ycut, int(fps) | 1, mode="nearest")   # a static-ish edge, like the frame border
        f0 = int(np.flatnonzero(found)[0])
        found = np.zeros_like(found)
        found[f0] = True
        runs_override = [(0, len(t))]
    runs = runs_override or lost_runs(found, t, 0.5)
    m = int(MARGIN_S * fps)
    spans = []
    for i, j in runs:
        a, b = max(0, i - m), min(len(t), j + m)
        if spans and a - spans[-1][1] < MERGE_S * fps:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    cap = cv2.VideoCapture(video_of(sid))
    tr = Tracker(W, H)
    rec = {k: [] for k in ("idx", "presence", "valid", "roi", "lm", "flow_jaw", "flow_mouth", "diff_energy", "bs")}
    t0, n = time.time(), 0
    sc = FLOW_PX / SIZE
    for a, b in spans:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        tr.roi, tr.prev_gray = None, None
        tr.lost_for = 60   # if the fallback seed is stale, the first miss triggers the global search
        # seed with the nearest MediaPipe frame at/after a (else before)
        prev_crop_roi = None
        for i in range(a, b):
            ok, fr = cap.read()
            if not ok:
                break
            if cut:
                fr[:max(0, int(ycut[i]))] = 0
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            seed = P[i] if found[i] else None
            if tr.roi is None and seed is None:
                k = np.flatnonzero(found[i:b])
                kb = np.flatnonzero(found[:i])
                if len(kb):
                    seed = P[kb[-1]]
                elif len(k):
                    seed = P[i + k[0]]
            L, pr, crop, r = tr.step(rgb, seed)
            n += 1
            valid = False
            fj = fm = de = np.nan
            if L is not None:
                inside = (L[[0, 13, 14, 17, 61, 291, 152], 1] > 0).all() and (L[[152], 1] < H).all() \
                    and (L[[61, 291], 0] > 0).all() and (L[[61, 291], 0] < W).all()
                valid = pr >= PRES_TH and inside
                g = cv2.cvtColor(cv2.resize(crop, (FLOW_PX, FLOW_PX), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                if tr.prev_gray is not None and prev_crop_roi is not None:
                    # previous frame re-cropped with the CURRENT roi so the ROI motion cancels
                    from roi_mesh import Mesh  # noqa: F401
                    gp = tr.prev_full
                    c, s = np.cos(r[3]), np.sin(r[3])
                    h = r[2] / 2
                    src = np.float32([[r[0] - h * c + h * s, r[1] - h * s - h * c], [r[0] + h * c + h * s, r[1] + h * s - h * c],
                                      [r[0] - h * c - h * s, r[1] - h * s + h * c]])
                    M = cv2.getAffineTransform(src, np.float32([[0, 0], [FLOW_PX, 0], [0, FLOW_PX]]))
                    pg = cv2.warpAffine(gp, M, (FLOW_PX, FLOW_PX), flags=cv2.INTER_LINEAR, borderValue=0)
                    fl = cv2.calcOpticalFlowFarneback(pg, g, None, 0.5, 2, 9, 3, 5, 1.1, 0)
                    Mc = cv2.getAffineTransform(src, np.float32([[0, 0], [SIZE, 0], [0, SIZE]]))
                    Lc = (L[:, :2] @ Mc[:, :2].T + Mc[:, 2]) * sc
                    rad = 0.05 * FLOW_PX
                    up = region_flow(fl, Lc[[0, 37, 267]], rad * 0.6)
                    chin = region_flow(fl, Lc[[152, 175, 199]], rad)
                    lo = region_flow(fl, Lc[[17, 84, 314]], rad * 0.6)
                    fj, fm = chin - up, lo - up
                    mb = Lc[[61, 291, 0, 17]]
                    x0, x1 = int(max(0, mb[:, 0].min())), int(min(FLOW_PX, mb[:, 0].max() + 1))
                    y0, y1 = int(max(0, mb[:, 1].min() - 2)), int(min(FLOW_PX, mb[:, 1].max() + 3))
                    if x1 > x0 and y1 > y0:
                        de = float(np.mean(np.abs(g[y0:y1, x0:x1].astype(np.float32) - pg[y0:y1, x0:x1])))
                tr.prev_gray = g
                prev_crop_roi = r
            tr.prev_full = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            rec["idx"].append(i)
            rec["presence"].append(pr)
            rec["valid"].append(valid)
            rec["roi"].append(r if r is not None else (np.nan,) * 4)
            rec["lm"].append(L[LOWER] if L is not None else np.full((len(LOWER), 3), np.nan))
            rec["bs"].append(tr.blend.run(L) if L is not None else np.full(len(BS_NAMES), np.nan, np.float32))
            rec["flow_jaw"].append(fj)
            rec["flow_mouth"].append(fm)
            rec["diff_energy"].append(de)
    cap.release()
    idx = np.asarray(rec["idx"], int)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, idx=idx, t=t[idx], mp_found=found_orig[idx], cut=cut, presence=np.float32(rec["presence"]),
                        valid=np.asarray(rec["valid"], bool), roi=np.float32(rec["roi"]), lm=np.float32(rec["lm"]),
                        lower_idx=np.asarray(LOWER), flow_jaw=np.float32(rec["flow_jaw"]),
                        flow_mouth=np.float32(rec["flow_mouth"]), diff_energy=np.float32(rec["diff_energy"]),
                        bs=np.float32(rec["bs"]), bs_names=np.asarray(BS_NAMES),
                        width=W, height=H, fps=fps)
    os.replace(tmp, out)
    el = time.time() - t0
    lost = ~found[idx]
    v = np.asarray(rec["valid"], bool)
    return sid, f"{n} frames {n / el:.0f} fps, lost {lost.sum()}, mouth valid in lost {v[lost].mean() if lost.any() else 0:.3f}"


def process_cut(sid):
    return process(sid, cut=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sids", nargs="+")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cut", action="store_true", help="synthetic face cut on a clean session (validation)")
    a = ap.parse_args()
    fn = process_cut if a.cut else process
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.workers > 1:
        with Pool(a.workers) as p:
            for r in p.imap_unordered(fn, a.sids):
                print(*r, flush=True)
    else:
        for s in a.sids:
            print(*fn(s), flush=True)

"""Contact sheet of tracked mouth landmarks: viz_track.py TRACK_NPZ OUT_JPG [t0 t1 n]"""
import sys, os
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mm_common import video_of
p, out = sys.argv[1], sys.argv[2]
d = np.load(p); sid = os.path.basename(p)[:-4]
t0, t1, n = (float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (d['t'][0], d['t'][-1], 16)
sel = np.linspace(np.searchsorted(d['t'], t0), np.searchsorted(d['t'], t1) - 1, n).astype(int)
cap = cv2.VideoCapture(video_of(sid)); ims = []
for k in sel:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(d['idx'][k])); ok, fr = cap.read()
    cx, cy, sd, an = d['roi'][k]
    if np.isfinite(cx):
        for q in d['lm'][k]:
            if np.isfinite(q[0]): cv2.circle(fr, (int(q[0]), int(q[1])), 3, (0, 255, 0) if d['valid'][k] else (0, 0, 255), -1)
        h = int(sd / 2); cv2.rectangle(fr, (int(cx - h), int(cy - h)), (int(cx + h), int(cy + h)), (255, 255, 0), 2)
        x0, x1 = int(max(0, cx - 0.4 * sd)), int(min(fr.shape[1], cx + 0.4 * sd)); y0 = int(max(0, cy - 0.1 * sd)); y1 = int(min(fr.shape[0], cy + 0.6 * sd))
        sub = fr[y0:max(y1, y0 + 10), x0:max(x1, x0 + 10)] if y1 > y0 and x1 > x0 else fr
    else:
        sub = fr
    sub = cv2.resize(sub, (320, 240))
    cv2.putText(sub, f"{d['t'][k]:.2f} p{d['presence'][k]:.2f} {'MP' if d['mp_found'][k] else ''}", (4, 20), 0, 0.55, (0, 255, 255), 2)
    ims.append(sub)
while len(ims) % 4: ims.append(ims[0] * 0)
cv2.imwrite(out, np.vstack([np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)]))

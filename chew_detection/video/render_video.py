"""Stage 4 - write an annotated preview video for a session:
outputs/<session>/<session>_chews.mp4 (540p, with original audio)

Overlays: chin (red dot) / top-of-nose (yellow) / lip landmarks, the chin-to-nose line, a legend,
a running chew counter, on every detected chew a red tint over the whole picture with a big "CHEW" under the chin ("BITE" in purple for a bite), and
a bottom panel with the jaw-movement wave: up = mouth opening, down = jaw closing; the past 4 s and
the next 2 s around a white "now" line; each red dot is a detected chew, drawn on the wave at its
chew time (just before the bottom of a dip, when the teeth come together).
"""
import os
import subprocess
from fractions import Fraction
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
cv2.setNumThreads(1)
OUT_H = 540
PAST_S, FUTURE_S = 4.0, 2.0  # seconds of wave shown before / after the "now" line


def render(sess, video, out_dir):
    d = np.load(os.path.join(out_dir, "landmarks.npz"))
    names = list(d["key_names"])
    pts = d["pts"]
    sig = pd.read_csv(os.path.join(out_dir, "signals.csv"))
    chews = pd.read_csv(os.path.join(out_dir, "chews.csv"))
    bites = pd.read_csv(os.path.join(out_dir, "bites.csv")).t.values.astype(float)
    jaw, t_sig, chewing = sig.jaw.values, sig.t.values, sig.chewing.values
    chew_t = np.sort(chews.t.values.astype(float))     # float even when a session has no chews

    # ffmpeg's raw decode is constant-rate on the stream's r_frame_rate grid (30/1 here), NOT the
    # average rate OpenCV reports (29.996): use that grid for the encoder and for i -> time, or the
    # picture drifts behind the audio (37 ms at 300 s; 172 ms in P14_broccoli).
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", video], capture_output=True, text=True, check=True).stdout.strip().strip(",")
    fps = float(Fraction(rate))
    cap = cv2.VideoCapture(video)
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    W = int(round(W0 * OUT_H / H0)) // 2 * 2
    # hardware (VideoToolbox) decode + downscale in ffmpeg: much faster than cv2 full-res decode
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-i", video, "-vf", f"fps={rate},scale={W}:{OUT_H}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    fbytes = W * OUT_H * 3
    tmp = os.path.join(out_dir, "_render_tmp.mp4")
    final = os.path.join(out_dir, f"{sess}_chews.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{OUT_H}",
         "-r", rate, "-i", "-", "-i", video, "-map", "0:v", "-map", "1:a?", "-c:v", "h264_videotoolbox",
         "-b:v", "2500k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k",
         "-shortest", tmp], stdin=subprocess.PIPE)

    ids = {n: names.index(n) for n in ["chin", "nasion", "lip_up_in", "lip_lo_in", "jaw_l", "jaw_r",
                                        "mouth_l", "mouth_r", "chin_up"]}
    panel_h, flash = 150, 0
    flash_n = max(1, int(0.2 * fps))                    # chew flash lasts 0.2 s
    lo, hi = np.percentile(jaw, 1), np.percentile(jaw, 99)
    pad = 48                                            # left margin for the open / closed axis labels
    now_x = pad + int((W - pad) * PAST_S / (PAST_S + FUTURE_S))
    px_s = (W - pad) / (PAST_S + FUTURE_S)              # pixels per second
    y_top, y_bot = OUT_H - panel_h + 40, OUT_H - 12     # wave area
    yof = lambda v: (y_bot - (np.clip(v, lo, hi) - lo) / (hi - lo + 1e-9) * (y_bot - y_top)).astype(int)
    chew_y = yof(np.interp(chew_t, t_sig, jaw))         # chew dots sit on the wave at the chew time
    txt = lambda im, s_, xy, sc, c, th=1: cv2.putText(im, s_, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, c, th, cv2.LINE_AA)
    # The decode below is constant-rate (ffmpeg duplicates frames over camera drops, which keeps the
    # muxed audio in sync), so output frame i is shown at i/fps. Map it to the nearest real frame k
    # for landmarks / jaw trace; chew flashes go on the output frame nearest each chew time.
    chew_frame_idx = np.round(chew_t * fps).astype(int)
    chew_frames = set(chew_frame_idx.tolist())

    def real_frame(i):
        t_out = i / fps
        k = int(np.clip(np.searchsorted(t_sig, t_out), 0, len(t_sig) - 1))
        if k > 0 and abs(t_sig[k - 1] - t_out) < abs(t_sig[k] - t_out):
            k -= 1
        return k
    i = 0
    while True:
        buf = dec.stdout.read(fbytes)
        if len(buf) < fbytes:
            break
        img = np.frombuffer(buf, np.uint8).reshape(OUT_H, W, 3).copy()
        k = real_frame(i)
        chin_xy = None
        if k < len(pts) and np.isfinite(pts[k, 0, 0]):
            P = (pts[k, :, :2] * [W, OUT_H]).astype(int)
            chin_xy = tuple(P[ids["chin"]])
            cv2.line(img, tuple(P[ids["nasion"]]), tuple(P[ids["chin"]]), (0, 200, 255), 1, cv2.LINE_AA)
            for n in ["jaw_l", "chin_up", "jaw_r"]:
                cv2.circle(img, tuple(P[ids[n]]), 2, (0, 255, 0), -1, cv2.LINE_AA)
            for n in ["lip_up_in", "lip_lo_in", "mouth_l", "mouth_r"]:
                cv2.circle(img, tuple(P[ids[n]]), 2, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(P[ids["chin"]]), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(P[ids["nasion"]]), 3, (0, 200, 255), -1, cv2.LINE_AA)
        if i in chew_frames:
            flash = flash_n
        ti = i / fps                                    # display time of this output frame
        n_done = int(np.searchsorted(chew_t, ti, side="right"))
        is_bite = np.any(np.abs(bites - ti) < 0.2)

        # face legend (bottom-left of the picture, above the panel)
        ly = OUT_H - panel_h - 12
        cv2.circle(img, (16, ly - 4), 5, (0, 0, 255), -1, cv2.LINE_AA)
        txt(img, "chin", (26, ly), 0.45, (255, 255, 255))
        cv2.circle(img, (72, ly - 4), 3, (0, 200, 255), -1, cv2.LINE_AA)
        txt(img, "top of nose  (line between them stretches when the mouth opens)", (80, ly), 0.45, (255, 255, 255))

        # wave panel: past 4 s | now | next 2 s
        ov = img.copy()
        cv2.rectangle(ov, (0, OUT_H - panel_h), (W, OUT_H), (20, 20, 20), -1)
        img = cv2.addWeighted(ov, 0.88, img, 0.12, 0)
        txt(img, "jaw movement (chin-to-nose distance + mouth opening, filtered to the chewing rhythm)",
            (8, OUT_H - panel_h + 16), 0.42, (230, 230, 230))
        cv2.circle(img, (12, OUT_H - panel_h + 29), 5, (60, 60, 255), -1, cv2.LINE_AA)
        txt(img, "= detected chew (jaw closing, teeth meet)    green wave = chewing bout, grey = not chewing",
            (22, OUT_H - panel_h + 33), 0.42, (230, 230, 230))
        txt(img, "open", (6, y_top + 8), 0.4, (200, 200, 200))
        txt(img, "closed", (2, y_bot), 0.4, (200, 200, 200))
        cv2.arrowedLine(img, (22, y_top + 30), (22, y_top + 14), (200, 200, 200), 1, tipLength=0.4)
        cv2.arrowedLine(img, (22, y_bot - 28), (22, y_bot - 12), (200, 200, 200), 1, tipLength=0.4)
        a = int(np.searchsorted(t_sig, ti - PAST_S)); b = int(np.searchsorted(t_sig, ti + FUTURE_S))
        if b - a > 1:
            xs = (now_x + (t_sig[a:b] - ti) * px_s).astype(int)
            ys = yof(jaw[a:b])
            for m in range(1, len(xs)):
                c = (120, 220, 120) if chewing[a + m] else (150, 150, 150)
                if a + m > k: c = tuple(int(v * 0.55) for v in c)   # future part dimmer
                cv2.line(img, (xs[m - 1], ys[m - 1]), (xs[m], ys[m]), c, 2, cv2.LINE_AA)
        sel = np.nonzero((chew_t > ti - PAST_S) & (chew_t < ti + FUTURE_S))[0]
        for j in sel:
            x = int(now_x + (chew_t[j] - ti) * px_s)
            cv2.circle(img, (x, int(chew_y[j])), 6 if chew_t[j] <= ti else 4, (60, 60, 255), -1, cv2.LINE_AA)
        cv2.line(img, (now_x, OUT_H - panel_h + 40), (now_x, OUT_H - 4), (255, 255, 255), 1, cv2.LINE_AA)
        txt(img, "now", (now_x - 14, OUT_H - panel_h + 52), 0.4, (255, 255, 255))
        txt(img, "-4 s", (pad, OUT_H - 2), 0.35, (170, 170, 170))
        txt(img, "+2 s", (W - 34, OUT_H - 2), 0.35, (170, 170, 170))
        cv2.putText(img, f"{sess}  t={ti:6.1f}s  chews: {n_done}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        state = "CHEWING" if k < len(chewing) and chewing[k] else ""
        cv2.putText(img, state, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 220, 120), 2, cv2.LINE_AA)
        if flash > 0:   # chew: red tint over the whole picture (fading) + a big CHEW just below the chin
            pic = img[:OUT_H - panel_h]
            red = np.empty_like(pic); red[:] = (30, 30, 235)
            a = 0.38 * flash / flash_n
            pic[:] = cv2.addWeighted(red, a, pic, 1 - a, 0)
            (tw, th), _ = cv2.getTextSize("CHEW", cv2.FONT_HERSHEY_DUPLEX, 1.6, 4)
            cx, cy = chin_xy if chin_xy else (W // 2, (OUT_H - panel_h) // 2)
            x0 = int(np.clip(cx - tw // 2, 6, W - tw - 6)); y0 = int(np.clip(cy + th + 28, th + 6, OUT_H - panel_h - 40))
            cv2.putText(img, "CHEW", (x0, y0), cv2.FONT_HERSHEY_DUPLEX, 1.6, (0, 0, 0), 9, cv2.LINE_AA)
            cv2.putText(img, "CHEW", (x0, y0), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 4, cv2.LINE_AA)
            flash -= 1
        if is_bite:
            cv2.putText(img, "BITE", (W - 150, 90), cv2.FONT_HERSHEY_DUPLEX, 1.1, (200, 80, 160), 3, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
        i += 1
    dec.stdout.close(); dec.wait()
    ff.stdin.close(); ff.wait()
    os.replace(tmp, final)
    return final


if __name__ == "__main__":
    from multiprocessing import Pool
    sys.path.insert(0, HERE)
    from run_extract_all import OUT, list_videos
    args = sys.argv[1:]
    force = "--force" in args            # re-render the named sessions even if an mp4 exists (atomic replace)
    only = set(a for a in args if a != "--force")
    jobs = [(s, v, os.path.join(OUT, s)) for s, v in sorted(list_videos().items())
            if (not only or s in only) and os.path.exists(os.path.join(OUT, s, "chews.csv"))
            and (force and only or not os.path.exists(os.path.join(OUT, s, f"{s}_chews.mp4")))]
    print(f"rendering {len(jobs)} videos", flush=True)
    with Pool(4) as p:
        for r in p.starmap(render, jobs):
            print("wrote", os.path.relpath(r, HERE), flush=True)

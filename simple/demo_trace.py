"""
Print the state of one track frame by frame, to follow ExSort.step by hand.

Run from the repo root:  python simple/demo_trace.py

Story: one worker walks to the right at 25 FPS.
  frames 1-5    detected, score 0.8
  frames 6-12   no detection, glare on the head (lamp)
  frames 13-15  detected again, score 0.8
  frames 16-18  no detection, NO glare
  frames 19-20  detected, score 0.4 (low score)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exsort_simple as simple   # noqa: E402

W, H, FPS = 1920, 1080, 25


def worker_box(frame):
    x1 = 400 + 6 * frame          # moves 6 px per frame
    return [x1, 300, x1 + 120, 600]


def head_glare(frame):
    x1, y1, x2, y2 = worker_box(frame)
    mask = np.zeros((512, 512), bool)
    cx, cy = int((x1 + x2) / 2 * 512 / W), int((y1 + 20) * 512 / H)
    mask[cy - 3:cy + 3, cx - 3:cx + 3] = True
    return mask


def frame_input(frame):
    if frame <= 5 or 13 <= frame <= 15:
        return [worker_box(frame) + [0.8]], None
    if 6 <= frame <= 12:
        return [], head_glare(frame)
    if 16 <= frame <= 18:
        return [], None
    return [worker_box(frame) + [0.4]], None


tracker = simple.ExSort(FPS, **simple.PARAMS)
print("frame | det   | glare | confirmed | credible_hits | unexplained | since_update | output")
for f in range(1, 21):
    rows, mask = frame_input(f)
    dets = [dict(box=np.array([(r[0] + r[2]) / 2 / W, (r[1] + r[3]) / 2 / H,
                               (r[2] - r[0]) / W, (r[3] - r[1]) / H], np.float32), conf=r[4]) for r in rows]
    out = tracker.step(dets, W, H, sat=mask)
    t = tracker.tracks[0]
    shown = "id %d %s" % (t.id, "(predicted box)" if t.missed() else "(Kalman box)") if t in out else "-"
    print(f"{f:5d} | {rows[0][4] if rows else '-':5} | {str(t.glare):5} | {str(tracker.confirmed(t)):9} | "
          f"{t.credible_hits:13d} | {t.unexplained:11d} | {t.kf.time_since_update:12d} | {shown}")

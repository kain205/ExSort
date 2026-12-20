"""
Check that simple/exsort_simple.py gives the same output as the repo.

Run from the repo root:  python simple/check_same.py

Test 1: random synthetic sequences (people walking, missed detections, glare,
        low scores, false boxes). Both trackers get the same frames and must
        return the same IDs and the same boxes in every frame.
Test 2: one synthetic sequence is written as a cache, replayed by the repo
        runner (runner.track_one), and compared line by line with run_sequence().
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "simple"))

import exsort_simple as simple                       # noqa: E402
from exsort.api import create_tracker                 # noqa: E402
from exsort.io import read, save, sha                 # noqa: E402
from exsort import runner                             # noqa: E402

CONFIG = read(ROOT / "configs/final.json")
assert CONFIG["params"] == simple.PARAMS, "PARAMS in exsort_simple.py differ from configs/final.json"


def make_sequence(rng, n_frames, W, H):
    """Returns a list of (detections, mask). detections: float32 rows [x1, y1, x2, y2, score]."""
    people = []
    for _ in range(rng.integers(1, 6)):
        h = rng.uniform(80, 400)
        people.append(dict(x=rng.uniform(0, W), y=rng.uniform(h, H), w=h * rng.uniform(0.3, 0.5), h=h,
                           vx=rng.normal(0, 4), vy=rng.normal(0, 1),
                           start=rng.integers(0, n_frames // 2), end=rng.integers(n_frames // 2, n_frames)))
    lamps = [(rng.uniform(0, W), rng.uniform(0, H)) for _ in range(rng.integers(0, 3))]
    frames = []
    gaps = {}
    for k in range(n_frames):
        rows = []
        mask = np.zeros((512, 512), bool)
        for i, p in enumerate(people):
            if not p["start"] <= k <= p["end"]:
                continue
            p["x"] += p["vx"] + rng.normal(0, 1)
            p["y"] += p["vy"] + rng.normal(0, 0.5)
            x1, y1 = p["x"] - p["w"] / 2, p["y"] - p["h"]
            x2, y2 = x1 + p["w"], p["y"]
            # glare at the head, sometimes
            if rng.random() < 0.15:
                cx, cy = int((x1 + x2) / 2 * 512 / W), int((y1 + 0.1 * p["h"]) * 512 / H)
                mask[max(0, cy - 4):max(0, cy + 4), max(0, cx - 4):max(0, cx + 4)] = True
            # runs of missed detections
            if gaps.get(i, 0) > 0:
                gaps[i] -= 1
                continue
            if rng.random() < 0.05:
                gaps[i] = rng.integers(1, 40)
                continue
            score = rng.choice([rng.uniform(0.6, 0.95), rng.uniform(0.1, 0.6), rng.uniform(0.001, 0.1)],
                               p=[0.7, 0.25, 0.05])
            jitter = rng.normal(0, 3, 4)
            rows.append([x1 + jitter[0], y1 + jitter[1], x2 + jitter[2], y2 + jitter[3], score])
            if rng.random() < 0.05:                    # duplicate box, NMS should remove it
                rows.append([x1 + 5, y1 + 5, x2 + 5, y2 + 5, score * 0.9])
        for lx, ly in lamps:                           # static false boxes on a lamp
            mask[int(ly * 512 / H) % 512, int(lx * 512 / W) % 512] = True
            if rng.random() < 0.3:
                rows.append([lx - 20, ly - 60, lx + 20, ly + 60, rng.uniform(0.1, 0.7)])
        frames.append((np.asarray(rows, np.float32).reshape(-1, 5), mask))
    return frames


def to_step_input(rows, W, H):
    """Same conversion as runner.track_one: cache row -> dict(box, conf)."""
    dets = []
    for r in rows:
        if r[4] < CONFIG["params"]["DET"]:
            continue
        x1, y1, x2, y2 = r[:4]
        dets.append(dict(box=np.array([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H],
                                      np.float32), conf=float(r[4])))
    return dets


def test_trackers(n_sequences=200):
    rng = np.random.default_rng(20261202)
    frames_total = boxes_total = coasted = 0
    for s in range(n_sequences):
        W, H = 2688, 1520
        fps = float(rng.choice([19, 20, 21, 22, 25]))
        frames = make_sequence(rng, int(rng.integers(50, 400)), W, H)
        repo = create_tracker(CONFIG, fps=fps)
        mine = simple.ExSort(fps, **simple.PARAMS)
        for k, (rows, mask) in enumerate(frames):
            dets = to_step_input(rows, W, H)
            a = repo.step(dets, W, H, sat=mask)
            b = mine.step(dets, W, H, sat=mask)
            ids_a, ids_b = [t.id for t in a], [t.id for t in b]
            assert ids_a == ids_b, f"sequence {s} frame {k + 1}: ids {ids_a} != {ids_b}"
            for ta, tb in zip(a, b):
                assert np.array_equal(ta.out_box(), tb.out_box()), f"sequence {s} frame {k + 1}: box differs"
            boxes_total += len(a)
            coasted += sum(t.missed() for t in a)
            frames_total += 1
    print(f"Test 1 OK: {n_sequences} sequences, {frames_total} frames, {boxes_total} output boxes "
          f"({coasted} predicted boxes under glare) are identical.")


def test_runner():
    rng = np.random.default_rng(7)
    W, H, fps, name = 2688, 1520, 25.0, "seq"
    frames = make_sequence(rng, 1200, W, H)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        folder = tmp / "cache" / name
        folder.mkdir(parents=True)
        blocks = []
        for start in range(0, len(frames), 512):
            part = frames[start:start + 512]
            offsets = np.cumsum([0] + [len(r) for r, _ in part]).astype(np.int64)
            dets = np.concatenate([r for r, _ in part]).astype(np.float32).reshape(-1, 5)
            masks = np.stack([np.packbits(m.reshape(-1)) for _, m in part])
            path = folder / f"block_{start:06d}.npz"
            np.savez(path, offsets=offsets, detections=dets, masks=masks)
            blocks.append(dict(start=start, end=start + len(part), file=path.name, sha256=sha(path)))
        save(folder / "index.json", dict(blocks=blocks))
        manifest = dict(role="test", data_root=str(tmp),
                        sequences={name: dict(split="test", width=W, height=H, frames=len(frames), fps=fps)})
        runner.track_one((manifest, tmp / "cache", CONFIG, tmp / "out", name, "check"))
        repo_lines = (tmp / "out/trackers/exsort/data" / f"{name}.txt").read_text().splitlines(True)
    my_lines = simple.run_sequence(frames, W, H, fps, decimals=4)
    assert repo_lines == my_lines, "runner output differs"
    print(f"Test 2 OK: runner.track_one and run_sequence wrote the same {len(my_lines)} MOT lines.")


if __name__ == "__main__":
    test_trackers()
    test_runner()

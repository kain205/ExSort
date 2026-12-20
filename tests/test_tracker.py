"""python -m unittest discover -s tests -v"""
import hashlib
from pathlib import Path
import unittest
import numpy as np
from exsort import demo
from exsort.tracker import PARAMS, create_tracker, glare_mask

ROOT = Path(__file__).resolve().parents[1]
EMPTY = np.zeros((512, 512), bool)
GLARE = EMPTY.copy()
GLARE[160, 256] = True  # inside the head band of the box [.5, .5, .2, .4] on a 512 x 512 image


class TrackerTests(unittest.TestCase):
    def test_replay_130_matches_the_original_ocsort_code(self):
        # Hash of the same lines from the tracker built on the original OC-SORT files (before the one-file rewrite).
        path = ROOT/"demo_data/130_sequence_14q.npz"
        replay = demo.Replay(path)
        with np.load(path) as z:
            W, H = int(z["width"]), int(z["height"])
        model = create_tracker(replay.fps)
        lines = []
        for k in range(1, replay.frames + 1):
            for i, x, y, w, h, pred in demo.track_frame(model, *replay.get(k), W, H, PARAMS["DET"]):
                lines.append(f"{k},{i},{x:.4f},{y:.4f},{w:.4f},{h:.4f},{int(pred)}\n")
        self.assertEqual(hashlib.sha256("".join(lines).encode()).hexdigest(),
                         "6fd6cd9462a05b051ba2a7e0acabdb6ccdf951d97bd9b5ae19edd3e64d7f7909")

    def test_glare_mask_and_fps(self):
        self.assertGreater(glare_mask(np.full((20, 20, 3), 255, np.uint8)).sum(), 0)
        self.assertEqual(glare_mask(np.zeros((20, 20, 3), np.uint8)).sum(), 0)
        with self.assertRaisesRegex(ValueError, "positive sequence FPS"):
            create_tracker(0)

    def test_unique_and_ambiguous_recovery(self):
        det = lambda *xs: [dict(box=np.array([x, .5, .1, .4], np.float32), conf=.9) for x in xs]
        # A new track confirmed next to one lost track takes its ID.
        model = create_tracker(22)
        for xs in [(.30,), (.30,), (.30,), (.30, .45), (.45,), (.45,)]:
            out = model.step(det(*xs), 512, 512, EMPTY)
        self.assertEqual([(t.id, t.kf.time_since_update) for t in out], [(1, 0)])
        self.assertEqual(len(model.tracks), 1)
        # A lost track blocks a new track at a nearby position.
        model.step([], 512, 512, EMPTY)
        model.step(det(.52), 512, 512, EMPTY)
        self.assertEqual([t.id for t in model.tracks], [1])
        # With two lost candidates the new track keeps its own ID.
        model = create_tracker(22)
        for xs in [(.2, .6), (.2, .6), (.2, .6), (.2, .6, .4), (.4,), (.4,)]:
            out = model.step(det(*xs), 512, 512, EMPTY)
        self.assertEqual([(t.id, t.kf.time_since_update) for t in out], [(3, 0)])
        self.assertEqual(sorted(t.id for t in model.tracks), [1, 2, 3])

    def test_glare_output_limit_and_memory(self):
        rows = [dict(box=[.5, .5, .2, .4], conf=.9)]
        limit = PARAMS["GLARE_COAST_SECONDS"]
        for fps in (19, 22, 25):
            with self.subTest(fps=fps):
                model = create_tracker(fps)
                for _ in range(3):
                    model.step(rows, 512, 512, EMPTY)
                # One clock from the last match; a box is reported only in glare frames.
                for age in range(1, int(2 * limit * fps) + 2):
                    has_glare = age % 3 != 0
                    out = model.step([], 512, 512, GLARE if has_glare else EMPTY)
                    self.assertEqual([t.id for t in out], [1] if has_glare and age <= limit * fps else [])
                    self.assertEqual([t.id for t in model.tracks], [1])
                out = model.step(rows, 512, 512, EMPTY)
                self.assertEqual([t.id for t in out], [1])

    def test_credibility_rules(self):
        det = lambda conf: [dict(box=[.5, .5, .2, .4], conf=conf)]
        fps = 20
        # Confirmation counts only credible detections (score >= INIT): 0.9, 0.4, 0.4 is not enough.
        model = create_tracker(fps)
        outs = [model.step(det(c), 512, 512, EMPTY) for c in (.9, .4, .4, .9, .9)]
        self.assertEqual([len(o) for o in outs], [0, 0, 0, 0, 1])
        # A detection below INIT cannot start a track.
        model = create_tracker(fps)
        model.step(det(.5), 512, 512, EMPTY)
        self.assertEqual(model.tracks, [])
        # A glare box needs a credible mean score of the matched detections; there is no output without glare.
        for scores, coasts in [((.9, .9, .9), True), ((.9, .7, .7) + (.3,) * 6, False)]:
            with self.subTest(scores=scores):
                model = create_tracker(fps)
                for c in scores:
                    model.step(det(c), 512, 512, EMPTY)
                out = model.step([], 512, 512, GLARE)
                self.assertEqual([t.id for t in out], [1] if coasts else [])
                self.assertEqual(model.step([], 512, 512, EMPTY), [])
        # Low-score matches keep the track alive, but its box stops after MAX_AGE frames without a credible match.
        model = create_tracker(fps)
        for _ in range(3):
            model.step(det(.9), 512, 512, EMPTY)
        max_age = PARAMS["MAX_AGE"]
        for k in range(1, max_age + 2):
            out = model.step(det(.3), 512, 512, EMPTY)
            self.assertEqual([t.id for t in out], [1] if k <= max_age else [])
        self.assertEqual([t.id for t in model.tracks], [1])
        out = model.step(det(.9), 512, 512, EMPTY)
        self.assertEqual([t.id for t in out], [1])


if __name__ == "__main__":
    unittest.main()

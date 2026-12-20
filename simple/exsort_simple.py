"""
Ex-Sort, short version for reading.

Same logic as the repo tracker (exsort/tracker.py + the parts of
exsort/vendor/ocsort it uses) with the values in configs/final.json.
Run simple/check_same.py to check that both give the same output.

Parts of this file:
  1. Parameters
  2. Glare mask                    (from exsort/cache.py)
  3. Box helpers                   (from exsort/geometry.py, exsort/tracker.py)
  4. Kalman filter with ORU        (from OC-SORT: ocsort.py, kalmanfilter.py)
  5. Track                         (from exsort/tracker.py)
  6. ExSort.step, one frame        (from exsort/tracker.py)
  7. Run one sequence              (from exsort/runner.py, track_one)

Boxes inside the tracker are pixels [x1, y1, x2, y2].
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. Parameters (configs/final.json)
# ---------------------------------------------------------------------------
PARAMS = dict(
    DET=0.1,                   # lowest score that can match a track
    INIT=0.6,                  # "credible" score: needed to start and confirm a track
    NMS=0.6,                   # IoU threshold of the tracker NMS
    IOU=0.3,                   # IoU threshold for matching
    MIN_HITS=3,                # credible matches needed to confirm a track
    MAX_AGE=120,               # frames of misses without glare before a track is deleted
    HEAD_FRACTION=0.25,        # top 25% of the box is checked for glare
    EV=0.9,                    # predicted box must still overlap the last matched box
    GLARE_COAST_SECONDS=1.0,   # max time a predicted box is shown under glare
)
MASK_SIZE = 512


# ---------------------------------------------------------------------------
# 2. Glare mask
# ---------------------------------------------------------------------------
def glare_mask(image_bgr):
    """512 x 512 boolean mask of saturated pixels. A fixed rule, nothing is learned.
    The repo stores it with np.packbits in the cache and unpacks it before tracking."""
    small = cv2.resize(image_bgr, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # very bright (V >= 235) and close to white (S <= 89)
    return (hsv[:, :, 2] >= 235) & (hsv[:, :, 1] <= 89)


# ---------------------------------------------------------------------------
# 3. Box helpers
# ---------------------------------------------------------------------------
def norm_to_xyxy(box, W, H):
    """[cx, cy, w, h] divided by image size  ->  pixel [x1, y1, x2, y2]."""
    cx, cy, w, h = [float(v) for v in box[:4]]
    return np.array([cx * W - w * W * 0.5, cy * H - h * H * 0.5,
                     cx * W + w * W * 0.5, cy * H + h * H * 0.5], np.float32)


def xyxy_to_norm(xyxy, W, H):
    """Pixel [x1, y1, x2, y2]  ->  [cx, cy, w, h] divided by image size, clipped to the image."""
    x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
    x1 = max(0.0, min(float(W - 1), x1)); x2 = max(0.0, min(float(W - 1), x2))
    y1 = max(0.0, min(float(H - 1), y1)); y2 = max(0.0, min(float(H - 1), y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    w = max(1.0, x2 - x1) / float(W)
    h = max(1.0, y2 - y1) / float(H)
    return np.array([((x1 + x2) * 0.5) / W, ((y1 + y2) * 0.5) / H, w, h], np.float32)


def iou_matrix(boxes1, boxes2):
    """IoU of every box in boxes1 with every box in boxes2 (rows x columns)."""
    b2 = np.expand_dims(boxes2, 0)
    b1 = np.expand_dims(boxes1, 1)
    xx1 = np.maximum(b1[..., 0], b2[..., 0])
    yy1 = np.maximum(b1[..., 1], b2[..., 1])
    xx2 = np.minimum(b1[..., 2], b2[..., 2])
    yy2 = np.minimum(b1[..., 3], b2[..., 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    area2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    return inter / (area1 + area2 - inter)


def iou(a, b):
    return float(iou_matrix(np.asarray(a, np.float32)[None], np.asarray(b, np.float32)[None])[0, 0])


def iom(a, b):
    """Intersection over the area of the SMALLER box. Used to block a second track on one person."""
    a, b = np.asarray(a), np.asarray(b)
    inter = float(np.prod(np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0.)))
    area = min(float(np.prod(np.maximum(a[2:] - a[:2], 0.))), float(np.prod(np.maximum(b[2:] - b[:2], 0.))))
    return inter / max(area, np.finfo(float).eps)


def near(box, ref, iou_threshold):
    """Axis gate: are the two box centres close?
    rho = (1 - IOU) / (1 + IOU) is the shift (as a share of the box side) at which two
    boxes of the same size drop below the IoU threshold. IOU = 0.3 gives rho = 0.54."""
    rho = (1.0 - iou_threshold) / (1.0 + iou_threshold)
    shift = 0.5 * (box[:2] + box[2:4]) - 0.5 * (ref[:2] + ref[2:4])
    longest = max(box[2] - box[0], box[3] - box[1], ref[2] - ref[0], ref[3] - ref[1], 1.0)
    return float(np.hypot(*shift)) < rho * longest


def nms_keep(dets, threshold):
    """Greedy NMS: take boxes from high to low score, drop a box that overlaps a kept box
    by more than the threshold. Returns kept row numbers in increasing order."""
    if len(dets) <= 1:
        return list(range(len(dets)))
    keep = []
    for i in np.argsort(-dets[:, 4]):
        if all(iou_matrix(dets[i:i + 1, :4], dets[j:j + 1, :4])[0, 0] <= threshold for j in keep):
            keep.append(int(i))
    return sorted(keep)


def glare_in_head_band(mask, box, W, H, head_fraction):
    """True if at least one glare pixel lies in the top head_fraction of the box.
    The box is in image pixels, the mask is 512 x 512, so the box is scaled first."""
    x1, y1, x2, y2 = box
    height = y2 - y1
    if x2 - x1 <= 1 or height <= 1:
        return False
    sx, sy = MASK_SIZE / W, MASK_SIZE / H
    left, right = int(max(0, x1 * sx)), int(min(MASK_SIZE, np.ceil(x2 * sx)))
    top = int(max(0, y1 * sy))
    bottom = int(min(MASK_SIZE, np.ceil((y1 + head_fraction * height) * sy)))
    if right <= left or bottom <= top:
        return False
    return bool(mask[top:bottom, left:right].any())


def hungarian(cost):
    """Best one-to-one pairs (row, column) with the lowest total cost.
    Same as linear_assignment in the OC-SORT code: lap.lapjv, scipy if lap is missing."""
    try:
        import lap
        _, x, y = lap.lapjv(cost, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost)
        return np.array(list(zip(x, y)))


# ---------------------------------------------------------------------------
# 4. Kalman filter of OC-SORT, with ORU
# ---------------------------------------------------------------------------
def box_to_z(box):
    """[x1, y1, x2, y2] -> z = [cx, cy, area, ratio] as a 4 x 1 column."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = box[0] + w / 2.0
    y = box[1] + h / 2.0
    s = w * h
    r = w / float(h + 1e-6)
    return np.array([x, y, s, r]).reshape((4, 1))


def z_to_box(x):
    """State [cx, cy, area, ratio, ...] -> [[x1, y1, x2, y2]]."""
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]).reshape((1, 4))


class BoxKalman:
    """Constant speed model, state x = [cx, cy, area, ratio, v_cx, v_cy, v_area].
    The ratio has no speed: a person keeps the same shape."""

    def __init__(self, box):
        self.F = np.eye(7, dtype=int)            # next state = state + speed
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1
        self.H = np.eye(4, 7, dtype=int)         # we only measure [cx, cy, area, ratio]
        self.R = np.eye(4)                       # measurement noise
        self.R[2:, 2:] *= 10.0
        self.P = np.eye(7)                       # uncertainty of the state
        self.P[4:, 4:] *= 1000.0                 # speed is unknown at the start
        self.P *= 10.0
        self.Q = np.eye(7)                       # process noise
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.x = np.zeros((7, 1))
        self.x[:4] = box_to_z(box)               # start at the first box, speed 0

        self.time_since_update = 0   # frames since the last real match
        self.hits = 0                # number of real matches (any score)
        self.observed = False
        self.saved = None            # state saved at the first missed frame (for ORU)
        self.last_z = None           # last observation
        self.misses = 0              # missed frames since last_z

    def _predict(self):
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

    def _update(self, z):
        y = z - np.dot(self.H, self.x)                 # measurement - prediction
        PHT = np.dot(self.P, self.H.T)
        S = np.dot(self.H, PHT) + self.R
        K = np.dot(PHT, np.linalg.inv(S))              # Kalman gain
        self.x = self.x + np.dot(K, y)
        I_KH = np.eye(7) - np.dot(K, self.H)
        self.P = np.dot(np.dot(I_KH, self.P), I_KH.T) + np.dot(np.dot(K, self.R), K.T)

    def predict(self):
        if self.x[6] + self.x[2] <= 0:   # area would go below 0: stop the area speed
            self.x[6] *= 0.0
        self._predict()
        self.time_since_update += 1
        return z_to_box(self.x)

    def update(self, box):
        """box = matched detection, or None when the track has no detection this frame."""
        if box is None:
            if self.observed:
                self.saved = (self.x.copy(), self.P.copy())
            self.observed = False
            self.misses += 1
            return
        z = box_to_z(box)
        if not self.observed and self.saved is not None:
            self._re_update(z)           # the track is found again after a gap: ORU
        else:
            self.last_z = z
        self.observed = True
        self._update(z)
        self.time_since_update = 0
        self.hits += 1

    def _re_update(self, z):
        """ORU. During the gap the filter only predicted, so its speed may be wrong.
        Go back to the state saved at the first missed frame, draw a straight line
        from the last observation to the new one, and update the filter with one
        point of that line per missed frame. Then update() applies z as usual."""
        x1, y1, s1, r1 = (float(v) for v in np.asarray(self.last_z).reshape(-1))
        w1, h1 = np.sqrt(s1 * r1), np.sqrt(s1 / r1)
        x2, y2, s2, r2 = (float(v) for v in np.asarray(z).reshape(-1))
        w2, h2 = np.sqrt(s2 * r2), np.sqrt(s2 / r2)
        gap = self.misses + 1
        dx, dy, dw, dh = (x2 - x1) / gap, (y2 - y1) / gap, (w2 - w1) / gap, (h2 - h1) / gap
        self.x, self.P = self.saved
        for i in range(gap):
            w, h = w1 + (i + 1) * dw, h1 + (i + 1) * dh
            point = np.array([x1 + (i + 1) * dx, y1 + (i + 1) * dy, w * h, w / float(h)]).reshape((4, 1))
            self._update(point)
            if i != gap - 1:
                self._predict()
        self.last_z = point
        self.misses = 0


# ---------------------------------------------------------------------------
# 5. Track
# ---------------------------------------------------------------------------
class Track:
    def __init__(self, track_id, det, W, H):
        self.id = track_id
        self.kf = BoxKalman(det[:4])
        self.kf.update(det[:4])             # a new track is updated with its first box at once
        self.W, self.H = W, H
        self.box = det[:4].copy()           # last matched detection box
        self.credible_hits = 1              # a track always starts from a credible detection
        self.since_credible = 0             # frames since the last credible match
        self.score_sum, self.score_count = float(det[4]), 1
        self.unexplained = 0                # misses in a row that glare does not explain
        self.glare = False                  # this frame's miss is explained by glare
        self.seen = False                   # was confirmed in an earlier frame

    def missed(self):
        return self.kf.time_since_update > 0

    def predicted_box(self):
        return z_to_box(self.kf.x)[0][:4].astype(np.float32)

    def out_box(self):
        """Box to output: Kalman box after the update if matched, the prediction if missed."""
        box = z_to_box(self.kf.x)[0][:4]
        if not self.missed():
            box = box.astype(np.float32)    # same rounding as the published results
        return xyxy_to_norm(box, self.W, self.H)

    def update(self, det, credible_score):
        self.kf.update(det[:4])
        self.box = det[:4].copy()
        self.unexplained, self.glare = 0, False
        self.score_sum += float(det[4])
        self.score_count += 1
        if det[4] >= credible_score:        # only credible detections count for confirmation
            self.since_credible = 0
            self.credible_hits += 1


# ---------------------------------------------------------------------------
# 6. Ex-Sort
# ---------------------------------------------------------------------------
class ExSort:
    def __init__(self, fps, *, DET, INIT, NMS, IOU, MIN_HITS, MAX_AGE,
                 HEAD_FRACTION, EV, GLARE_COAST_SECONDS):
        self.det_score, self.credible_score = DET, INIT
        self.nms, self.iou = NMS, IOU
        self.min_hits, self.max_age = MIN_HITS, MAX_AGE
        self.head_fraction, self.ev = HEAD_FRACTION, EV
        self.glare_coast_frames = GLARE_COAST_SECONDS * fps    # seconds -> frames
        self.tracks, self.last_id, self.frame = [], 0, 0

    def confirmed(self, track):
        return track.credible_hits >= self.min_hits

    def lost_track_claims(self, box, track):
        """A lost track owns a box that is near its predicted box or its last matched box."""
        return near(box, track.predicted_box(), self.iou) or near(box, track.box, self.iou)

    def claims(self, box, track):
        """Does this track already cover the box? Then no new track starts there."""
        if track.missed():
            return self.lost_track_claims(box, track)
        return iom(box, track.box) >= self.iou

    def match(self, dets, free_dets, track_idx, predicted):
        """Hungarian on IoU, two rounds.
        Round 1: detections vs predicted boxes.
        Round 2: what is left vs the last matched boxes (OC-SORT). This helps when the
        prediction drifted away, e.g. the person stopped while hidden.
        Returns the detections and tracks still unmatched."""
        for use_last_box in (False, True):
            if not free_dets or not track_idx:
                break
            refs = np.asarray([self.tracks[i].box if use_last_box else predicted[i]
                               for i in track_idx], np.float32)
            overlap = iou_matrix(dets[free_dets, :4], refs)
            pairs = []
            if (overlap >= self.iou).any():
                pairs = [(int(d), int(t)) for d, t in hungarian(-overlap) if overlap[d, t] >= self.iou]
            for d, t in pairs:
                self.tracks[track_idx[t]].update(dets[free_dets[d]], self.credible_score)
            matched_d, matched_t = {d for d, _ in pairs}, {t for _, t in pairs}
            free_dets = [x for k, x in enumerate(free_dets) if k not in matched_d]
            track_idx = [x for k, x in enumerate(track_idx) if k not in matched_t]
        return free_dets, track_idx

    def coasts(self, track):
        """A confirmed track with no detection is shown with its predicted box only if ALL hold:
        glare in the head band now, mean matched score is credible, the prediction has not
        moved away from the last matched box, and at most GLARE_COAST_SECONDS since the last match."""
        return (track.glare
                and track.score_sum / track.score_count >= self.credible_score
                and iou(track.predicted_box(), track.box) >= self.ev
                and track.kf.time_since_update <= self.glare_coast_frames)

    def recover_ids(self):
        """A track that has just reached MIN_HITS matches takes the ID of a lost confirmed
        track if exactly one lost track is near it. With 0 or 2+ candidates it keeps its new ID."""
        if self.frame <= self.min_hits:
            return
        replaced = set()
        new_tracks = [t for t in self.tracks
                      if t.kf.hits == self.min_hits and not t.missed() and not t.seen]
        for new in new_tracks:
            candidates = [old for old in self.tracks
                          if old is not new and id(old) not in replaced
                          and old.seen and old.missed() and self.lost_track_claims(new.box, old)]
            if len(candidates) == 1:
                new.id = candidates[0].id
                replaced.add(id(candidates[0]))
        if replaced:
            self.tracks = [t for t in self.tracks if id(t) not in replaced]

    def step(self, dets, W, H, sat=None):
        """One frame. Call it for every frame, also frames with no detection.
        dets: list of dict(box=[cx, cy, w, h] divided by W and H, conf=score)
        sat:  512 x 512 boolean glare mask of this frame
        Returns the tracks to output in this frame."""
        self.frame += 1

        # 1. Keep detections with score >= DET, then NMS.
        rows = [list(norm_to_xyxy(d['box'], W, H)) + [d['conf']]
                for d in dets if d['conf'] >= self.det_score]
        dets = np.asarray(rows, np.float32).reshape(-1, 5)
        dets = dets[nms_keep(dets, self.nms)]

        # 2. Kalman prediction for every track.
        for t in self.tracks:
            t.since_credible += 1
        predicted = np.asarray([t.kf.predict()[0][:4] for t in self.tracks], np.float32).reshape(-1, 4)

        # 3. Matching. Confirmed tracks first, so they get the detections before new tracks.
        #    All detections (score >= DET) are in one pass, low scores included.
        free_dets = list(range(len(dets)))
        confirmed = [i for i, t in enumerate(self.tracks) if self.confirmed(t)]
        tentative = [i for i, t in enumerate(self.tracks) if not self.confirmed(t)]
        free_dets, missed_confirmed = self.match(dets, free_dets, confirmed, predicted)
        free_dets, missed_tentative = self.match(dets, free_dets, tentative, predicted)

        # 4. Tracks with no detection. MAIN IDEA OF EX-SORT:
        #    if glare touches the head band of a confirmed track, the miss is "explained"
        #    and does not count toward deletion.
        for i in missed_confirmed + missed_tentative:
            t = self.tracks[i]
            t.kf.update(None)
            t.glare = (sat is not None and self.confirmed(t)
                       and glare_in_head_band(sat, t.predicted_box(), W, H, self.head_fraction))
            if not t.glare:
                t.unexplained += 1
        # tentative tracks are deleted at the first miss,
        # any track is deleted after more than MAX_AGE unexplained misses
        self.tracks = [t for t in self.tracks
                       if (self.confirmed(t) or not t.missed()) and t.unexplained <= self.max_age]

        # 5. New tracks: only from credible detections that no track already covers.
        for d in free_dets:
            det = dets[d]
            if det[4] < self.credible_score or any(self.claims(det[:4], t) for t in self.tracks):
                continue
            self.last_id += 1
            self.tracks.append(Track(self.last_id, det, W, H))

        # 6. ID recovery.
        self.recover_ids()

        # 7. Output: confirmed tracks that were matched now, or that pass coasts().
        #    A track with no credible detection for more than MAX_AGE frames is not shown,
        #    but it stays in memory and keeps its ID.
        out = [t for t in self.tracks
               if self.confirmed(t) and t.since_credible <= self.max_age
               and (not t.missed() or self.coasts(t))]
        for t in self.tracks:
            if self.confirmed(t):
                t.seen = True
        return out


# ---------------------------------------------------------------------------
# 7. Run one sequence (what runner.track_one does for each frame)
# ---------------------------------------------------------------------------
def run_sequence(frames, W, H, fps, params=PARAMS, decimals=4):
    """frames: list of (detections, mask) in frame order.
       detections: array of rows [x1, y1, x2, y2, score] in pixels, as in the cache.
       mask: 512 x 512 boolean glare mask.
    Returns MOT lines: frame, id, x, y, w, h, 1, -1, -1, -1 (frame starts at 1).
    The repo writes 2 decimals for val and 4 for test."""
    tracker = ExSort(fps, **params)       # one new tracker per sequence
    lines = []
    for k, (det_rows, mask) in enumerate(frames):
        dets = []
        for r in det_rows:
            if r[4] < params["DET"]:
                continue
            x1, y1, x2, y2 = r[:4]
            dets.append(dict(box=np.array([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                                           (x2 - x1) / W, (y2 - y1) / H], np.float32),
                             conf=float(r[4])))
        for t in tracker.step(dets, W, H, sat=mask):
            x1, y1, x2, y2 = norm_to_xyxy(t.out_box(), W, H)
            values = (max(0., x1), max(0., y1), max(1., x2 - x1), max(1., y2 - y1))
            lines.append(f"{k + 1},{t.id}," + ",".join(f"{v:.{decimals}f}" for v in values) + ",1,-1,-1,-1\n")
    return lines

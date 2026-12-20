"""Ex-Sort: tracker IoU + "mất detection được glare giải thích". TOÀN BỘ phương pháp nằm trong file này.

Ý tưởng chính: thợ mỏ đeo đèn trên mũ. Khi đèn rọi vào camera, vùng đầu bị cháy sáng và detector
mất người đó. Tracker thường đếm frame mất đó là "già đi" rồi xoá track, người xuất hiện lại sẽ
mang ID mới. Ex-Sort nhìn mask glare: nếu vùng đầu của box dự đoán có pixel cháy sáng, frame mất
được "giải thích" và KHÔNG tính vào tuổi của track, và trong tối đa 1 giây vẫn vẽ box dự đoán.

Mỗi frame (ExSort.step) gồm 7 bước:
  1. Lọc detection: giữ score >= DET, rồi NMS.
  2. Dự đoán: Kalman (của OC-SORT) đoán box mới của mọi track.
  3. Ghép: Hungarian trên IoU, track confirmed trước, track tentative sau;
     mỗi lần hai vòng: so với box dự đoán, rồi so với box ghép cuối.
  4. Track bị mất: glare ở dải đầu -> mất "được giải thích", không tính tuổi.
     Track tentative mất là xoá ngay; track bị xoá khi mất không giải thích quá MAX_AGE frame.
  5. Track mới: chỉ từ detection đáng tin (score >= INIT) mà chưa track nào "giữ chỗ".
  6. Khôi phục ID: track mới vừa confirmed nhận lại ID của đúng một track cũ đang mất ở gần.
  7. Xuất: track confirmed ghép được ở frame này, hoặc đang mất nhưng thoả coasts().

Các phần của file:
  1. Tham số          4. Kalman + ORU (từ OC-SORT)
  2. Mask glare       5. Track
  3. Hàm box          6. ExSort.step: một frame

Trong tracker, box là pixel [x1, y1, x2, y2]. Kalman, ORU và cách ghép hai vòng lấy từ OC-SORT
(https://github.com/noahcao/OC_SORT, MIT), bộ lọc Kalman viết lại theo FilterPy (MIT), xem LICENSE.
"""
import cv2
import lap
import numpy as np


# ---------------------------------------------------------------------------
# 1. Tham số: giá trị cuối cùng của luận văn, chọn bằng SMAC3 (100 trial) trên tập val
# ---------------------------------------------------------------------------
PARAMS = dict(
    DET=0.1,                   # score thấp nhất được đem đi ghép với track
    INIT=0.6,                  # score "đáng tin": cần để tạo track mới và để confirm track
    NMS=0.6,                   # ngưỡng IoU của NMS trong tracker
    IOU=0.3,                   # ngưỡng IoU để ghép detection với track
    MIN_HITS=3,                # số lần ghép detection đáng tin để track được confirm (mới bắt đầu xuất)
    MAX_AGE=120,               # số frame mất KHÔNG được glare giải thích trước khi xoá track
    HEAD_FRACTION=0.25,        # dải đầu = 25% phía trên của box, nơi tìm glare
    EV=0.9,                    # box dự đoán phải còn trùng box ghép cuối (IoU >= EV) mới được vẽ khi mất
    GLARE_COAST_SECONDS=1.0,   # vẽ box dự đoán dưới glare tối đa 1 giây
)


def create_tracker(fps, **changes):
    """Mỗi sequence một tracker mới. fps (FPS thật của video) chỉ dùng để đổi GLARE_COAST_SECONDS ra số frame.
    changes: thay tham số để thử, ví dụ create_tracker(22, HEAD_FRACTION=0.5)."""
    if not fps > 0:
        raise ValueError("The glare output limit requires a positive sequence FPS")
    return ExSort(fps, **{**PARAMS, **changes})


# ---------------------------------------------------------------------------
# 2. Mask glare: luật cố định, không học gì
# ---------------------------------------------------------------------------
MASK_SIZE = 512


def glare_mask(image_bgr):
    """Mask bool 512 x 512: pixel rất sáng (V >= 235) và gần trắng (S <= 89) trong HSV.
    Ảnh được resize về 512 x 512 trước, nên mọi độ phân giải đều cho mask cùng cỡ."""
    small = cv2.resize(image_bgr, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 2] >= 235) & (hsv[:, :, 1] <= 89)


def glare_in_head_band(mask, box, W, H, head_fraction):
    """Có ít nhất một pixel glare trong dải đầu (head_fraction phía trên) của box không?
    Box tính bằng pixel ảnh W x H, mask là 512 x 512, nên đổi toạ độ box sang mask trước."""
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


# ---------------------------------------------------------------------------
# 3. Hàm box
# ---------------------------------------------------------------------------
def norm_box_to_xyxy(box, W, H):
    """[cx, cy, w, h] chia theo kích thước ảnh  ->  pixel [x1, y1, x2, y2]."""
    cx, cy, w, h = [float(v) for v in box[:4]]
    return np.array([cx * W - w * W * 0.5, cy * H - h * H * 0.5,
                     cx * W + w * W * 0.5, cy * H + h * H * 0.5], np.float32)


def xyxy_to_norm_box(xyxy, W, H):
    """Pixel [x1, y1, x2, y2]  ->  [cx, cy, w, h] chia theo kích thước ảnh, cắt trong khung ảnh."""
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
    """IoU = diện tích giao / diện tích hợp, của mọi box trong boxes1 với mọi box trong boxes2."""
    b1, b2 = np.expand_dims(boxes1, 1), np.expand_dims(boxes2, 0)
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
    """Giao / diện tích box NHỎ hơn. Một box nằm gọn trong box kia cho IoM = 1 dù IoU nhỏ,
    nên dùng để chặn việc tạo track thứ hai trên cùng một người (bước 5)."""
    a, b = np.asarray(a), np.asarray(b)
    inter = float(np.prod(np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0.)))
    area = min(float(np.prod(np.maximum(a[2:] - a[:2], 0.))), float(np.prod(np.maximum(b[2:] - b[:2], 0.))))
    return inter / max(area, np.finfo(float).eps)


def near(box, ref, iou_threshold):
    """Cổng khoảng cách: tâm hai box có gần nhau không?
    rho = (1 - IOU) / (1 + IOU) là độ lệch (tính theo cạnh box) mà hai box cùng cỡ rơi xuống dưới
    ngưỡng IoU. IOU = 0.3 cho rho = 0.54: box cạnh 100 px thì tâm phải cách dưới 54 px."""
    rho = (1.0 - iou_threshold) / (1.0 + iou_threshold)
    shift = 0.5 * (box[:2] + box[2:4]) - 0.5 * (ref[:2] + ref[2:4])
    longest = max(box[2] - box[0], box[3] - box[1], ref[2] - ref[0], ref[3] - ref[1], 1.0)
    return float(np.hypot(*shift)) < rho * longest


def nms_keep(dets, threshold):
    """NMS tham lam: duyệt box từ score cao xuống thấp, bỏ box trùng (IoU > threshold) với box đã giữ.
    Trả về chỉ số các dòng được giữ, theo thứ tự tăng dần."""
    if len(dets) <= 1:
        return list(range(len(dets)))
    keep = []
    for i in np.argsort(-dets[:, 4]):
        if all(iou_matrix(dets[i:i + 1, :4], dets[j:j + 1, :4])[0, 0] <= threshold for j in keep):
            keep.append(int(i))
    return sorted(keep)


def hungarian(cost):
    """Ghép một-một (hàng, cột) có tổng cost nhỏ nhất (thuật toán Jonker-Volgenant của thư viện lap)."""
    _, x, y = lap.lapjv(cost, extend_cost=True)
    return np.array([[y[i], i] for i in x if i >= 0])


# ---------------------------------------------------------------------------
# 4. Kalman của OC-SORT, có ORU
# ---------------------------------------------------------------------------
def box_to_z(box):
    """[x1, y1, x2, y2] -> quan sát z = [cx, cy, diện tích, tỉ lệ w/h], cột 4 x 1."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = box[0] + w / 2.0
    y = box[1] + h / 2.0
    s = w * h
    r = w / float(h + 1e-6)
    return np.array([x, y, s, r]).reshape((4, 1))


def z_to_box(x):
    """Trạng thái [cx, cy, diện tích, tỉ lệ, ...] -> [[x1, y1, x2, y2]]."""
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]).reshape((1, 4))


class BoxKalman:
    """Mô hình vận tốc không đổi. Trạng thái x = [cx, cy, diện tích, tỉ lệ, v_cx, v_cy, v_diện tích].
    Tỉ lệ w/h không có vận tốc: dáng người coi như không đổi."""

    def __init__(self, box):
        self.F = np.eye(7, dtype=int)            # chuyển trạng thái: vị trí mới = vị trí + vận tốc
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1
        self.H = np.eye(4, 7, dtype=int)         # chỉ đo được [cx, cy, diện tích, tỉ lệ]
        self.R = np.eye(4)                       # nhiễu đo
        self.R[2:, 2:] *= 10.0
        self.P = np.eye(7)                       # độ bất định của trạng thái
        self.P[4:, 4:] *= 1000.0                 # lúc đầu chưa biết vận tốc
        self.P *= 10.0
        self.Q = np.eye(7)                       # nhiễu chuyển động
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.x = np.zeros((7, 1))
        self.x[:4] = box_to_z(box)               # bắt đầu tại box đầu tiên, vận tốc 0

        self.time_since_update = 0   # số frame từ lần ghép thật gần nhất
        self.hits = 0                # số lần ghép thật (mọi mức score)
        self.observed = False        # frame trước có quan sát không
        self.saved = None            # trạng thái lưu ở frame mất đầu tiên (cho ORU)
        self.last_z = None           # quan sát gần nhất
        self.misses = 0              # số frame mất kể từ last_z

    def _predict(self):
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q      # dự đoán: bất định tăng

    def _update(self, z):
        y = z - np.dot(self.H, self.x)                 # sai lệch: quan sát - dự đoán
        PHT = np.dot(self.P, self.H.T)
        S = np.dot(self.H, PHT) + self.R
        K = np.dot(PHT, np.linalg.inv(S))              # Kalman gain: tin quan sát bao nhiêu
        self.x = self.x + np.dot(K, y)
        I_KH = np.eye(7) - np.dot(K, self.H)
        self.P = np.dot(np.dot(I_KH, self.P), I_KH.T) + np.dot(np.dot(K, self.R), K.T)  # bất định giảm

    def predict(self):
        if self.x[6] + self.x[2] <= 0:   # diện tích sắp âm: dừng vận tốc diện tích
            self.x[6] *= 0.0
        self._predict()
        self.time_since_update += 1
        return z_to_box(self.x)

    def update(self, box):
        """box = detection được ghép, hoặc None khi track không có detection ở frame này."""
        if box is None:
            if self.observed:                          # frame mất đầu tiên: lưu trạng thái cho ORU
                self.saved = (self.x.copy(), self.P.copy())
            self.observed = False
            self.misses += 1
            return
        z = box_to_z(box)
        if not self.observed and self.saved is not None:
            self._re_update(z)                         # tìm lại sau một khoảng mất: ORU
        else:
            self.last_z = z
        self.observed = True
        self._update(z)
        self.time_since_update = 0
        self.hits += 1

    def _re_update(self, z):
        """ORU (Observation-centric Re-Update của OC-SORT). Trong khoảng mất, bộ lọc chỉ dự đoán nên vận
        tốc có thể đã sai. Quay về trạng thái lưu ở frame mất đầu tiên, nối thẳng từ quan sát cuối tới
        quan sát mới, rồi update bộ lọc với một điểm trên đường thẳng đó cho mỗi frame đã mất.
        Ví dụ: thấy ở frame 10, mất 11-13, thấy lại ở 14 -> gap = 4 điểm. Sau đó update() áp z như thường."""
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
        self.kf.update(det[:4])             # track mới được update ngay bằng box đầu tiên
        self.W, self.H = W, H
        self.box = det[:4].copy()           # box detection ghép gần nhất
        self.credible_hits = 1              # track luôn bắt đầu từ một detection đáng tin
        self.since_credible = 0             # số frame từ lần ghép detection đáng tin gần nhất
        self.score_sum, self.score_count = float(det[4]), 1
        self.unexplained = 0                # số frame mất liên tiếp mà glare KHÔNG giải thích
        self.glare = False                  # frame mất này được glare giải thích
        self.seen = False                   # đã confirmed ở một frame trước

    def missed(self):
        return self.kf.time_since_update > 0

    def predicted_box(self):
        return z_to_box(self.kf.x)[0][:4].astype(np.float32)

    def out_box(self):
        """Box xuất ra: box Kalman sau update nếu ghép được, box dự đoán nếu đang mất.
        Ép float32 cho track ghép được để khớp từng chữ số với kết quả đã công bố."""
        box = z_to_box(self.kf.x)[0][:4]
        if not self.missed():
            box = box.astype(np.float32)
        return xyxy_to_norm_box(box, self.W, self.H)

    def update(self, det, credible_score):
        self.kf.update(det[:4])
        self.box = det[:4].copy()
        self.unexplained, self.glare = 0, False
        self.score_sum += float(det[4])
        self.score_count += 1
        if det[4] >= credible_score:        # chỉ detection đáng tin mới tính cho việc confirm
            self.since_credible = 0
            self.credible_hits += 1


# ---------------------------------------------------------------------------
# 6. Ex-Sort
# ---------------------------------------------------------------------------
class ExSort:
    def __init__(self, fps, *, DET, INIT, NMS, IOU, MIN_HITS, MAX_AGE, HEAD_FRACTION, EV, GLARE_COAST_SECONDS):
        self.det_score, self.credible_score = DET, INIT
        self.nms, self.iou = NMS, IOU
        self.min_hits, self.max_age = MIN_HITS, MAX_AGE
        self.head_fraction, self.ev = HEAD_FRACTION, EV
        self.glare_coast_frames = GLARE_COAST_SECONDS * fps    # giây -> frame
        self.tracks, self.last_id, self.frame = [], 0, 0

    def confirmed(self, track):
        return track.credible_hits >= self.min_hits

    def lost_track_claims(self, box, track):
        """Track đang mất "giữ chỗ" cho box nằm gần box dự đoán hoặc box ghép cuối của nó."""
        return near(box, track.predicted_box(), self.iou) or near(box, track.box, self.iou)

    def claims(self, box, track):
        """Track này đã phủ box chưa? Nếu rồi thì không tạo track mới ở đó."""
        if track.missed():
            return self.lost_track_claims(box, track)
        return iom(box, track.box) >= self.iou

    def match(self, dets, free_dets, track_idx, predicted):
        """Hungarian trên IoU, hai vòng (cost = -IoU, nên cực tiểu cost = cực đại tổng IoU):
        vòng 1 so detection với box dự đoán; vòng 2 so phần còn lại với box ghép cuối (OC-SORT),
        cứu trường hợp dự đoán đã trôi, ví dụ người đứng lại lúc bị che. Chỉ giữ cặp có IoU >= IOU.
        Trả về các detection và track còn chưa ghép."""
        for use_last_box in (False, True):
            if not free_dets or not track_idx:
                break
            refs = np.asarray([self.tracks[i].box if use_last_box else predicted[i] for i in track_idx], np.float32)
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
        """Track confirmed đang mất chỉ được vẽ bằng box dự đoán khi thoả CẢ 4 điều kiện:
        có glare ở dải đầu frame này; score trung bình các lần ghép là đáng tin; box dự đoán còn trùng
        box ghép cuối (IoU >= EV, tức chưa trôi xa); và mất chưa quá GLARE_COAST_SECONDS."""
        return (track.glare
                and track.score_sum / track.score_count >= self.credible_score
                and iou(track.predicted_box(), track.box) >= self.ev
                and track.kf.time_since_update <= self.glare_coast_frames)

    def recover_ids(self):
        """Track mới vừa đạt đúng MIN_HITS lần ghép nhận ID của track cũ (confirmed, đang mất) nếu có
        ĐÚNG MỘT track cũ như vậy ở gần. Có 0 hoặc từ 2 ứng viên trở lên thì không đoán, giữ ID mới."""
        if self.frame <= self.min_hits:
            return
        replaced = set()
        new_tracks = [t for t in self.tracks if t.kf.hits == self.min_hits and not t.missed() and not t.seen]
        for new in new_tracks:
            candidates = [old for old in self.tracks if old is not new and id(old) not in replaced
                          and old.seen and old.missed() and self.lost_track_claims(new.box, old)]
            if len(candidates) == 1:
                new.id = candidates[0].id
                replaced.add(id(candidates[0]))
        if replaced:
            self.tracks = [t for t in self.tracks if id(t) not in replaced]

    def step(self, dets, W, H, sat=None):
        """Một frame. Gọi cho mọi frame, kể cả frame không có detection.
        dets: list dict(box=[cx, cy, w, h] chia theo W và H, conf=score)
        sat:  mask glare bool 512 x 512 của frame này
        Trả về các track cần xuất ở frame này."""
        self.frame += 1

        # 1. Giữ detection có score >= DET, rồi NMS.
        rows = [list(norm_box_to_xyxy(d['box'], W, H)) + [d['conf']] for d in dets if d['conf'] >= self.det_score]
        dets = np.asarray(rows, np.float32).reshape(-1, 5)
        dets = dets[nms_keep(dets, self.nms)]

        # 2. Kalman dự đoán box mới cho mọi track.
        for t in self.tracks:
            t.since_credible += 1
        predicted = np.asarray([t.kf.predict()[0][:4] for t in self.tracks], np.float32).reshape(-1, 4)

        # 3. Ghép. Track confirmed trước để track đã chắc là người lấy detection trước track mới
        #    (có thể là đèn). Mọi detection >= DET vào cùng một lượt, kể cả score thấp.
        free_dets = list(range(len(dets)))
        confirmed = [i for i, t in enumerate(self.tracks) if self.confirmed(t)]
        tentative = [i for i, t in enumerate(self.tracks) if not self.confirmed(t)]
        free_dets, missed_confirmed = self.match(dets, free_dets, confirmed, predicted)
        free_dets, missed_tentative = self.match(dets, free_dets, tentative, predicted)

        # 4. Track không có detection. Ý CHÍNH CỦA EX-SORT: glare chạm dải đầu của box dự đoán
        #    (track confirmed) thì frame mất được giải thích và không tính vào tuổi của track.
        for i in missed_confirmed + missed_tentative:
            t = self.tracks[i]
            t.kf.update(None)
            t.glare = (sat is not None and self.confirmed(t)
                       and glare_in_head_band(sat, t.predicted_box(), W, H, self.head_fraction))
            if not t.glare:
                t.unexplained += 1
        # track tentative mất là xoá ngay; mọi track bị xoá khi mất không giải thích quá MAX_AGE frame
        self.tracks = [t for t in self.tracks
                       if (self.confirmed(t) or not t.missed()) and t.unexplained <= self.max_age]

        # 5. Track mới: chỉ từ detection đáng tin mà chưa track nào giữ chỗ (tránh 2 ID cho 1 người).
        for d in free_dets:
            det = dets[d]
            if det[4] < self.credible_score or any(self.claims(det[:4], t) for t in self.tracks):
                continue
            self.last_id += 1
            self.tracks.append(Track(self.last_id, det, W, H))

        # 6. Khôi phục ID.
        self.recover_ids()

        # 7. Xuất: track confirmed ghép được ở frame này, hoặc đang mất mà thoả coasts().
        #    Track không có detection đáng tin quá MAX_AGE frame thì không xuất,
        #    nhưng vẫn nằm trong bộ nhớ và giữ ID.
        out = [t for t in self.tracks if self.confirmed(t) and t.since_credible <= self.max_age
               and (not t.missed() or self.coasts(t))]
        for t in self.tracks:
            if self.confirmed(t):
                t.seen = True
        return out

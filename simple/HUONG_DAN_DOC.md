# Hướng dẫn đọc code Ex-Sort (bản rút gọn)

Thư mục `simple/` gồm 3 file:

| File | Dùng để làm gì |
|---|---|
| `exsort_simple.py` | Toàn bộ tracker trong **một file, 464 dòng**: mask glare, Kalman + ORU, ghép, Ex-Sort, chạy một sequence |
| `check_same.py` | Chạy bản rút gọn và code gốc của repo trên cùng một dữ liệu, kiểm tra kết quả **giống hệt** nhau |
| `demo_trace.py` | In trạng thái của một track qua từng frame, dùng cho bài dò tay |

Cài môi trường theo README của repo, rồi chạy từ thư mục gốc của repo:

```
python simple/check_same.py
python simple/demo_trace.py
```

Kết quả khi chạy `check_same.py` (numpy 1.26.4):

```
Test 1 OK: 200 sequences, 45371 frames, 29337 output boxes (463 predicted boxes under glare) are identical.
Test 2 OK: runner.track_one and run_sequence wrote the same 1598 MOT lines.
```

Trong lần chạy thử này, ORU được kích hoạt 2.604 lần, khôi phục ID 6 lần và có 463 box dự đoán dưới glare. Nghĩa là các nhánh khó đều đã được so sánh, không chỉ trường hợp dễ.

---

## 1. Bản rút gọn khác repo ở đâu

Thầy có thể hỏi: "Code em đọc có phải code thật không?". Câu trả lời: **logic giống hệt và đã được kiểm chứng bằng `check_same.py`**. Bản rút gọn chỉ bỏ những phần không ảnh hưởng tới kết quả:

| Phần bị bỏ | Vì sao bỏ được |
|---|---|
| Class `OCSort` gốc, hàm `associate`, GIoU/DIoU/CIoU, hướng vận tốc (OCM) | Ex-Sort không gọi tới |
| Class `KalmanFilterNew` (khoảng 1.500 dòng của FilterPy) | Chỉ dùng `predict`, `update`, `freeze`, `unfreeze`. Bản rút gọn viết lại đúng các công thức này trong `BoxKalman`, khoảng 90 dòng |
| `observations`, `velocity`, `history`, `age`, `hit_streak` trong `KalmanBoxTracker` | Chỉ phục vụ OCM, Ex-Sort không đọc tới |
| Cache theo block, SHA256, checkpoint, chạy nhiều tiến trình, tune SMAC3, chấm TrackEval | Đây là hạ tầng chạy thí nghiệm, không thay đổi output của tracker |

### Bản đồ đối chiếu với repo

| Bản rút gọn (`simple/exsort_simple.py`) | Repo gốc |
|---|---|
| `PARAMS` (dòng 24) | `configs/final.json` |
| `glare_mask` (dòng 43) | `exsort/cache.py` → `saturation` (dòng 77) |
| `norm_to_xyxy`, `xyxy_to_norm` | `exsort/geometry.py` |
| `iou_matrix` | `vendor/ocsort/association.py` → `iou_batch` (dòng 5) |
| `hungarian` | `vendor/ocsort/association.py` → `linear_assignment` (dòng 199) |
| `iou`, `iom`, `near`, `nms_keep`, `glare_in_head_band` | `exsort/tracker.py` dòng 34–77 |
| `box_to_z`, `z_to_box` | `vendor/ocsort/ocsort.py` → `convert_bbox_to_z`, `convert_x_to_bbox` |
| `BoxKalman.__init__`, `predict` | `vendor/ocsort/ocsort.py` → `KalmanBoxTracker.__init__`, `predict` |
| `BoxKalman._predict`, `_update` | `vendor/ocsort/kalmanfilter.py` → `KalmanFilterNew.predict` (dòng 338), `update` (dòng 434) |
| `BoxKalman.update` (nhánh `None`) + `_re_update` | `kalmanfilter.py` → `freeze` (dòng 379), `unfreeze` (dòng 385) = **ORU** |
| `Track`, `ExSort` | `exsort/tracker.py` dòng 80–233, giữ nguyên tên hàm và thứ tự |
| `run_sequence` | `exsort/runner.py` → vòng lặp trong `track_one` (dòng 29) |

Tên hàm và tên biến trong `Track` và `ExSort` được giữ y như repo. Vì vậy hỏi về `coasts`, `recover_ids` hay `unexplained` thì hai bên là một.

---

## 2. Quy trình đọc: 6 vòng

Nguyên tắc: **mỗi vòng đọc sâu thêm một lớp**. Chưa xong vòng trước thì đừng sang vòng sau.

### Vòng 1 – Khung xương (30 phút)
- Đọc docstring đầu file và `PARAMS`.
- Đọc `ExSort.step` (dòng 376), **chỉ đọc 7 comment đánh số**, chưa nhảy vào hàm con.
- ✅ Xong khi: gấp máy lại, nói được 7 bước theo thứ tự: lọc detection → dự đoán → ghép → xử lý track mất → tạo track mới → khôi phục ID → xuất box.

### Vòng 2 – Hàm hình học và mask (1 buổi)
Đọc phần 2 và phần 3. Với mỗi hàm, **tự tính một ví dụ bằng tay**:
- `iou` và `iom`: lấy hai box nhỏ và to chồng lên nhau. Thấy được vì sao IoM lớn hơn IoU khi một box nằm gọn trong box kia.
- `near`: với IOU = 0,3 thì rho = 0,7 / 1,3 ≈ 0,54. Hai box cạnh dài 100 px thì tâm phải cách nhau dưới 54 px.
- `glare_in_head_band`: box ở ảnh 2688×1520 phải nhân với 512/2688 và 512/1520 để ra tọa độ trên mask. Dải đầu cao 25% box.
- `nms_keep`: vì sao duyệt từ score cao xuống thấp.

### Vòng 3 – Kalman và ORU (1 buổi)
Đọc phần 4.
- Viết ra giấy ma trận `F` 7×7. Thấy `cx` mới = `cx` + `v_cx`, còn `ratio` không có vận tốc.
- `predict` thì độ bất định `P` tăng lên. `_update` thì `P` giảm xuống.
- **ORU** (`_re_update`): đọc docstring của hàm trước. Sau đó dò với ví dụ: lần thấy cuối ở frame 10, mất frame 11–13, thấy lại ở frame 14. Khi đó `gap` = 4, vòng lặp tạo 4 điểm trên đường thẳng nối hai lần thấy.
- ✅ Xong khi: giải thích được bằng lời vì sao cần ORU (xem mục 4 bên dưới).

### Vòng 4 – Track và các hàm của ExSort (1–2 buổi)
- `Track`: lập bảng **"biến → được đổi ở dòng nào"**:

| Biến | Tăng hoặc đặt lại ở đâu |
|---|---|
| `credible_hits` | `Track.update`, chỉ khi score ≥ 0,6 |
| `since_credible` | +1 ở bước 2 của `step`; về 0 trong `Track.update` khi score ≥ 0,6 |
| `unexplained` | +1 ở bước 4 khi mất mà không có glare; về 0 trong `Track.update` |
| `glare` | Gán ở bước 4; về False trong `Track.update` |
| `seen` | Thành True ở cuối `step` khi track đã confirmed |
| `kf.time_since_update` | +1 trong `BoxKalman.predict`; về 0 trong `BoxKalman.update` |
| `kf.hits` | +1 mỗi lần ghép được, **mọi mức score** (khác với `credible_hits`) |

- Đọc lần lượt `confirmed` → `claims` / `lost_track_claims` → `match` → `coasts` → `recover_ids`.
- Đọc lại `step`, lần này nhảy vào từng hàm khi gặp.

### Vòng 5 – Chạy và dò (1 buổi)
- Chạy `python simple/demo_trace.py`. **Trước khi chạy**, tự điền bảng cho 20 frame trên giấy, sau đó so với kết quả in ra (mục 3 bên dưới).
- Mở VS Code, đặt breakpoint ở đầu `step`, chạy debug `demo_trace.py`, xem từng biến thay đổi qua mỗi frame.
- Thử sửa câu chuyện trong `demo_trace.py`, ví dụ cho người đứng yên (`6 * frame` → `0 * frame`), rồi đoán trước kết quả trước khi chạy.

### Vòng 6 – Đối chiếu repo gốc (nửa buổi)
- Dùng bảng bản đồ ở mục 1, mở `exsort/tracker.py` của repo đặt cạnh bản rút gọn. Phần `Track` và `ExSort` gần như giống từng dòng.
- Đọc `run_sequence`, rồi mở `runner.track_one` để thấy phần còn lại chỉ là hạ tầng: checkpoint, SHA, ghi file.
- Chạy `check_same.py` một lần trên máy của nhóm.

---

## 3. Kết quả của `demo_trace.py` và cách đọc

```
frame | det   | glare | confirmed | credible_hits | unexplained | since_update | output
    1 |   0.8 | False | False     |             1 |           0 |            0 | -
    2 |   0.8 | False | False     |             2 |           0 |            0 | -
    3 |   0.8 | False | True      |             3 |           0 |            0 | id 1 (Kalman box)
    4 |   0.8 | False | True      |             4 |           0 |            0 | id 1 (Kalman box)
    5 |   0.8 | False | True      |             5 |           0 |            0 | id 1 (Kalman box)
    6 | -     | True  | True      |             5 |           0 |            1 | id 1 (predicted box)
    7 | -     | True  | True      |             5 |           0 |            2 | -
   ...
   12 | -     | True  | True      |             5 |           0 |            7 | -
   13 |   0.8 | False | True      |             6 |           0 |            0 | id 1 (Kalman box)
   ...
   16 | -     | False | True      |             8 |           1 |            1 | -
   17 | -     | False | True      |             8 |           2 |            2 | -
   18 | -     | False | True      |             8 |           3 |            3 | -
   19 |   0.4 | False | True      |             8 |           0 |            0 | id 1 (Kalman box)
   20 |   0.4 | False | True      |             8 |           0 |            0 | id 1 (Kalman box)
```

- **Frame 1–2:** track chưa confirmed nên chưa xuất. Frame 3 đủ 3 detection đáng tin thì bắt đầu xuất (`MIN_HITS` = 3).
- **Frame 6–12 (có glare):** `unexplained` vẫn là 0, tức glare giữ cho track không bị tính tuổi. Đây là ý chính của Ex-Sort.
- **Vì sao chỉ frame 6 có box dự đoán, frame 7–12 thì không?** Do điều kiện `EV` = 0,9 trong `coasts`. Người đi 6 px mỗi frame, nên box dự đoán trôi dần khỏi box ghép cuối: IoU là 0,905 ở frame 6, rồi 0,818 ở frame 7, đã dưới 0,9. Đây là chốt an toàn: tracker không vẽ box ở chỗ đã đi xa khỏi chỗ thấy người lần cuối. Nếu người đứng yên, box dự đoán sẽ được xuất tới khoảng 1 giây (25 frame).
- **Frame 13:** thấy lại, **vẫn giữ ID 1**. Lúc này ORU chạy bên trong `BoxKalman.update`.
- **Frame 16–18 (không glare):** `unexplained` tăng 1, 2, 3 và không xuất box. Track chỉ bị xóa khi `unexplained` > 120.
- **Frame 19–20 (score 0,4):** detection score thấp vẫn **nối được** track và track vẫn được xuất, nhưng `credible_hits` không tăng.

---

## 4. Câu hỏi về code thầy có thể hỏi

**1. Glare mask tính ở đâu, có học không?**
`glare_mask`: resize ảnh về 512×512, đổi sang HSV, giữ pixel có V ≥ 235 và S ≤ 89. Đây là luật cố định, không học.

**2. Dòng nào thể hiện ý tưởng chính?**
Bước 4 trong `step`: `t.glare = ... glare_in_head_band(...)` và `if not t.glare: t.unexplained += 1`. Kết hợp với điều kiện xóa `t.unexplained <= self.max_age`.

**3. Vì sao chỉ kiểm tra 25% phía trên box?**
Đèn gắn trên mũ, nên vùng bị cháy thường ở đầu. Tham số `HEAD_FRACTION`.

**4. Kiểm tra glare trên box nào: box dự đoán hay box cũ?**
Box dự đoán (`t.predicted_box()`), tức chỗ Kalman đoán người đang đứng ở frame này.

**5. Track tentative mất detection thì sao?**
Bị xóa ngay: điều kiện `self.confirmed(t) or not t.missed()` ở cuối bước 4. Glare chỉ được kiểm tra cho track confirmed.

**6. Detection score 0,3 được dùng thế nào?**
Vào bước ghép (`match`) như mọi detection ≥ 0,1, nên nối và cập nhật được track. Nhưng ở bước 5, `det[4] < self.credible_score` thì `continue`, nên không tạo track mới. Trong `Track.update` nó cũng không tăng `credible_hits`.

**7. Hungarian dùng ở đâu, cost là gì?**
`match` → `hungarian(-overlap)`. Cost là âm IoU, nên tối thiểu cost cũng là tối đa tổng IoU. Sau đó chỉ giữ cặp có IoU ≥ 0,3.

**8. Vì sao ghép hai vòng?**
Vòng 1 so với box dự đoán. Vòng 2 so phần còn lại với box ghép cuối (lấy từ OC-SORT), dùng khi dự đoán đã trôi, ví dụ người dừng lại lúc bị che. Trên val, bỏ vòng 2 thì IDF1 giảm 8,26.

**9. Vì sao ghép track confirmed trước?**
Để track đã chắc chắn là người lấy detection trước, tránh để track mới (có thể là đèn) "cướp" mất.

**10. ORU là gì, nằm ở đâu?**
`BoxKalman._re_update`. Khi một track tìm lại được sau khoảng mất, tracker quay về trạng thái đã lưu ở frame mất đầu tiên, nối đường thẳng từ lần thấy cuối tới lần thấy mới, rồi cập nhật Kalman theo từng điểm trên đường đó. Nhờ vậy vận tốc được sửa lại cho đúng.

**11. Vì sao không tạo track mới khi detection nằm gần track đang mất?**
`claims` → `lost_track_claims` → `near` (axis gate). Mục đích là giữ chỗ cho track cũ ghép lại, tránh sinh thêm một ID cho cùng một người.

**12. Khôi phục ID hoạt động thế nào?**
`recover_ids`: track mới vừa đủ `MIN_HITS` lần ghép, nếu có **đúng một** track cũ đang mất ở gần thì nhận ID của track cũ. Có từ hai ứng viên trở lên thì không đoán, giữ ID mới.

**13. Khi nào track mất detection được xuất box dự đoán?**
`coasts`: phải thỏa cả 4 điều kiện: có glare ở frame này, score trung bình ≥ 0,6, IoU(box dự đoán, box ghép cuối) ≥ 0,9, và chưa quá 1 giây (`GLARE_COAST_SECONDS × fps` frame). Không có glare thì không bao giờ xuất box dự đoán.

**14. `MAX_AGE` dùng ở mấy chỗ?**
Hai chỗ: xóa track khi `unexplained` > 120 (bước 4), và không xuất box khi `since_credible` > 120 (bước 7). Ở chỗ thứ hai, track vẫn nằm trong bộ nhớ.

**15. FPS dùng để làm gì trong tracker?**
Chỉ để đổi `GLARE_COAST_SECONDS` sang số frame trong `__init__`. `MAX_AGE` tính bằng frame, đây là giới hạn nhóm đã nêu trong báo cáo.

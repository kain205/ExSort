# Ex-Sort

**Ex-Sort** là bộ theo dõi nhiều người cho video có glare (vùng sáng bão hòa do đèn). Ex-Sort dùng Kalman của OC-SORT và ghép IoU, không dùng ReID. Khi một người mất detection, Ex-Sort kiểm tra mask glare ở vùng đầu của box dự đoán: nếu có glare thì lần mất được coi là do glare, track không bị tính tuổi và có thể xuất box dự đoán trong tối đa 1 giây. Chỉ detection đáng tin (score ≥ 0,6) mới tạo và xác nhận track.

**Toàn bộ phương pháp nằm trong một file có chú thích: [exsort/tracker.py](exsort/tracker.py).** Code lấy từ repo nhóm [minhdq245/exsort](https://github.com/minhdq245/exsort) (commit `05fe53e`), giấy phép: [LICENSE](LICENSE).

```text
exsort/tracker.py   phương pháp: tham số, mask glare, Kalman + ORU, ghép, 7 bước mỗi frame
exsort/demo.py      demo: đọc ảnh, YOLOX-X hoặc replay, vẽ, tải ảnh
train_detector.ipynb  train detector YOLOX-X trên Colab (dữ liệu, công thức, chọn epoch, kết quả AP)
demo_data/          detection + mask tính sẵn của 48 sequence test (replay)
tests/              python -m unittest discover -s tests -v
```

## Kết quả trên GlareMOT

YOLOX-X (epoch 15), TrackEval, đơn vị %. Tham số chọn bằng SMAC3, 100 trial trên val (không đọc test).

| Tập | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Val (71 sequence, 69.612 frame) | 57,98 | 60,99 | 55,84 | 77,13 | 80,29 | 58 | 9.888 | 27.072 |
| Test (48 sequence, 118.632 frame) | 63,07 | 62,76 | 64,08 | 81,79 | 80,09 | 33 | 4.304 | 18.382 |
| Test `130_sequence_14q` (816 frame) | 69,67 | 69,19 | 70,16 | 93,05 | 86,95 | 0 | 5 | 146 |
| Test `127_sequence_1` (942 frame) | 71,40 | 71,35 | 71,44 | 96,00 | 92,07 | 0 | 40 | 65 |

Pipeline chạy lại bảng này (chuẩn bị dataset, cache detection, chấm TrackEval, tune SMAC3) nằm trong lịch sử git, commit `71d8475`.

## Cài đặt (PowerShell, Python 3.10)

```powershell
git clone https://github.com/kain205/ExSort.git; cd ExSort
py -3.10 -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # chỉ cần cho --live
python -m pip install -r requirements.txt
git clone https://github.com/kamkyu94/TrackTrack.git third_party/TrackTrack                 # chỉ cần cho --live
git -C third_party/TrackTrack checkout ee7f1c5fcbdcac48ed8bfab38d52c0006bf304da
```

Weight `weights/yolox_x_glaremot_epoch15.pth` (cho `--live`) không nằm trong repo (release riêng tư `kain205/exsort-demo-assets`).

## Demo

```powershell
python -m exsort demo                 # liệt kê các sequence, chạy 130 (replay)
python -m exsort demo 130             # hoặc 127, 401, 167 ... (tên đầy đủ hoặc tiền tố duy nhất)
python -m exsort demo 130 --live      # chạy YOLOX-X trực tiếp (~2,7 fps trên GTX 1650)
python -m exsort demo video.mp4       # live trên video / thư mục ảnh bất kỳ;  --start F --end F để chọn đoạn
python -m exsort fetch 401 --start 43900 --end 44300   # tải trước ảnh về frames/<seq>/ (cần internet)
```

Replay dùng detection tính sẵn trong `demo_data/<seq>.npz` (đúng số liệu slide), tracker chạy trực tiếp, đúng tốc độ thật của video (`--fast` để chạy hết tốc độ). Box nét đứt `ID pred` là track mất do glare đang được dự đoán. Phím: `q` thoát, cách tạm dừng. Ảnh chưa có thì demo tự tải (~1 MB/frame); sequence quá 3000 frame (199, 311, 401) cần `--start/--end`.

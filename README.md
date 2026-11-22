# Đề tài 16 — Theo dõi đối tượng và dự đoán vị trí trong các frame tiếp theo

Repository mã nguồn và thực nghiệm cho **Đề tài 16** (*Project 261*): xây dựng hệ thống phát hiện, theo dõi (tracking) đối tượng từ video và dự đoán quỹ đạo/vị trí tương lai dựa trên lịch sử chuyển động, kèm khung đánh giá định lượng toàn diện (ngắn hạn vs dài hạn, đổi hướng/tốc độ, nhiễu tracking thực & tổng hợp, dữ liệu công khai vs tự thu thập, hiệu chỉnh trước/sau bổ sung dữ liệu nhóm, và khảo sát độ phân giải/FPS).

---

## 1. Luồng xử lý hệ thống (Pipeline)

```text
Video đầu vào (+ tùy chọn nhãn .xml/.csv & manifest.csv)
   │
   ▼
[1] Tiền xử lý khử rung nhẹ (Pre-processing Video Stabilization)
    • Lucas-Kanade Optical Flow + RANSAC Affine Partial 2D (tâm ảnh)
    • Làm mượt quỹ đạo Gaussian; tự bỏ qua nếu video đã cố định
    • Biến đổi đồng bộ bounding box ground-truth theo đúng ma trận từng frame
   │
   ▼
[2] Phát hiện & Theo dõi đối tượng (Detection & Tracking + Kalman Coasting)
    • YOLO11 (mặc định yolo11m.pt, hỗ trợ thay trọng số fine-tuned)
    • Multi-Object Tracking: ByteTrack / OC-SORT
    • Điểm neo đáy-giữa (bottom_center: px = (x1+x2)/2, py = y2)
    • Kalman Track Coasting: tiếp tục ước lượng vị trí khi mất dấu/che khuất ngắn (≤ 8 frame)
      và chấm sai số tách biệt khỏi benchmark 4 mô hình để giữ công bằng tuyệt đối
    • Tách segment khi mất dấu quá ngưỡng; không nội suy dữ liệu giả vào benchmark chính
   │
   ▼
[3] Dự đoán quỹ đạo tương lai (4 phương pháp, chỉ dùng quá khứ)
    • Linear Regression (OLS bậc 1)
    • Polynomial Regression (OLS bậc 2 — gia tốc không đổi)
    • Kalman Filter (4 trạng thái — vận tốc không đổi CV)
    • EKF CTRV (5 trạng thái — tốc độ & tốc độ góc rẽ không đổi)
   │
   ▼
[4] Đánh giá định lượng, Hiệu chỉnh & Xuất báo cáo
    • Video overlay (vệt quá khứ cyan dài, đường predict mảnh, ẩn predict với xe speed ≈ 0)
    • Bảng CSV định lượng (MAE, Mean Euclidean, 2D RMSE, P95, % đường chéo)
    • Biểu đồ PNG + Báo cáo HTML / Markdown tự động
```

---

## 2. Công nghệ và thuật toán sử dụng

### Nền tảng & Thư viện
| Thành phần | Công nghệ / Thư viện | Vai trò |
|---|---|---|
| Ngôn ngữ | **Python >= 3.10** | Xây dựng toàn bộ package, CLI và notebook |
| Phát hiện đối tượng | **Ultralytics YOLO11** (`yolo11m.pt`) | Phát hiện phương tiện / đối tượng theo class COCO hoặc trọng số fine-tuned |
| Theo dõi đối tượng | **ByteTrack** (`bytetrack.yaml`), **OC-SORT** (`ocsort.yaml`), `lap` | Gán và duy trì `track_id` xuyên suốt các frame, hỗ trợ so sánh cặp giữa 2 tracker |
| Xử lý ảnh & Video | **OpenCV (`opencv-python`)** + **FFmpeg** (tùy chọn) | Đọc/ghi video, khử rung Optical Flow + RANSAC, vẽ overlay, chuyển mã H.264 cho trình duyệt |
| Tính toán khoa học | **NumPy**, **Pandas** | Tính đại số tuyến tính (OLS, Jacobian, EKF), xử lý chuỗi thời gian, tổng hợp bảng CSV |
| Trực quan hóa | **Matplotlib** | Tự động xuất biểu đồ sai số theo horizon, chuyển động, nhiễu, nguồn dữ liệu, hiệu chỉnh & FPS/độ phân giải |
| Thực nghiệm đám mây | **Google Colab** (`dps_lab_de_tai_16_v2.ipynb`) | Notebook độc lập chạy trực tiếp trên GPU T4/A100 |

### Các thuật toán cốt lõi
1. **Khử rung nhẹ tiền xử lý (`preprocessing.py`):**
   - Tìm điểm góc Shi-Tomasi (`goodFeaturesToTrack`) và theo dõi bằng **Lucas-Kanade Optical Flow** (`calcOpticalFlowPyrLK`).
   - Ước lượng biến đổi cứng cục bộ (`estimateAffinePartial2D` với **RANSAC**) để tách chuyển động camera khỏi các xe đang chạy.
   - Làm mượt quỹ đạo `(x, y, angle)` bằng bộ lọc **Gaussian 1D** (`stabilize_smoothing_radius = 15`), giới hạn biên độ dịch/xoay (`20 px`, `1.5°`), và giữ tỷ lệ khung hình bằng `BORDER_REPLICATE`.
2. **4 mô hình dự đoán vị trí (`predictors.py`):**
   - **Linear Regression (OLS bậc 1):** khớp tuyến tính $x(t), y(t)$ trên cửa sổ lịch sử $W = 10$ frame (quy tâm thời gian về frame hiện tại).
   - **Polynomial Regression (OLS bậc 2):** khớp đa thức bậc 2 để mô hình hóa gia tốc dọc (hữu ích khi tăng/giảm tốc nhưng nhạy hơn với nhiễu ở horizon dài).
   - **Kalman Filter (Constant Velocity):** trạng thái $[x, y, v_x, v_y]^\top$, dự đoán theo từng bước thời gian thực (xử lý được gap ngắn).
   - **EKF CTRV (Constant Turn Rate and Velocity):** trạng thái $[x, y, v, \psi, \omega]^\top$ trên mặt phẳng ảnh với hàm chuyển trạng thái dạng midpoint/sinc liên tục tại $\omega \to 0$, ma trận Jacobian giải tích và bước cập nhật hiệp phương sai **Joseph form** ổn định số học.
3. **Kalman Track Coasting khi mất dấu (`coasting.py`):**
   - Với các track đã ổn định (`hits >= coast_min_hits = 5`) bị mất detection tạm thời do che khuất hoặc detector bỏ sót, bộ lọc Kalman CV tự động ước lượng tiếp vị trí tối đa `max_coast_frames = 8` frame (tự dừng ngay nếu đối tượng đi ra mép ảnh để tránh "xe ma").
   - Trên video hiển thị bằng **khung nét đứt màu cam `ID X (KF est k)`** và nối vệt quỹ đạo màu cam; khi tracker bắt lại cùng `track_id`, bộ lọc cập nhật lại ngay lập tức và ghi nhận trạng thái `recovered = True`.
   - **Đánh giá không thiên lệch:** điểm coasted **không** bị trộn vào `tracking_observations.csv` hay bảng so sánh 4 phương pháp; thay vào đó được đánh giá riêng tại `kalman_coasting_summary.csv` và biểu đồ `kalman_coasting_error.png` (MAE, Euclidean Error, RMSE, Mean IoU theo từng bước mất dấu `coast_step`).
4. **Đánh giá & Hiệu chỉnh (`evaluation.py`, `calibration.py`):**
   - Độ đo: `MAE_coordinate_pixel`, `Mean_Euclidean_Error_pixel`, `RMSE_2D_pixel`, `P95_Euclidean_Error_pixel`, `Mean_Euclidean_pct_diagonal` (chuẩn hóa theo đường chéo khung hình để so sánh công bằng giữa các độ phân giải khác nhau).
   - **Ngắn hạn vs Dài hạn:** mặc định các mốc `+1, +3, +5` (`short_term`) và `+10, +15, +20` (`long_term`), ghép mẫu đối chứng trên cùng gốc dự đoán để tránh thiên lệch sống sót (survivorship bias).
   - **Phân tích nhiễu tracking:** kết hợp đo trực tiếp sai số định vị của tracker so với ground-truth, thực nghiệm đối chứng *lịch sử GT sạch vs lịch sử tracker thực*, thống kê gap/ID switch/che khuất (`occluded = 0 vs 1`), và bơm nhiễu Gaussian $\sigma \in \{0, 1, 3, 5\}\text{ px}$.
   - **Hiệu chỉnh trước/sau bổ sung dữ liệu nhóm:** tìm kiếm tham số cho cả **Kalman Filter** và **EKF CTRV** theo trung bình cân bằng theo cohort (`default_uncalibrated` vs `public_only` vs `public_plus_group_added`) trên tập test độc lập.

---

## 3. Cấu trúc Repository

```text
.
├── README.md                          # Tài liệu tổng quan & hướng dẫn sử dụng
├── Project 261.pdf                    # Đề bài tiểu luận môn học (Đề tài 16)
├── dps_lab_de_tai_16_v2.ipynb         # Notebook độc lập chạy trực tiếp trên Google Colab
├── pyproject.toml                     # Khai báo Python package & lệnh CLI `dps-track`
├── requirements.txt                   # Danh sách thư viện phụ thuộc
├── .gitignore
├── examples/
│   ├── manifest.example.csv           # File mẫu phân nhóm dữ liệu (cohort)
│   └── annotations.example.csv        # File mẫu nhãn ground-truth tự gán
├── src/dps_project16/
│   ├── config.py                      # Hằng số & lớp cấu hình Config + kiểm tra hợp lệ
│   ├── utils.py                       # Tiện ích file, hash SHA-256, chọn GPU/CPU, FFmpeg
│   ├── preprocessing.py               # Tiền xử lý khử rung nhẹ & đồng bộ nhãn GT
│   ├── coasting.py                    # Kalman Track Coasting khi mất dấu/che khuất & đánh giá riêng
│   ├── predictors.py                  # 4 mô hình dự đoán: Linear, Poly deg-2, Kalman CV, EKF CTRV
│   ├── labels.py                      # Đọc manifest, UA-DETRAC XML, CSV nhãn & ghép IoU
│   ├── evaluation.py                  # Phân đoạn track, phân loại chuyển động, metrics & ablation nhiễu
│   ├── reporting.py                   # Vẽ biểu đồ PNG, xuất CSV và báo cáo HTML/Markdown
│   ├── calibration.py                 # Hiệu chỉnh tham số Kalman/EKF trước & sau khi thêm dữ liệu nhóm
│   ├── pipeline.py                    # Xử lý từng video, chạy batch, so sánh tracker & model weights
│   ├── ablation.py                    # Khảo sát ảnh hưởng độ phân giải & frame rate (FPS)
│   └── cli.py                         # Giao diện dòng lệnh (argparse)
├── scripts/
│   ├── run_experiment.py              # Script chạy nhanh không cần cài package
│   └── inspect_track.py               # Lọc bảng số liệu & vẽ 5 biểu đồ riêng cho 1 track_id cụ thể
├── tests/
│   └── test_core.py                   # Bộ kiểm thử đơn vị (unittest)
├── video_input/                       # Đặt video, manifest.csv và file nhãn (.xml/.csv) tại đây
├── video_output/                      # (Tùy chọn) lưu video xuất riêng
└── results/                           # Thư mục lưu kết quả thực nghiệm mặc định
```

---

## 4. Hướng dẫn chuẩn bị dữ liệu đầu vào

Đặt toàn bộ file vào thư mục `video_input/` (hoặc thư mục trên Google Drive khi chạy Colab):

1. **Video:** định dạng `.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v`, `.webm` (mỗi video có tên gốc duy nhất, không dùng tên `manifest`).
2. **File phân nhóm `manifest.csv` *(khuyến nghị)*** — xem mẫu tại [examples/manifest.example.csv](examples/manifest.example.csv):
   ```csv
   video,cohort
   MVI_20011.mp4,public_calibration
   MVI_20012.mp4,public_test
   group_street_01.mp4,group_added
   group_street_02.mp4,group_test
   ```
   - `public_calibration`, `group_added`: dùng để hiệu chỉnh tham số trước/sau bổ sung dữ liệu nhóm.
   - `public_test`, `group_test`: dùng để so sánh định lượng giữa dữ liệu công khai và dữ liệu thực tế của nhóm.
3. **File nhãn ground-truth trùng tên video *(khuyến nghị)***:
   - **UA-DETRAC XML:** `<ten_video>.xml` (tự đọc khung hình, tọa độ box và cờ che khuất `0`/`1`).
   - **CSV tự gán nhãn:** `<ten_video>.csv` — xem mẫu tại [examples/annotations.example.csv](examples/annotations.example.csv):
     ```csv
     frame,object_id,x1,y1,x2,y2,motion,occluded
     0,car_1,120.0,210.0,200.0,275.0,steady,0
     ```
     - Cột bắt buộc: `frame` (bắt đầu từ `0`), `object_id`, `x1`, `y1`, `x2`, `y2`.
     - Cột tùy chọn: `motion` (`steady`, `turn`, `speed_change`, `turn_and_speed_change`, `slow_or_stopped`), `occluded` (`0` hoặc `1`). Nếu bỏ trống `motion`, hệ thống tự phân loại theo tọa độ.
   - Nếu video **không có file nhãn**, hệ thống vẫn chạy bình thường ở chế độ `tracker_proxy` (dùng chính quỹ đạo tracker làm tham chiếu).

---

## 5. Hướng dẫn cài đặt & chạy (User Guide)

### Cách 1: Chạy cục bộ hoặc trên server qua CLI

#### Bước 1 — Tạo môi trường ảo và cài đặt thư viện
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# (Tùy chọn) cài ở chế độ editable để dùng lệnh `dps-track` ở bất kỳ đâu:
pip install -e .
```
*(Khuyến nghị cài thêm `ffmpeg` trong `PATH` để video đầu ra tự chuyển sang chuẩn H.264 phát trực tiếp trên trình duyệt; nếu không có FFmpeg hệ thống vẫn giữ file `prediction_mp4v.mp4` xem bằng VLC).*

#### Bước 2 — Chạy thực nghiệm cơ bản
```bash
# Chạy không cần cài package:
python scripts/run_experiment.py --input video_input --output results

# Hoặc sau khi `pip install -e .`:
dps-track --input video_input --output results
```

#### Các chế độ thực nghiệm nâng cao
```bash
# 1. So sánh 2 thuật toán tracking: ByteTrack vs OC-SORT
python scripts/run_experiment.py --input video_input --output results --compare-trackers

# 2. So sánh model YOLO gốc vs model đã fine-tune trên dữ liệu nhóm
python scripts/run_experiment.py --input video_input --output results --fine-tuned-weights path/to/best.pt

# 3. Chạy kèm khảo sát ảnh hưởng độ phân giải (1.0x, 0.75x, 0.5x) & FPS (1x, 1/2x, 1/3x)
python scripts/run_experiment.py --input video_input --output results --env-ablation

# 4. Theo dõi nhiều loại đối tượng (vd: 2=car, 3=motorcycle, 0=person, 32=sports ball)
python scripts/run_experiment.py --input video_input --output results --classes 2 3

# 5. Tùy chỉnh tiền xử lý khử rung, Kalman Coasting và hiển thị video
python scripts/run_experiment.py --input video_input --output results \
    --horizons 1 3 5 10 15 20 \
    --trail-length 45 \
    --line-thickness 1 \
    --min-display-speed 1.0 \
    --max-coast-frames 8 \
    --coast-min-hits 5 \
    --stabilize-radius 15
# Hoặc tắt khử rung / tắt Kalman Coasting khi cần đối chứng:
python scripts/run_experiment.py --input video_input --output results --no-stabilize --no-kalman-coast

# 6. Đánh giá & xuất 5 biểu đồ riêng cho 1 ID xe cụ thể (không cần chạy lại YOLO):
python scripts/inspect_track.py --bundle results/run_.../video_xxx --list
python scripts/inspect_track.py --bundle results/run_.../video_xxx --track-id 5
```
Xem toàn bộ tùy chọn dòng lệnh bằng:
```bash
python scripts/run_experiment.py --help
```

---

### Cách 2: Chạy trên Google Colab (Khuyến nghị nếu máy không có GPU)

1. Tải file [dps_lab_de_tai_16_v2.ipynb](dps_lab_de_tai_16_v2.ipynb) lên Google Colab và chọn **Runtime → Change runtime type → GPU (T4 / A100)**.
2. Chạy lần lượt các cell từ đầu đến cell `config`:
   - Điều chỉnh các cờ ở cuối cell `config` nếu cần: `COMPARE_TRACKERS`, `FINE_TUNED_WEIGHTS`, `RUN_ENVIRONMENTAL_ABLATION`, hoặc các tham số trong `Config(...)`.
3. Ở cell `upload`, chọn chế độ nạp dữ liệu:
   - `INPUT_MODE = 'upload'`: chọn file trực tiếp từ máy tính.
   - `INPUT_MODE = 'drive'`: gắn Google Drive và trỏ `DRIVE_INPUT_DIR` tới thư mục chứa video + nhãn (khuyên dùng cho bộ dữ liệu lớn).
4. Chạy các cell định nghĩa hàm, cell `run` để chạy toàn bộ thực nghiệm, cell `view` để xem chi tiết từng video, và cell `download` để tải toàn bộ kết quả dưới dạng file `.zip`.

---

## 6. Giải thích kết quả đầu ra

Mỗi lần chạy tạo một thư mục `results/run_YYYYMMDD_HHMMSS_<id>/`:

### Cấp toàn bộ batch (`run_.../`)
- `index.html`: trang tổng hợp dẫn tới báo cáo từng video, bảng CSV và biểu đồ cấp batch.
- `batch_status.csv`, `batch_metrics.csv`: trạng thái và sai số chi tiết từng video.
- `comparison_by_source.csv`, `comparison_by_source_regime.csv`, `plots/comparison_by_source.png`: so sánh trực tiếp giữa **database công khai (`public_test`)** và **dữ liệu thực tế (`group_test`)** (cả theo từng horizon lẫn ngắn hạn/dài hạn).
- `calibration_grid.csv`, `calibration_before_after.csv`, `plots/calibration_before_after.png`: kết quả hiệu chỉnh Kalman Filter & EKF CTRV giữa `default_uncalibrated`, `public_only` và `public_plus_group_added`.
- *(Nếu chạy `--compare-trackers` hoặc `--fine-tuned-weights`)*: `tracker_comparison.csv`, `tracker_paired_forecasts.csv` (hoặc `weights_...`).
- *(Nếu chạy `--env-ablation`)*: `resolution_fps_study.csv` và `resolution_fps_study.png`.

### Cấp từng video (`run_.../video_<ten>_<hash>/`)
- `report.html`, `report.md`, `config.json`: báo cáo đầy đủ có video, bảng số liệu và biểu đồ.
- `prediction.mp4` (hoặc `prediction_mp4v.mp4`): video kết quả có vẽ khung xanh (`ID`), vệt quá khứ cyan dài (`45` frame) và 4 đường dự đoán mảnh (**Đỏ**: Linear, **Xanh dương**: Polynomial, **Cam**: Kalman, **Tím**: EKF; tự ẩn đường dự đoán khi xe đứng yên `speed ≈ 0`).
- `preprocessed_stabilized.mp4` *(nếu video có rung và được khử rung)*, `tables/stabilization_motion.csv`, `plots/stabilization_trajectory.png`.
- Các bảng trong `tables/`:
  - `summary_pooled.csv` & `plots/error_by_horizon.png`: sai số theo từng horizon `+1, +3, +5, +10, +15, +20`.
  - `summary_horizon_regime.csv`: tổng hợp dự đoán **ngắn hạn vs dài hạn**.
  - `summary_by_motion.csv` & `plots/error_by_motion.png`: phân tích khi đối tượng đi thẳng, rẽ hướng, đổi tốc độ hoặc đứng yên.
  - `summary_by_noise.csv` & `plots/noise_sensitivity.png`: độ nhạy với nhiễu tọa độ Gaussian ($\sigma = 0, 1, 3, 5\text{ px}$).
  - `tracking_localization_error.csv`, `summary_tracking_noise_ablation.csv` & `plots/tracking_noise_ablation.png`: phân tích **nhiễu tracking thực tế** (GT sạch vs tracker thực).
  - `kalman_coasting_observations.csv`, `kalman_coasting_summary.csv` & `plots/kalman_coasting_error.png`: kết quả ước lượng bù mất dấu bằng **Kalman Coasting** (tỷ lệ bắt lại ID, sai số vị trí & Mean IoU theo số frame mất dấu liên tiếp).
  - `summary_by_occlusion.csv`, `tracking_gaps.csv`, `tracking_labeled_objects.csv`, `segment_audit.csv`, `worst_predictions.csv`.

---

## 7. Chạy kiểm thử (Unit Tests)

```bash
python -m unittest discover -s tests -v
```
Bộ test chạy được ngay cả khi chỉ có thư viện chuẩn Python (kiểm tra `Config`, CLI, helper, cú pháp toàn bộ module) và tự động kích hoạt thêm nhóm test số học (`predictors`, `preprocessing`, `read_ua_detrac`) khi đã cài `numpy`, `pandas`, `opencv-python`.

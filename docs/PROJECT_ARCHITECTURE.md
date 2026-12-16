# Tài liệu Kỹ thuật Chi tiết — Hệ thống Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt (VSLR Studio)

Tài liệu này mô tả toàn bộ quy trình kỹ thuật từ dữ liệu thô, cách lấy mẫu khung hình, trích xuất đặc trưng khung xương, tăng cường dữ liệu, kiến trúc mô hình, quy trình huấn luyện trên Kaggle cho đến triển khai sản phẩm hoàn chỉnh (FastAPI + React + Docker).

---

## 1. Tổng quan Bài toán & Nguồn Dữ liệu

- **Mục tiêu:** Nhận diện từ/cụm từ Ngôn ngữ Ký hiệu Tiếng Việt (Vietnamese Sign Language Recognition — VSLR) từ video, ảnh tĩnh hoặc luồng webcam thời gian thực.
- **Nguồn dữ liệu thô:** Bộ dữ liệu Kaggle `aresusayhi/vsl-vietnamese-sign-languages` (QIPEDC) gồm:
  - **4.362 video `.mp4`** và file nhãn `Dataset/Labels/label.csv` (ghi nhận trong [eda_summary.json](file:///d:/Projects/PR/SignLanguage/reports/metrics/eda_summary.json)).
  - **3.315 lớp nhãn** (`num_classes = 3315`, ánh xạ trong [label_map.json](file:///d:/Projects/PR/SignLanguage/checkpoints/label_map.json)).
  - **Đặc thù phân bố:** Đa số các lớp chỉ có 1 video gốc; khoảng 550 lớp có 2–3 video đại diện cho các **biến thể vùng miền** (Bắc / Trung / Nam), trong đó nhiều từ cùng nhãn nhưng ký hiệu khác nhau hoàn toàn giữa các miền.

---

## 2. Quy trình Lấy mẫu & Trích xuất Đặc trưng (`4.362 × 30 × 249`)

Mã nguồn: [extract_landmarks.py](file:///d:/Projects/PR/SignLanguage/scripts/extract_landmarks.py), [extractor.py](file:///d:/Projects/PR/SignLanguage/src/features/extractor.py), cấu hình tại [base.yaml](file:///d:/Projects/PR/SignLanguage/configs/base.yaml).

### 2.1. Lấy mẫu khung hình từ Video (`read_video_frames`)
- Mỗi video `.mp4` được đọc bằng OpenCV (`cv2.VideoCapture`) và chuyển đổi hệ màu từ `BGR` sang `RGB`.
- Nếu tổng số khung hình `total > 30`, hệ thống lấy mẫu **30 khung hình phân bố đều** trên toàn bộ chiều dài video bằng `np.linspace(0, total - 1, 30, dtype=int)`.
- Sau khi trích xuất từng khung hình, chuỗi đặc trưng được nội suy tuyến tính (`resample_sequence`) để đảm bảo kích thước cố định **`T = 30` bước thời gian**.
- Đối với ảnh tĩnh, chuỗi đầu ra có `T = 30` lặp lại/nội suy từ vector đặc trưng của ảnh đó.

### 2.2. Trích xuất Khung xương với MediaPipe Tasks (`>= 1.0`)
Sử dụng đồng thời 2 mô hình MediaPipe Tasks ở chế độ `RunningMode.IMAGE` (`min_detection_confidence = 0.5`):
1. **Upper-Body Pose (`pose_landmarker_lite.task`):** lấy **25 điểm khớp phần thân trên** (chỉ số `0..24`, gồm mặt, vai, khuỷu tay, cổ tay, hông trên).
2. **2 Bàn tay (`hand_landmarker.task`):** tối đa `max_num_hands = 2`, mỗi bàn tay **21 điểm khớp**.

### 2.3. Chuẩn hóa Bất biến Tịnh tiến & Tỉ lệ
Để mô hình không phụ thuộc vào vị trí đứng hay kích thước người trong khung hình:
- **Pose (`normalize_pose_landmarks`):**
  - Dịch gốc tọa độ về **trung điểm hai vai** `(coords[11] + coords[12]) / 2`.
  - Chia tỉ lệ theo **độ rộng vai** `||coords[11] - coords[12]||`.
- **Mỗi bàn tay (`normalize_hand_landmarks`):**
  - Dịch gốc tọa độ về **cổ tay** (`coords[0]`).
  - Chia tỉ lệ theo khoảng cách từ cổ tay đến khớp gốc ngón giữa (`||coords[9] - coords[0]||`).

### 2.4. Vector Đặc trưng Hình học (`249 chiều / khung hình`)
Mỗi khung hình được mã hóa thành vector `249` chiều gồm 3 khối:
1. **Khối Pose (`83 chiều`):**
   - Tọa độ chuẩn hóa: `25 điểm × 3 (x, y, z) = 75 chiều`.
   - Đặc trưng hình học Pose (`POSE_GEOM_DIM = 8 chiều`): 4 góc gập khuỷu tay & dạng vai (`(11,13,15)`, `(12,14,16)`, `(13,11,12)`, `(14,12,11)`) + 4 khoảng cách từ hai cổ tay đến trung điểm vai và mũi.
2. **Khối Bàn tay 1 (`83 chiều`):**
   - Tọa độ chuẩn hóa: `21 điểm × 3 = 63 chiều`.
   - Đặc trưng hình học tay (`20 chiều`): 5 khoảng cách từ cổ tay đến 5 đầu ngón tay (`4, 8, 12, 16, 20`) + 15 góc gập các khớp ngón tay (`FINGER_ANGLE_TRIPLETS`).
3. **Khối Bàn tay 2 (`83 chiều`):** tương tự Bàn tay 1 (điền `0` nếu khung hình chỉ phát hiện 1 tay hoặc không thấy tay).

- **Tổng kết:** `83 + 83 + 83 = 249` chiều. Toàn bộ dữ liệu trích xuất được lưu thành [landmarks.npz](file:///d:/Projects/PR/SignLanguage/landmarks.npz) với `X.shape = (4362, 30, 249)` và `y.shape = (4362,)`.

---

## 3. Tăng cường Dữ liệu Bảo toàn Nhãn & Chiến lược Chia tập

Mã nguồn: [augmentation.py](file:///d:/Projects/PR/SignLanguage/src/data/augmentation.py), [train.py](file:///d:/Projects/PR/SignLanguage/scripts/train.py), [05_kaggle_retrain.ipynb](file:///d:/Projects/PR/SignLanguage/notebook/kaggle/05_kaggle_retrain.ipynb).

### 3.1. Kỹ thuật Augment trên chuỗi Landmark (`augment_sequence`)
Thay vì augment trên ảnh RGB (tốn tài nguyên và phải chạy lại MediaPipe), hệ thống augment trực tiếp trên tọa độ chuẩn hóa rồi tính lại toàn bộ đặc trưng hình học (`angles`, `distances`) để đảm bảo tính nhất quán vật lý:
1. **Xoay mặt phẳng Z (`rotate_landmarks_z`):** mô phỏng độ nghiêng nhẹ của camera/người ký hiệu.
2. **Nhiễu Gaussian (`gaussian_jitter_std`):** mô phỏng sai số định vị khớp của MediaPipe.
3. **Biến đổi tốc độ thời gian (`speed_factors`):** nội suy chuỗi theo hệ số tốc độ rồi lấy mẫu lại về `T = 30`.

### 3.2. Tham số Bảo toàn Ngữ nghĩa & Full-Data Training
Vì ngôn ngữ ký hiệu rất nhạy với góc cổ tay và hình dạng đầu ngón tay (chỉ lệch nhỏ có thể đổi sang từ khác), cấu hình augment được giữ ở mức nhẹ:
- **Tập Train (100% video gốc):** Đưa toàn bộ **4.362 video gốc** (giữ nguyên mọi biến thể vùng miền của cả 3.315 lớp) + `5` bản augment/video (`gaussian_jitter_std = 0.008`, `rotation_max_deg = 8.0°`, `speed_factors = [0.9, 1.0, 1.1]`).
- **Tập Validation:** Sinh `1` bản augment nhẹ độc lập/video (`jitter = 0.005`, `rotation = 5.0°`, `speed = [0.95, 1.0, 1.05]`, seed `SEED + 999`) để theo dõi hội tụ và chọn `best_checkpoint` mà không làm mất biến thể vùng miền khỏi tập train.

---

## 4. Kiến trúc Các Mô hình & Huấn luyện

Dự án so sánh 2 nhóm mô hình trên cùng bộ đặc trưng `(30, 249)`:

### 4.1. Nhóm Học máy Cổ điển (`Classical ML`)
Vì không nhận trực tiếp chuỗi 3D, hàm `aggregate_sequence_features` gộp 30 khung hình bằng `mean` và `std` theo trục thời gian, tạo vector **`498 chiều`** (`2 × 249`):
- **LinearSVC (`svm`):** `StandardScaler` + `LinearSVC` (hoặc `SGDClassifier(loss="hinge")` trên Kaggle).
- **MLP (`mlp`):** `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(256, 128))`.
- **Random Forest (`random_forest`):** `RandomForestClassifier(n_estimators=200)`.

### 4.2. Nhóm Học sâu Chuỗi thời gian (`Deep Learning`)
Nhận trực tiếp tensor chuỗi **`(batch, 30, 249)`**:
- **BiLSTM (`bilstm` — [sequence_rnn.py](file:///d:/Projects/PR/SignLanguage/src/models/sequence_rnn.py)):** `LSTM` 2 tầng hai chiều (`hidden_size = 128`, `out_dim = 256`, `dropout = 0.3`), lấy hidden state bước cuối qua lớp `Linear(256, 3315)` (`1.635.315` tham số).
- **Transformer (`transformer` — [transformer.py](file:///d:/Projects/PR/SignLanguage/src/models/transformer.py)):** Chiếu đầu vào `Linear(249, 128)` → `TransformerEncoder` 3 tầng (`nhead = 4`, `dim_feedforward = 256`, `dropout = 0.2`) → Mean Pooling theo thời gian → `Linear(128, 3315)` (`857.075` tham số).
- **Cấu hình tối ưu hóa:** `AdamW`, `CosineAnnealingLR` (`100 epochs`), `CrossEntropyLoss(label_smoothing=0.1)`, lưu checkpoint tốt nhất theo `val_acc` (`*_best.pt`).

### 4.3. Kết quả Đánh giá Ghi nhận (trên `reports/metrics/`)
| Mô hình | File Checkpoint | Accuracy (Val) | Top-5 Acc | Unseen Video Acc | Latency (ms/mẫu) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Transformer** | [transformer_best.pt](file:///d:/Projects/PR/SignLanguage/checkpoints/transformer_best.pt) | **97.52%** | **97.68%** | **72.55%** | **0.026 ms** |
| **MLP** | [mlp_best.pkl](file:///d:/Projects/PR/SignLanguage/checkpoints/mlp_best.pkl) | 97.24% | 97.60% | 70.00% | 0.031 ms |
| **BiLSTM** | [bilstm_best.pt](file:///d:/Projects/PR/SignLanguage/checkpoints/bilstm_best.pt) | 96.46% | 96.81% | 60.91% | 0.041 ms |
| **Random Forest** | [random_forest_best.pkl](file:///d:/Projects/PR/SignLanguage/checkpoints/random_forest_best.pkl) | 43.42% | — | 36.00% | 0.639 ms |
| **LinearSVC (local)** | [svm_best.pkl](file:///d:/Projects/PR/SignLanguage/checkpoints/svm_best.pkl) | 31.58% | — | 40.73% | 0.019 ms |

*(Lưu ý: Bảng trên phản ánh kết quả lưu trong [reports/metrics](file:///d:/Projects/PR/SignLanguage/reports/metrics) từ đợt chạy `All-Classes Augmented Holdout` 100 epochs và `Balanced Local Retrain` cho SVM. Khi chạy lại notebook `05_kaggle_retrain.ipynb` mới với chế độ Full-Data 4.362 video, các chỉ số sẽ được cập nhật tương ứng.)*

---

## 5. Kiến trúc Sản phẩm & Triển khai (`FastAPI + React + Docker`)

### 5.1. Backend API ([api/main.py](file:///d:/Projects/PR/SignLanguage/api/main.py), [predict.py](file:///d:/Projects/PR/SignLanguage/api/routers/predict.py), [predictor.py](file:///d:/Projects/PR/SignLanguage/src/inference/predictor.py))
- Nạp sẵn `label_map.json`, `svm`, `mlp`, `bilstm`, `transformer` khi khởi động (`random_forest` nạp lười khi được chọn do dung lượng ~980 MB).
- Các endpoint chính:
  - `GET /api/v1/health`: Trạng thái API và danh sách mô hình khả dụng.
  - `POST /api/v1/predict`: Nhận file ảnh hoặc video upload, trích xuất chuỗi 30 khung hình và trả về Top-5 nhãn dự đoán.
  - `POST /api/v1/predict_frames`: Nhận cửa sổ trượt 30 khung hình từ webcam để suy luận liên tục.
  - `POST /api/v1/landmarks_preview`: Trả tọa độ 2D Pose + Hands tức thời để vẽ khung xương lên canvas.
  - `GET /api/v1/reports`: Trả dữ liệu benchmark và lịch sử huấn luyện cho phần trực quan hóa.

### 5.2. Frontend Web (`React + TypeScript + Tailwind + Vite`)
Mã nguồn tại [frontend/src](file:///d:/Projects/PR/SignLanguage/frontend/src), bố cục 1 trang cuộn mượt với hiệu ứng `ScrollReveal` và `CountUp`:
- **Giới thiệu — Dữ liệu — Trích xuất — Mô hình:** Trình bày quy trình, biểu đồ so sánh các mô hình và đường cong học tập.
- **Demo Sản phẩm ([WebcamStudio.tsx](file:///d:/Projects/PR/SignLanguage/frontend/src/components/WebcamStudio.tsx), [StudioPage.tsx](file:///d:/Projects/PR/SignLanguage/frontend/src/components/StudioPage.tsx)):**
  - **Realtime Webcam:** Chọn thiết bị camera, nút **Lật gương**, nút **Bắt đầu nhận diện / Dừng nhận diện**, hiển thị **khung xương liên tục** trên canvas 4:3, cơ chế **Sliding Window 30 khung hình** (suy luận mỗi 10 khung hình), kiểm tra ngưỡng tỉ lệ khung hình có tay (`MIN_HAND_FRAME_RATIO = 0.35`) và thanh chỉnh ngưỡng tin cậy tối thiểu.
  - **Upload Video / Hình ảnh:** Tải trực tiếp file `.mp4/.avi/.mov/.webm` hoặc ảnh để kiểm thử Top-5 xác suất.
  - Hỗ trợ chuyển đổi **Light / Dark Mode**.

### 5.3. Đóng gói & Chạy với Docker ([Dockerfile](file:///d:/Projects/PR/SignLanguage/Dockerfile), [docker-compose.yml](file:///d:/Projects/PR/SignLanguage/docker-compose.yml))
- Service `api` (`python:3.11-slim`, cổng `8000`): Cài đặt thư viện hệ thống cho OpenCV & MediaPipe (`libgl1`, `libegl1`, `libgles2`, `libglib2.0-0`, `libgomp1`), giảm log thừa bằng `--no-access-log --log-level warning` và `GLOG_minloglevel=2`.
- Service `web` (Nginx phục vụ bản build React, cổng `3000:80`).
- Khởi chạy toàn bộ hệ thống bằng 1 lệnh:
  ```powershell
  docker compose up --build
  ```

# Tài liệu Tổng hợp Thiết kế Dự án — Vietnamese Sign Language Recognition (VSLR)

Tài liệu này tổng hợp các quyết định thiết kế, định hướng nghiên cứu và kiến trúc kỹ thuật đã thống nhất cho đồ án môn **Pattern Recognition**.

---

## 1. Mục tiêu & Định hướng
- **Bài toán:** Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt (Vietnamese Sign Language Recognition).
- **Tính chất:** Kết hợp giữa **nghiên cứu – phân tích – so sánh các kiến trúc mô hình** (phục vụ báo cáo môn học) và **đóng gói thành sản phẩm Web hoàn chỉnh** (FastAPI + Streamlit).

---

## 2. Phạm vi Phát triển theo Phiên bản
| Phiên bản | Phạm vi bài toán | Trạng thái |
| :--- | :--- | :--- |
| **v1 (Hiện tại)** | Nhận diện **chữ số và chữ cái đơn giản** | Đang triển khai |
| **v2 (Mở rộng)** | Nhận diện **cụm từ cần kết hợp nhiều động tác liên tục** | Định hướng sau v1 |

---

## 3. Dữ liệu & Quy trình Huấn luyện (Trực tiếp trên Kaggle ➔ Phục vụ ở Local)
- **Bộ dữ liệu:** Thuần **VSL** (`aresusayhi/vsl-vietnamese-sign-languages`), đọc và xử lý trực tiếp trên Kaggle (`/kaggle/input/...`), **không tải 20 GB dữ liệu về máy cá nhân**.
- **Xử lý bài toán ít dữ liệu (~3 video/nhãn):**
  - **Landmark-level Data Augmentation** (`src/data/augmentation.py`, chỉ áp dụng lên tập Train của từng fold để tránh Data Leakage): Gaussian Jittering, Rotation ($-15^\circ$ đến $+15^\circ$), Temporal Warping / Speed Perturbation.
  - **Chiến lược đánh giá:** **3-Fold Stratified Cross-Validation** (mỗi fold dùng 2 video gốc + các bản augment để train, đánh giá trên 1 video gốc hoàn toàn chưa thấy).
- **Pipeline chạy trực tiếp trên Kaggle (`kaggle/`, `scripts/`):**
  - `kaggle/01_eda_dataset.ipynb` & `kaggle/02_inspect_and_extract_v1.ipynb`: Khảo sát dữ liệu, kiểm tra `.npz` và lọc nhãn v1.
  - `scripts/prepare_v1_labels.py` & `scripts/extract_landmarks.py`: Lọc chữ cái & số (v1) từ `Dataset/Labels/label.csv` và trích xuất đa luồng trên Kaggle ra `/kaggle/working/processed/landmarks.npz`.
  - `scripts/train.py`: Train 3-Fold CV trên Kaggle GPU, sau đó tải mỗi `checkpoints/` và `reports/metrics/` về máy cá nhân để chạy Web.

---

## 4. Biểu diễn Đặc trưng Đầu vào (Input Representation)
Thiết kế theo hướng **Skeleton / Landmarks + Đặc trưng Hình học Chuẩn hóa** để vừa đạt độ chính xác cao ở v1, vừa mở rộng mượt mà lên v2:

- **Phiên bản 1 (Chữ cái & Số):**
  - Sử dụng `mediapipe.tasks.python.vision.HandLandmarker` trích xuất **21 điểm khớp 3D `(x, y, z)`** của bàn tay.
  - **Chuẩn hóa bất biến (Translation & Scale Normalization):** Dời gốc tọa độ về cổ tay (landmark `0`) và chia cho khoảng cách chuẩn (cổ tay `0` ➔ khớp gốc ngón giữa `9`).
  - **Đặc trưng hình học (Feature Engineering):** Tính thêm góc uốn các đốt ngón tay và khoảng cách tương đối từ đầu ngón tay tới cổ tay.
  - **Thống nhất đầu vào Ảnh & Video:**
    - Ảnh tĩnh: vector đặc trưng 1 frame ($v \in \mathbb{R}^D$).
    - Video / chuỗi webcam: ma trận chuỗi $X \in \mathbb{R}^{T \times D}$ (nhóm ML cổ điển dùng tổng hợp `mean`/`std`; nhóm Deep Learning dùng trực tiếp chuỗi $T$ frames).
- **Định hướng Phiên bản 2 (Cụm từ động):**
  - Giữ nguyên pipeline `HandLandmarker` của v1, bổ sung `PoseLandmarker` (khớp vai, khuỷu tay) và đạo hàm thời gian (vận tốc chuyển động khớp $\Delta v_t = v_t - v_{t-1}$).

---

## 5. Các Nhóm Kiến trúc Mô hình So sánh (Phương án A)
Đánh giá công bằng trên cùng tập chia `train / val / test` cố định với 3 thế hệ mô hình:
1. **Classical ML (Baseline):** `SVM`, `Random Forest`, `MLP` (trên đặc trưng hình học chuẩn hóa).
2. **Sequence RNN:** `LSTM`, `BiLSTM`, `GRU` (mô hình hóa chuỗi thời gian).
3. **Attention / Graph:** `Transformer` (hoặc `ST-GCN`) (mô hình hóa quan hệ không gian – thời gian).

**Bộ chỉ số đánh giá chuẩn:**
- `Accuracy`, `Macro-F1`, `Precision`, `Recall`
- `Confusion Matrix` (phân tích các cặp chữ cái/số dễ nhầm lẫn)
- `Inference Latency (ms)` (đánh giá khả năng chạy realtime trên Web)

---

## 6. Kiến trúc Sản phẩm Web (FastAPI + Streamlit)
- **Backend (`api/` — FastAPI):**
  - Nạp trọng số từ `checkpoints/` và dùng chung `src/features/extractor.py` với lúc huấn luyện để tránh sai lệch tiền xử lý.
  - Cung cấp endpoint kiểm tra trạng thái (`/api/v1/health`) và dự đoán theo kiến trúc mô hình được chọn (`/api/v1/predict`).
- **Frontend (`app/` — Streamlit):**
  - **3 chế độ Demo nhận diện:**
    1. Upload **Hình ảnh**
    2. Upload **Video**
    3. Nhận diện **Realtime trực tiếp qua Webcam**
  - **Trang Phân tích & So sánh (`app/pages/`):** Đọc kết quả từ `reports/` để hiển thị bảng so sánh, biểu đồ và nhận xét nghiên cứu phục vụ bảo vệ đồ án.

---

## 7. Môi trường & Công nghệ Đã Kiểm chứng
- **Môi trường ảo:** `.venv` sử dụng **Python `3.11.16`** (quản lý bằng `uv`).
- **Các thư viện chính trong `.venv`:**
  - `mediapipe 1.4.0` *(Lưu ý: bản `>= 1.0` đã bỏ `mp.solutions`, dùng API `mediapipe.tasks`)*
  - `torch 2.15.0+cpu`, `scikit-learn 1.9.1`, `numpy 2.4.6`, `pandas 3.1.2`, `opencv-python 5.1.0.95`
  - `fastapi 0.168.0`, `uvicorn 0.57.0`, `streamlit 1.68.0`, `pytest 9.2.0`

---

## 8. Lộ trình Thực hiện Tiếp theo
1. Chạy `kaggle/01_eda_dataset.ipynb` trên Kaggle để chốt danh sách nhãn chữ cái & số cho **v1**.
2. Cập nhật `configs/base.yaml` và hoàn thiện `src/features/extractor.py` theo chuẩn `mediapipe.tasks`.
3. Tạo tập đặc trưng chuẩn & chia `train/val/test` trên Kaggle.
4. Huấn luyện, thực hiện Ablation Study và xuất kết quả cho 3 nhóm mô hình (Classical ML, RNN, Transformer).
5. Hoàn thiện `src/inference/predictor.py`, các endpoint FastAPI và 3 chế độ Demo trên Streamlit.
6. Kiểm thử end-to-end (`pytest`) và tổng hợp số liệu vào báo cáo môn học.

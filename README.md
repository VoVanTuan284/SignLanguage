# Vietnamese Sign Language Recognition (VSLR)

Đồ án môn **Pattern Recognition** — Nghiên cứu, phân tích và so sánh các kiến trúc mô hình nhận diện Ngôn ngữ Ký hiệu Tiếng Việt, đồng thời triển khai thành ứng dụng Web sử dụng **FastAPI** + **Streamlit**.

## Kiến trúc tổng thể & Luồng làm việc

Dự án được thiết kế theo mô hình **Huấn luyện trên Kaggle ➔ Phục vụ trên Web Local**:

1. **Kaggle (`kaggle/`, `configs/`, `src/`)**:
   - Đọc trực tiếp bộ dữ liệu trên Kaggle (`/kaggle/input/...`).
   - Dùng chung mã nguồn trích xuất đặc trưng (`src/features/extractor.py`) và mô hình (`src/models/`) để huấn luyện các kiến trúc khác nhau (Classical ML, LSTM/BiLSTM/GRU, Transformer).
   - Xuất trọng số (`checkpoints/`) và kết quả đánh giá (`reports/metrics/`, `reports/figures/`).
2. **Local Web (`api/`, `app/`)**:
   - **FastAPI (`api/`)**: Nạp trọng số từ `checkpoints/` và cung cấp REST API dự đoán.
   - **Streamlit (`app/`)**: Giao diện demo nhận diện trực tiếp và dashboard so sánh hiệu năng các mô hình từ `reports/`.

## Khởi chạy nhanh ở Local

1. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
2. Khởi động Backend FastAPI:
   ```bash
   uvicorn api.main:app --reload --port 8000
   ```
3. Khởi động Frontend Streamlit (mở terminal mới):
   ```bash
   streamlit run app/Home.py
   ```
4. Kiểm tra test cơ bản:
   ```bash
   pytest
   ```

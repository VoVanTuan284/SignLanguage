# Vietnamese Sign Language Recognition (VSLR)

Đồ án môn **Pattern Recognition** — Nghiên cứu, phân tích và so sánh các kiến trúc mô hình nhận diện Ngôn ngữ Ký hiệu Tiếng Việt, đồng thời triển khai thành ứng dụng Web sử dụng **FastAPI** + **Streamlit**.

## Luồng làm việc: Huấn luyện trên Kaggle ➔ Phục vụ trên Web Local

### 1. Trên Kaggle (EDA, Trích xuất đặc trưng & Huấn luyện)
1. Tạo Kaggle Notebook (bật GPU T4/P100) và gắn dataset `aresusayhi/vsl-vietnamese-sign-languages`.
2. Clone repo và chạy pipeline trích xuất + huấn luyện 3-Fold CV:
   ```bash
   !git clone <repo-url> /kaggle/working/SignLanguage
   %cd /kaggle/working/SignLanguage
   !python scripts/extract_landmarks.py
   !python scripts/train.py --config configs/mediapipe_ml.yaml
   !python scripts/train.py --config configs/sequence_rnn.yaml
   !python scripts/train.py --config configs/transformer_stgcn.yaml
   ```
3. Tải `checkpoints/` và `reports/` từ Kaggle Output về đúng thư mục ở máy local.

### 2. Trên máy Local (Chạy Web FastAPI + Streamlit & Test)
1. Kích hoạt môi trường ảo `.venv`:
   ```powershell
   .venv\Scripts\activate
   uv pip install -r requirements.txt
   ```
2. Khởi động Backend FastAPI:
   ```powershell
   uvicorn api.main:app --reload --port 8000
   ```
3. Khởi động Frontend Streamlit (mở terminal mới):
   ```powershell
   streamlit run app/Home.py
   ```
4. Chạy kiểm thử:
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```

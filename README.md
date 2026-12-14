# Vietnamese Sign Language Recognition (VSLR)

Đồ án môn **Pattern Recognition** — Nghiên cứu, phân tích và so sánh các kiến trúc mô hình nhận diện Ngôn ngữ Ký hiệu Tiếng Việt, đồng thời triển khai thành ứng dụng Web sử dụng **FastAPI** + **Streamlit**.

## Luồng làm việc: Làm việc trực tiếp trên Kaggle ➔ Chạy Web ở Local

Không cần tải 20 GB dataset về máy cá nhân: toàn bộ EDA, trích xuất đặc trưng và huấn luyện chạy trực tiếp trên **Kaggle**.

### 1. Trên Kaggle (EDA, Lọc nhãn v1, Trích xuất & Huấn luyện)
1. Mở Kaggle Notebook (bật GPU T4/P100) và gắn dataset `aresusayhi/vsl-vietnamese-sign-languages`.
2. Clone repo và chạy tuần tự:
   ```bash
   !git clone <repo-url> /kaggle/working/SignLanguage
   %cd /kaggle/working/SignLanguage
   !python scripts/prepare_v1_labels.py
   !python scripts/extract_landmarks.py --labels-file /kaggle/working/processed/v1_labels.txt
   !python scripts/train.py --config configs/mediapipe_ml.yaml
   !python scripts/train.py --config configs/sequence_rnn.yaml
   !python scripts/train.py --config configs/transformer_stgcn.yaml
   ```
3. Tải `checkpoints/` và `reports/` (nhẹ, chỉ vài MB) từ Kaggle Output về máy cá nhân.

### 2. Trên máy Local (Chỉ chạy Web FastAPI + Streamlit & Test)
```powershell
.venv\Scripts\activate
uvicorn api.main:app --reload --port 8000
streamlit run app/Home.py
```
Kiểm thử:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

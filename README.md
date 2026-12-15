# Vietnamese Sign Language Recognition (VSLR)

Đồ án môn **Pattern Recognition** — Nghiên cứu, phân tích và so sánh các kiến trúc mô hình nhận diện toàn bộ bộ dữ liệu Ngôn ngữ Ký hiệu Tiếng Việt (`4.362` video, `3.315` nhãn), đồng thời triển khai thành ứng dụng Web sử dụng **FastAPI** + **Streamlit**.

## Luồng làm việc: Huấn luyện toàn bộ trên Kaggle ➔ Phục vụ Web ở Local

### 1. Trên Kaggle (Trích xuất 2 bàn tay & Huấn luyện toàn bộ dataset)
Mở Kaggle Notebook (bật **Internet: On**, **GPU T4**, gắn dataset `aresusayhi/vsl-vietnamese-sign-languages`) và chạy trực tiếp:
```python
!rm -rf /kaggle/working/SignLanguage
!git clone https://github.com/VoVanTuan284/SignLanguage.git /kaggle/working/SignLanguage
%cd /kaggle/working/SignLanguage

!pip install -q mediapipe
!python scripts/extract_landmarks.py --workers 4
!python scripts/train.py --config configs/mediapipe_ml.yaml
!python scripts/train.py --config configs/sequence_rnn.yaml
!python scripts/train.py --config configs/transformer_stgcn.yaml

!zip -r /kaggle/working/vslr_results.zip checkpoints reports
```
Sau khi chạy xong, tải `vslr_results.zip` về giải nén vào `checkpoints/` và `reports/` ở máy local.

### 2. Trên máy Local (Chạy Web FastAPI + Streamlit & Test)
```powershell
.venv\Scripts\activate
uvicorn api.main:app --reload --port 8000
streamlit run app/Home.py
```
Kiểm thử:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

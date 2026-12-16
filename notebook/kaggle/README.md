# Thư mục huấn luyện trên Kaggle

Thư mục này chứa các notebook thực nghiệm chạy trên môi trường Kaggle GPU.

## Quy trình gợi ý
1. Tạo Kaggle Notebook mới và gắn bộ dữ liệu Ngôn ngữ Ký hiệu Tiếng Việt vào `/kaggle/input/...`.
2. Clone repository này vào Kaggle Notebook để dùng chung mã nguồn `src/`:
   ```bash
   !git clone <repo-url> /kaggle/working/SignLanguage
   ```
3. Chạy lần lượt các notebook:
   - `01_eda_and_preprocess.ipynb`: Khám phá dữ liệu, trích xuất landmarks bằng `src.features.extractor`.
   - `02_train_classical_ml.ipynb`: Huấn luyện SVM, Random Forest, MLP.
   - `03_train_deep_learning.ipynb`: Huấn luyện LSTM, BiLSTM, GRU, Transformer.
   - `04_ablation_comparison.ipynb`: Tổng hợp metrics, vẽ confusion matrix và bảng so sánh.
4. Tải các file kết quả từ Kaggle Output về đặt vào đúng thư mục ở local:
   - Trọng số mô hình ➔ `checkpoints/`
   - File metrics (`.json`, `.csv`) ➔ `reports/metrics/`
   - Biểu đồ, confusion matrix (`.png`) ➔ `reports/figures/`

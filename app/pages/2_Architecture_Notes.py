"""Streamlit page: Research notes & architecture overview."""

import streamlit as st

st.set_page_config(page_title="Kiến trúc & Nhận xét", page_icon="🧠", layout="wide")
st.title("🧠 Tổng quan Kiến trúc & Nhận định Nghiên cứu")

st.markdown(
    """
### Các nhóm kiến trúc thử nghiệm
1. **Classical ML + MediaPipe Landmarks** (`SVM`, `Random Forest`, `MLP`): Nhẹ, tốc độ suy luận nhanh, phụ thuộc nhiều vào kỹ thuật trích xuất đặc trưng hình học.
2. **Sequence RNN** (`LSTM`, `BiLSTM`, `GRU`): Nắm bắt tốt ngữ cảnh thời gian của chuỗi ký hiệu động.
3. **Transformer / ST-GCN**: Mô hình hóa quan hệ không gian - thời gian giữa các khớp tay và tư thế cơ thể.
"""
)

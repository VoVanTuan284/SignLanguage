"""Streamlit main page for interactive Vietnamese Sign Language Recognition demo."""

import streamlit as st
from app.utils.api_client import check_api_health

st.set_page_config(
    page_title="VSLR - Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt",
    page_icon="🤟",
    layout="wide",
)

st.title("🤟 Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt (VSLR)")
st.caption("Đồ án môn Pattern Recognition — Nghiên cứu, so sánh kiến trúc mô hình & Ứng dụng Web")

with st.sidebar:
    st.header("Cấu hình Demo")
    health = check_api_health()
    if health.get("status") == "ok":
        st.success("FastAPI Backend: Đang hoạt động")
    else:
        st.warning("FastAPI Backend: Chưa kết nối (chạy `uvicorn api.main:app --reload`)")

    available_models = health.get("available_models") or ["svm", "bilstm", "transformer"]
    selected_model = st.selectbox("Chọn kiến trúc mô hình", available_models)

st.info(
    f"Mô hình đang chọn: **{selected_model}**. "
    "Tải lên video ký hiệu hoặc bật webcam để kiểm thử sau khi kết nối checkpoint từ Kaggle."
)

uploaded_file = st.file_uploader("Tải lên video/ảnh ký hiệu", type=["mp4", "avi", "mov", "jpg", "png"])
if uploaded_file is not None:
    st.write(f"Đã chọn tệp: `{uploaded_file.name}`")

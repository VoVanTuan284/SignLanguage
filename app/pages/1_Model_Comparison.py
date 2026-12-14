"""Streamlit page: Model comparison & ablation results from Kaggle reports."""

from pathlib import Path
import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title="So sánh Mô hình", page_icon="📊", layout="wide")
st.title("📊 Phân tích & So sánh các Kiến trúc Mô hình")

metrics_dir = Path("reports/metrics")
metric_files = list(metrics_dir.glob("*.json")) if metrics_dir.exists() else []

if not metric_files:
    st.info(
        "Chưa có file kết quả trong `reports/metrics/`. "
        "Sau khi huấn luyện và đánh giá trên Kaggle, hãy tải các file `.json` về thư mục này."
    )
else:
    rows = []
    for path in metric_files:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            data.setdefault("model", path.stem)
            rows.append(data)
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

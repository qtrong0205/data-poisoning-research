import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from PIL import Image
from demo.core.cloud_storage import ensure_cloud_data_or_stop
from demo.core.inference import predict_image
from demo.core.labels import load_class_names
from demo.components import show_prediction

ensure_cloud_data_or_stop()

st.title("Baseline — Image Classification")
st.write("Dự đoán lớp bệnh trên ảnh lá bằng checkpoint baseline.")
upload = st.file_uploader("Tải ảnh lá cây", type=["jpg", "jpeg", "png", "webp"], key="baseline_upload")
if upload:
    image = Image.open(upload).convert("RGB")
    st.image(image, caption="Ảnh đầu vào", width="stretch")
    top_k = st.slider("Số lớp hiển thị", 1, 10, 5)
    if st.button("Dự đoán bằng Baseline", type="primary"):
        with st.spinner("Đang chạy inference..."):
            try:
                predictions = predict_image(image, "baseline", top_k)
                names, mapping_path = load_class_names()
                show_prediction("Kết quả Baseline", predictions, names)
                if mapping_path is None:
                    st.warning("Không tìm thấy data/splits/class_to_idx.json; đang hiển thị Class 0..37.")
            except Exception as exc:
                st.error(str(exc))
else:
    st.caption("Chưa có ảnh đầu vào.")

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

st.title("⚔️ Label Flipping Attack")
st.write("So sánh dự đoán của Baseline và model được train trên dữ liệu tấn công Label Flipping.")
st.caption(
    "💡 Nhánh này minh họa mô hình **Tấn công Label Flipping** (`results/label_flipping/`). "
    "Để xem kết quả & so sánh checkpoint sau khi khôi phục bằng **Loss-based Filtering** (cũng dùng mã kịch bản `E-LF*`), "
    "chuyển sang trang **Loss-based Filtering Defense** ở thanh bên trái."
)
upload = st.file_uploader("Tải ảnh lá cây", type=["jpg", "jpeg", "png", "webp"], key="lf_upload")
if upload:
    image = Image.open(upload).convert("RGB")
    st.image(image, caption="Ảnh đầu vào", width="stretch")
    top_k = st.slider("Số lớp hiển thị", 1, 10, 5)
    if st.button("So sánh Baseline và Label Flipping", type="primary"):
        names, _ = load_class_names()
        try:
            with st.spinner("Đang chạy inference..."):
                baseline = predict_image(image, "baseline", top_k)
                poisoned = predict_image(image, "label_flipping", top_k)
            left, right = st.columns(2)
            with left: show_prediction("Baseline", baseline, names)
            with right: show_prediction("Label Flipping model", poisoned, names)
        except Exception as exc:
            st.error(str(exc))
    st.info(
        "Ảnh tải lên không được gán nhãn poison tại đây. Đây chỉ là so sánh output "
        "của hai model; đánh giá tác động của LF cần metrics trên test set có ground truth."
    )
else:
    st.caption("Tải ảnh để so sánh hai mô hình.")

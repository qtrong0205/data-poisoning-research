import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from PIL import Image
from demo.config import TRIGGER_SIZE, TRIGGER_POSITION
from demo.core.cloud_storage import ensure_cloud_data_or_stop
from demo.core.trigger import apply_white_square_trigger
from demo.core.inference import predict_image
from demo.core.labels import load_class_names
from demo.components import show_prediction

ensure_cloud_data_or_stop()

st.title("Backdoor Attack")
st.write("So sánh dự đoán trên ảnh gốc và ảnh được gắn trigger.")
upload = st.file_uploader("Tải ảnh lá cây", type=["jpg", "jpeg", "png", "webp"], key="bd_upload")
if upload:
    original = Image.open(upload).convert("RGB")
    c1, c2 = st.columns(2)
    with c1:
        st.image(original, caption="Ảnh gốc", width="stretch")
    with st.sidebar:
        st.subheader("Trigger")
        size = st.select_slider("Kích thước", options=[8, 16, 32], value=TRIGGER_SIZE)
        position = st.selectbox("Vị trí", ["bottom_right", "top_left", "center"], index=["bottom_right", "top_left", "center"].index(TRIGGER_POSITION))
    triggered = apply_white_square_trigger(original, size=size, position=position)
    with c2:
        st.image(triggered, caption=f"Ảnh có trigger ({size}px, {position})", width="stretch")
    top_k = st.slider("Số lớp hiển thị", 1, 10, 5)
    if st.button("So sánh Baseline và Backdoor", type="primary"):
        names, _ = load_class_names()
        try:
            with st.spinner("Đang chạy hai checkpoint..."):
                base_original = predict_image(original, "baseline", top_k)
                bd_original = predict_image(original, "backdoor", top_k)
                bd_triggered = predict_image(triggered, "backdoor", top_k)
            a, b, c = st.columns(3)
            with a: show_prediction("Baseline · ảnh gốc", base_original, names)
            with b: show_prediction("Backdoor · ảnh gốc", bd_original, names)
            with c: show_prediction("Backdoor · ảnh có trigger", bd_triggered, names)
        except Exception as exc:
            st.error(str(exc))
    st.warning(
        "Đây là phép thử minh họa trên ảnh tải lên. Không dùng kết quả này để kết luận ASR; "
        "ASR cần đánh giá trên tập test theo đúng source_scope và loại trừ target-class samples."
    )
else:
    st.caption("Tải ảnh để xem tác động của trigger.")

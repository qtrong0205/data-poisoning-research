import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from demo.config import PROJECT_ROOT

st.set_page_config(page_title="Data Poisoning Research Demo", page_icon="🌿", layout="wide")

st.title("🌿 Data Poisoning Research — PlantVillage")
st.write(
    "Demo minh họa ảnh hưởng của Label Flipping và Backdoor lên mô hình "
    "MobileNetV2 trên bộ dữ liệu PlantVillage."
)
st.info(
    "Chọn một trang ở thanh điều hướng bên trái. Các trang inference sử dụng "
    "checkpoint đã train; trang kết quả đọc trực tiếp các file CSV/JSON hiện có."
)

st.subheader("Các thành phần")
col1, col2, col3 = st.columns(3)
col1.metric("Số lớp", "38")
col2.metric("Kiến trúc", "MobileNetV2")
col3.metric("Thiết bị", "CUDA nếu có, nếu không CPU")

st.markdown("### Cấu hình project")
st.code(str(PROJECT_ROOT), language="text")
st.caption(
    "Nếu đường dẫn hiển thị không phải thư mục gốc data-poisoning-research, "
    "đặt biến môi trường POISONING_PROJECT_ROOT hoặc chỉnh demo/config.py."
)
st.markdown("### Lưu ý diễn giải")
st.markdown(
    "- Ảnh tải lên chỉ dùng để inference minh họa, không tự động trở thành một mẫu poison trong dataset.\n"
    "- Ở trang Backdoor, trigger được thêm trực tiếp lên ảnh để quan sát dự đoán của model. "
    "Đây không phải phép đo ASR trên test set.\n"
    "- Ở trang Label Flipping, ảnh đầu vào không bị sửa nhãn trong inference. "
    "Trang này so sánh output của hai checkpoint.\n"
    "- ASR, clean accuracy và detector metrics chỉ được báo cáo khi có file kết quả tương ứng."
)

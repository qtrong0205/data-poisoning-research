import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from demo.config import PROJECT_ROOT
from demo.core.cloud_storage import ensure_cloud_data_or_stop

st.set_page_config(page_title="Data Poisoning Research Demo", page_icon="🌿", layout="wide")

cloud_info = ensure_cloud_data_or_stop()

st.title("🌿 Data Poisoning Research — PlantVillage")
st.write(
    "Demo minh họa trực quan dự đoán của mô hình **Baseline** và ảnh hưởng của hai cuộc tấn công dữ liệu "
    "(**Backdoor**, **Label Flipping**) lên mô hình MobileNetV2 trên bộ dữ liệu PlantVillage."
)
st.info(
    "Chọn một trong ba trang (**Baseline**, **Backdoor**, **Label Flipping**) ở thanh điều hướng bên trái. "
    "Danh sách nhãn lớp và các checkpoint mô hình được tải tự động theo yêu cầu từ dữ liệu cục bộ hoặc **Cloudflare R2**."
)

st.subheader("Các thành phần")
col1, col2, col3 = st.columns(3)
col1.metric("Số lớp", "38")
col2.metric("Kiến trúc", "MobileNetV2")
col3.metric("Thiết bị", "CUDA nếu có, nếu không CPU")

st.markdown("### Cấu hình project")
st.code(str(PROJECT_ROOT), language="text")
st.caption(
    "Nếu đường dẫn hiển thị không phải thư mục gốc project, "
    "đặt biến môi trường POISONING_PROJECT_ROOT hoặc chỉnh demo/config.py."
)
st.markdown("### Lưu ý diễn giải")
st.markdown(
    "- Ảnh tải lên chỉ dùng để inference minh họa, không tự động trở thành một mẫu poison trong dataset.\n"
    "- Ở trang **Backdoor**, trigger được thêm trực tiếp lên ảnh để quan sát dự đoán của model. "
    "Đây không phải phép đo ASR trên test set.\n"
    "- Ở trang **Label Flipping**, ảnh đầu vào không bị sửa nhãn trong inference. "
    "Trang này so sánh trực tiếp output của hai checkpoint Baseline và Label Flipping."
)

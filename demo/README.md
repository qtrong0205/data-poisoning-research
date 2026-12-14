# Data Poisoning Research — Streamlit Demo

## 1. Cấu trúc

```text
demo/
  app.py
  config.py
  components.py
  requirements.txt
  core/
    cloud_storage.py
    project_adapter.py
    model_loader.py
    inference.py
    labels.py
    trigger.py
  pages/
    1_Baseline.py
    2_Backdoor.py
    3_Label_Flipping.py
```

Các trang chỉ gọi các hàm dùng chung trong `core/` và `components.py`.

## 2. Đặt thư mục

Thư mục `demo` nằm tại thư mục gốc repository:

```text
data-poisoning-plantvillage/
  demo/
  src/
  data/
  results/
```

Nếu đặt ở nơi khác, cấu hình biến môi trường `POISONING_PROJECT_ROOT` trỏ đến thư mục gốc repository.

## 3. Kiểm tra cấu hình trước khi chạy

Mở `demo/config.py` và kiểm tra:

- `MODEL_BUILDER_MODULE`: module chứa hàm `build_model`.
- `DATA_SETUP_MODULE`: module chứa `create_transform`.
- `CHECKPOINTS`: ba checkpoint demo (`baseline`, `backdoor`, `label_flipping`).
- `CLASS_MAPPING_PATH`: `data/splits/class_to_idx.json`.
- `IMAGE_SIZE`: phải trùng với kích thước ảnh khi train. Mặc định hiện tại là `224`.

Adapter có thử một số module path phổ biến. Nếu project đang dùng package path khác, chỉ cần sửa hai biến module trong `config.py`. Khi cấu hình Cloudflare R2 trong `.streamlit/secrets.toml` (mục `[r2]`), ứng dụng sẽ tự tải `class_to_idx.json` và các checkpoint theo yêu cầu nếu chưa có sẵn cục bộ.

## 4. Cài đặt và chạy

Từ thư mục gốc repository:

```bash
pip install -r demo/requirements.txt
```

Cài `torch` và `torchvision` theo đúng phiên bản CPU/CUDA của môi trường. Sau đó:

```bash
python -m streamlit run demo/app.py
```

## 5. Các trang

- **Baseline**: upload ảnh lá cây, dự đoán lớp bệnh bằng checkpoint Baseline.
- **Backdoor**: so sánh dự đoán của Baseline trên ảnh gốc với Backdoor model trên ảnh gốc và ảnh gắn trigger.
- **Label Flipping**: so sánh trực tiếp dự đoán của Baseline và checkpoint Label Flipping trên cùng một ảnh.

## 6. Giới hạn cần hiểu đúng

- Trang **Backdoor** tạo trigger minh họa bằng patch hình vuông (mặc định 16px, `bottom_right`, màu trắng, có thể đổi kích thước/vị trí trên thanh bên). Đây không phải đánh giá ASR trên test set.
- ASR phải được tính trên test samples thuộc source scope, loại trừ target class theo protocol thí nghiệm.
- Trang **Label Flipping** không đổi nhãn ảnh tải lên. Poisoning xảy ra trong dữ liệu train, không phải thao tác biến đổi ảnh ở thời điểm inference.

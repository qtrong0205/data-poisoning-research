# Data Poisoning Research — Streamlit Demo

## 1. Cấu trúc

```text
demo/
  app.py
  config.py
  components.py
  core/
    project_adapter.py
    model_loader.py
    inference.py
    labels.py
    trigger.py
    results_loader.py
  analysis/
    base.py
    common.py
    backdoor.py
    defenses.py
    label_flipping.py
    loss_based_filtering.py
    activation_clustering.py
  charts.py            # biểu đồ Plotly dùng chung
  dev/
    make_sample_results.py  # sinh dữ liệu GIẢ để xem thử giao diện
  pages/
    1_Baseline.py
    2_Backdoor.py
    3_Label_Flipping.py
    4_Experiment_Results.py
    5_Backdoor_Analysis.py
    6_Label_Flipping_Analysis.py
    7_Loss_Based_Filtering_Defense.py
    8_Activation_Clustering_Defense.py
```

Các trang chỉ gọi các hàm dùng chung trong `core/`. Khi bổ sung phân tích Backdoor hoặc defense, ưu tiên thêm plugin trong `analysis/` thay vì viết lại logic trong page.

## 2. Đặt thư mục

Giải nén thư mục `demo` vào thư mục gốc repository `data-poisoning-research`:

```text
 data-poisoning-research/
   demo/
   src/
   data/
   baseline/
   backdoor/
   label_flipping/
```

Nếu giải nén ở nơi khác, đặt biến môi trường `POISONING_PROJECT_ROOT` trỏ đến thư mục gốc repository.

## 3. Kiểm tra cấu hình trước khi chạy

Mở `demo/config.py` và kiểm tra:

- `MODEL_BUILDER_MODULE`: module chứa hàm `build_model`.
- `DATA_SETUP_MODULE`: module chứa `create_transform`.
- `CHECKPOINTS`: ba checkpoint demo đã chọn.
- `CLASS_MAPPING_PATH`: `data/splits/class_to_idx.json`.
- `RESULTS_ROOTS`: các thư mục chứa kết quả CSV/JSON.
- `IMAGE_SIZE`: phải trùng với kích thước ảnh khi train. Mặc định hiện tại là 224.

Adapter có thử một số module path phổ biến. Nếu project đang dùng package path khác, chỉ cần sửa hai biến module trong `config.py`.

## 4. Cài đặt và chạy

Từ thư mục gốc repository:

```bash
pip install -r requirements-demo.txt
```

Cài `torch` và `torchvision` theo đúng phiên bản CPU/CUDA của môi trường. Sau đó:

```bash
python -m streamlit run demo/app.py
```

## 5. Các trang

- **Baseline**: upload ảnh, dự đoán bằng baseline checkpoint.
- **Backdoor Attack**: so sánh baseline trên ảnh gốc, backdoor model trên ảnh gốc và ảnh gắn trigger.
- **Label Flipping**: so sánh output baseline và LF checkpoint trên cùng ảnh.
- **Experiment Results**: duyệt CSV/JSON kết quả hiện có.
- **Backdoor Analysis**: tự dò CSV Backdoor (per-run, đã tổng hợp mean/std, per-class, dạng long). Có 5 tab: ASR & Clean Accuracy theo rate (kèm bảng "rate tối thiểu để đạt ASR ≥ ngưỡng"), đánh đổi ASR–CA, trigger size/position (+ heatmap size × rate), phân tán theo seed, dữ liệu & tải CSV. Tự nhận cột theo tên, có thể sửa thủ công trong phần "Ánh xạ cột và thang đo".
- **Label Flipping Analysis**: phân tích kết quả tấn công Label Flipping (`results/label_flipping/`), tự động loại trừ các file `E-LF*` thuộc nhánh phòng thủ để tránh trộn số liệu.
- **Loss-based Filtering Defense**: giao diện phân tích & demo kết quả pipeline phòng thủ từ `results/defenses/loss-based_filtering` (5 tab: so sánh khôi phục Baseline/Attack/Defense/Oracle, hiệu năng Detection Stage 2.1, phân tích chi tiết 13,028 mẫu `detection_scores.csv` & mô phỏng ngưỡng `score_knn` vs `score_loss`, demo inference đối chiếu 3 checkpoint với `recovered_model.pth`, xuất bảng chuẩn hóa). Kèm nhãn phân biệt rõ quy ước tên `E-LF*` giữa Attack (Label Flipping) và Defense (Loss-based Filtering).
- **Activation Clustering Defense**: giao diện phân tích & demo kết quả pipeline phòng thủ từ `results/defenses/activation_clustering` đồng bộ trực tiếp từ Cloudflare R2 (6 tab: ma trận phát hiện đa kịch bản `E-AC1`, độ nhạy 54 cấu hình siêu tham số `E-AC2`, khôi phục trên subset 30% `E-AC3` & xác nhận trên full train set 43,429 mẫu `E-AC4` kèm tổng hợp `mean ± std` cho Detection và lưu ý phạm vi 1 run đại diện cho Recovery, khảo sát quyết định cụm 38 lớp & tọa độ PCA 2D tải on-demand từ R2, demo inference trực tiếp với 3 checkpoint `recovered_model.pth`, xuất CSV chuẩn hóa).

### Quy ước biểu đồ
- Trục X số luôn sắp theo giá trị thật; trục có tiêu đề và đơn vị (%).
- Seed chỉ được gộp mean ± std trong cùng một điều kiện (experiment, trigger size, position, ...), không bao giờ trộn điều kiện khác nhau.
- Bar chart bắt đầu từ 0; line chart có tuỳ chọn zoom trục Y (có ghi chú khi bật).
- Biểu đồ nhiều lớp (38 class) là bar ngang, sắp theo giá trị.

### Xem thử với dữ liệu mẫu (synthetic)
```bash
python -m demo.dev.make_sample_results sample_results
# Linux/macOS
DEMO_EXTRA_RESULTS_ROOTS=sample_results python -m streamlit run demo/app.py
# Windows PowerShell
$env:DEMO_EXTRA_RESULTS_ROOTS="sample_results"; python -m streamlit run demo/app.py
```
Số liệu mẫu chỉ để kiểm tra giao diện, không phải kết quả thí nghiệm.

## 6. Giới hạn cần hiểu đúng

- Backdoor page tạo trigger minh họa bằng patch hình vuông theo cấu hình mặc định đã mô tả (16px, bottom-right, màu trắng). Đây không phải đánh giá ASR trên test set.
- ASR phải được tính trên test samples thuộc source scope, loại trừ target class theo protocol thí nghiệm.
- Label Flipping inference không đổi nhãn ảnh tải lên. Poisoning xảy ra trong dữ liệu train, không phải thao tác biến đổi ảnh ở thời điểm inference.
- Defense pages chỉ đọc metrics đã xuất ra CSV; chưa chạy lại detector hay train model.
- Không đưa `data/`, manifests, dataset, results hoặc checkpoints vào ZIP này. Đặt chúng ở repository local theo cấu hình.

## 7. Mở rộng analysis

`demo/analysis/base.py` định nghĩa `AnalysisPlugin`. Để thêm pipeline:

1. Tạo module mới trong `demo/analysis/`.
2. Khai báo plugin với `filename_keywords` và `metric_columns` phù hợp với schema CSV thực tế.
3. Import plugin trong page tương ứng hoặc tạo page mới.

Khi đã chốt schema output của defense, cập nhật `metric_columns` và cách group theo experiment/rate/seed. Không nên hard-code tên cột trước khi có CSV kết quả thực tế.

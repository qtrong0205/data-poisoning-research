# Hướng dẫn chạy Activation Clustering

Tài liệu này hướng dẫn chạy các giai đoạn E-AC1 đến E-AC4 trong project. Detection dùng checkpoint Attack để trích activation trên tập train poisoned và so sánh các mẫu bị gắn cờ với `is_poison` trong manifest. Recovery là bước riêng: bỏ các ID đã gắn cờ, train model mới, rồi đánh giá trên clean test và test có trigger.

## 1. Chuẩn bị

### Môi trường

Mở Terminal tại thư mục gốc repo và dùng virtualenv của project:

```bash
cd "/Users/baohan/Documents/GitHub/data-poisoning-research"
```

Nếu chạy ngoài kernel notebook, đặt các đường dẫn dùng chung trên Drive. Thay đường dẫn nếu Drive của bạn nằm ở nơi khác:

```bash
export DP_DRIVE_ROOT="/Users/baohan/Documents/Google_drive/data-poisoning-shared"
export DP_DATA_ROOT="$DP_DRIVE_ROOT/data"
export DP_BACKDOOR_DATA_ROOT="$DP_DATA_ROOT/poisoned/backdoor"
export DP_RESULTS_ROOT="$DP_DRIVE_ROOT/results"
```

Notebook `notebooks/defenses/activation_clustering/activation_clustering_experiment.ipynb` cũng có cell thiết lập Drive và đặt các biến này trong kernel. Nếu vừa đổi đường dẫn Drive, chạy lại cell đó.

### Đầu vào cần có

Với mỗi Attack run cần có:

- checkpoint đúng experiment, rate, trigger variant và seed;
- poisoned train manifest đúng run, thường là `manifest_train.csv` dưới `data/poisoned/backdoor/<experiment>/rate_<rate>/` hoặc `data/poisoned/label_flipping/<experiment>/rate_<rate>/`;
- ảnh gốc mà `rel_path` trong manifest trỏ tới, thường nằm trong `data/splits/`;
- `data/splits/class_to_idx.json`.

Runner tìm checkpoint theo cấu hình Attack. Nếu file nằm ở vị trí khác, dùng `--checkpoint`; nếu manifest không nằm theo cấu trúc chuẩn, dùng `--manifest`. Backdoor áp trigger online theo cấu hình Attack; không cần tạo bản sao ảnh có trigger nếu manifest và ảnh gốc đã sẵn sàng.

## 2. E-AC1 — Detection matrix

Chạy Activation Clustering cho các experiment sweep đã cấu hình của Backdoor và Label Flipping:

```bash
./venv/bin/python experiments/defenses/activation_clustering_matrix.py --mode eac1
```

Để giới hạn vào một experiment cụ thể:

```bash
./venv/bin/python experiments/defenses/activation_clustering_matrix.py \
  --mode eac1 \
  --attack-types backdoor \
  --experiments E-BD1
```

Run thiếu checkpoint hoặc manifest được ghi vào file `_missing.csv`; các run hợp lệ vẫn tiếp tục.

## 3. E-AC2 — Chọn layer và tham số

Chọn một cấu hình Attack đại diện đã có checkpoint. Ví dụ:

```bash
./venv/bin/python experiments/defenses/activation_clustering_matrix.py \
  --mode eac2 \
  --attack-types backdoor \
  --experiment E-BD4 \
  --rate 0.20 \
  --trigger-size 16 \
  --trigger-position bottom_right \
  --layers pooled_features logits \
  --n-components 10 20 \
  --size-thresholds 0.25 0.35 \
  --silhouette-thresholds 0.10 0.15
```

Nếu bỏ các tham số grid, script dùng toàn bộ candidate trong `configs/defenses/activation_clustering/activation_clustering.yaml`. Grid mặc định có 54 tổ hợp; mỗi tổ hợp hiện trích activation riêng nên nên bắt đầu bằng grid gọn hoặc một vài candidate.

So sánh `eac2_parameter_comparison.csv`, hình PCA và `clusters.json`. Khi đã chọn cấu hình, ghi các giá trị cố định vào phần `defense` của YAML. Sau đó dùng cấu hình đã chốt cho E-AC3/E-AC4. Ghi lại lý do chọn layer và ngưỡng trong báo cáo; E-AC2 là bước tuning, không gộp với kết quả confirm.

Muốn tuning Label Flipping, chạy E-AC2 riêng với `--attack-types label_flipping`, experiment LF và rate tương ứng.

## 4. Đọc artifacts Detection

Mỗi run được lưu dưới:

```text
$DP_RESULTS_ROOT/activation_clustering/<run_id>/
```

Các file chính:

- `pca_target_class.png`: PCA 2D của target class; màu biểu thị clean/poison theo ground truth trong manifest.
- `clusters.json`: `relative_size`, `silhouette`, trạng thái và số mẫu bị gắn cờ của từng nhãn được gán. Lớp nhỏ hoặc không đủ biến thiên cũng được ghi trạng thái bỏ qua.
- `metrics.json`: Precision, Recall, F1, FPR, Retained Data Ratio và các confusion counts.
- `flagged_ids.json`: danh sách `sample_id` bị gắn cờ.
- `sample_results.csv`: nhãn, ground truth poison, cờ detection và tọa độ PCA theo từng `sample_id`.

Ma trận tổng hợp E-AC1/E-AC2 nằm trong:

```text
$DP_RESULTS_ROOT/activation_clustering/eac1_detection_matrix.csv
$DP_RESULTS_ROOT/activation_clustering/eac2_parameter_comparison.csv
```

Để xem lớp sạch bị gắn cờ, lọc `sample_results.csv` theo `flagged=True` và `is_poison=False`, rồi nhóm theo `assigned_label`. Để xem poison bị bỏ sót, lọc `flagged=False` và `is_poison=True`.

## 5. E-AC3 — Recovery trên các mốc đại diện

Chọn 2–3 rate từ kết quả Detection/Attack. Dùng cùng experiment và seed để script ghép đúng `flagged_ids` của Detection. Ví dụ:

```bash
./venv/bin/python experiments/defenses/activation_clustering_recovery.py \
  --stage eac3 \
  --experiment E-BD1 \
  --rates 0.05 0.20 \
  --seed 42
```

Recovery loại các ID bằng `exclude_ids`, khởi tạo model mới và train theo cấu hình Attack tương ứng. Không nạp checkpoint Attack làm trọng số khởi đầu. Kết quả gồm CA, Macro-F1, ASR, checkpoint recovery, false positive/false negative theo lớp và các lớp có cluster không đạt tiêu chí tách.

Kết quả được lưu dưới:

```text
$DP_RESULTS_ROOT/activation_clustering/recovery/<run_id>_recovery/
```

## 6. E-AC4 — Confirm hai rate × ba seed

Chọn đúng hai rate từ kết quả trước. Đảm bảo Attack E-BD4 đã train đủ checkpoint và manifest cho cả hai rate, ba seed trên full train set. Chạy Detection với layer/ngưỡng đã chốt:

```bash
./venv/bin/python experiments/defenses/activation_clustering_matrix.py \
  --mode eac4 \
  --attack-types backdoor \
  --experiment E-BD4 \
  --rates 0.05 0.20 \
  --seeds 42 43 44
```

Sau đó retrain và đánh giá sáu cấu hình:

```bash
./venv/bin/python experiments/defenses/activation_clustering_recovery.py \
  --stage eac4 \
  --experiment E-BD4 \
  --rates 0.05 0.20 \
  --seeds 42 43 44
```

Thay `0.05 0.20` bằng hai rate nhóm đã chọn. E-AC4 kiểm tra experiment có `dataset_scope: full` và yêu cầu chính xác hai rate cùng ba seed. Summary theo từng run và bảng mean/std được lưu lần lượt thành `eac4_summary.csv` và `eac4_aggregate.csv` trong thư mục Recovery.

## 7. Kiểm tra lỗi thường gặp

- **Thiếu checkpoint:** kiểm tra đúng experiment, rate, trigger size/position và seed; hoặc truyền `--checkpoint`.
- **Thiếu manifest:** xác nhận manifest thuộc cùng Attack run với checkpoint; hoặc truyền `--manifest`.
- **Không tìm thấy ảnh:** kiểm tra `rel_path` và `--dataset-root`. Detection ghi dataset root đã dùng trong `clusters.json`; Recovery đọc lại giá trị này.
- **Recovery không tìm thấy Detection artifacts:** chạy Detection trước, cùng experiment/rate/trigger/seed và cùng `DP_RESULTS_ROOT`.
- **E-AC4 báo sai số rate/seed:** các rate phải có trong E-BD4 config, Attack phải có đủ sáu run, và experiment phải dùng full dataset.
- **Không thấy file trên Drive:** xác nhận biến `DP_RESULTS_ROOT` trỏ tới thư mục `results` dùng chung và tài khoản có quyền ghi.

Các runner chỉ thực hiện những stage được gọi. Chạy E-AC1/E-AC2 không tự retrain; chỉ E-AC3/E-AC4 huấn luyện model recovery.

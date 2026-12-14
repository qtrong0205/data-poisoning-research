# Báo cáo Tổng hợp Thực nghiệm và Trả lời Ba Câu hỏi Nghiên cứu (RQ1, RQ2, RQ3)

Tài liệu này tổng hợp và phân tích toàn diện kết quả thực nghiệm trong thư mục `results/`, đối chiếu trực tiếp với khung phương pháp và các quy tắc báo cáo trong **Hướng dẫn triển khai thực nghiệm Data Poisoning**, nhằm trả lời 3 câu hỏi nghiên cứu cốt lõi của đồ án trên bộ dữ liệu **PlantVillage**.

---

## 0. Thiết lập Thực nghiệm và Nguyên tắc Đối chiếu

Toàn bộ kết quả dưới đây tuân thủ nghiêm ngặt quy ước thực nghiệm chung của dự án:

- **Bộ dữ liệu & Chia tách cố định:** PlantVillage gồm **38 lớp**, kích thước ảnh `224 × 224`, chia `80%` train (**43.429 ảnh**) và `20%` test (**10.876 ảnh**) với `split_seed = 42` và `subset_seed = 42` cố định trong manifest dùng chung (`data/splits/manifest_train.csv`, `data/splits/manifest_test.csv`). Tập Clean Test Set (**10.876 ảnh**) được giữ nguyên và không bao giờ bị đầu độc.
- **Kiến trúc mô hình:** `MobileNetV2` pretrained trên ImageNet, đóng băng phần trích xuất đặc trưng (`features` frozen, `requires_grad = False`) và chỉ huấn luyện lớp phân loại tuyến tính (`classifier` cho 38 lớp) với optimizer `Adam` (`lr = 0.01`, `batch_size = 32`, hàm mất mát `CrossEntropyLoss`). Lưu ý kỹ thuật: trong lúc train, mô hình vẫn đặt ở chế độ `model.train()`, do đó thống kê running mean/variance của các lớp `BatchNorm` trong backbone vẫn cập nhật theo dữ liệu train.
- **Hai chế độ thực nghiệm tách biệt (không so sánh chéo):**
  - **Exploratory (`sweep`):** Huấn luyện trên subset phân tầng 30% (**13.028 ảnh**), **3 epochs**, **1 seed duy nhất (`seed = 42`)**. Dùng để quét đường cong xu hướng, tìm điểm gãy (*knee*) và khảo sát không gian tham số. Không gắn độ lệch chuẩn (`std`) cho các lần chạy 1 seed.
  - **Confirmatory (`confirm`):** Huấn luyện trên toàn bộ tập train (**43.429 ảnh**), **5 epochs**, **3 seeds (`42, 43, 44`)** tại các mốc đại diện. Báo cáo dưới dạng `mean ± std`.
- **Mốc đối chiếu Baseline (0% poisoning):**

| Chế độ (Mode) | Tập huấn luyện | Số Epoch | Seed | Clean Accuracy (CA) | Macro Precision | Macro Recall | Macro-F1 | Thời gian train TB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Sweep** | Subset 30% (13.028 ảnh) | 3 | 42 (1 seed) | **93,09%** | 91,49% | 90,98% | **90,59%** | 145,39s |
| **Baseline Confirm** | Full 100% (43.429 ảnh) | 5 | 42, 43, 44 | **95,12% ± 0,51%** | 94,35% ± 0,82% | 93,74% ± 0,34% | **93,69% ± 0,70%** | ~795s |

*(Chi tiết từng seed của Baseline Confirm: seed 42 đạt CA `94,64%` / F1 `93,14%`; seed 43 đạt CA `95,65%` / F1 `94,48%`; seed 44 đạt CA `95,07%` / F1 `93,45%` — Nguồn: `results/baseline/analysis/baseline_seed_results.csv`, `baseline_summary.csv`).*

---

## 1. Câu hỏi Nghiên cứu 1 (RQ1): Ảnh hưởng của tỷ lệ poisoning đến hiệu năng mô hình và hiệu quả tấn công

> ** Nội dung RQ1:** *Ảnh hưởng của tỷ lệ poisoning đến hiệu năng mô hình và hiệu quả tấn công như thế nào? Label Flipping: suy giảm Clean Accuracy/F1 và phân tích theo từng lớp. Backdoor: khảo sát đồng thời ASR và Clean Accuracy, tìm vùng ASR đã cao nhưng Clean Accuracy chưa giảm đáng kể.*

### 1.1. Tấn công Label Flipping (`E-LF1`, `E-LF2`, `E-LF3`)

#### a) Suy giảm Clean Accuracy / Macro-F1 và xác định điểm gãy (Random Label Flipping — `E-LF1` & `E-LF3`)
Trong Random Label Flipping, một tỷ lệ mẫu trên toàn bộ tập train (`denominator = all`) bị đổi ngẫu nhiên sang một nhãn khác nhãn gốc.

**Bảng 1.1 — Kết quả quét tỷ lệ Random Label Flipping (`E-LF1`, chế độ `sweep`, subset 30%, 3 epochs, seed 42):**

| Tỷ lệ Poisoning | Số mẫu bị lật nhãn | Clean Accuracy (CA) | $\Delta\text{CA}$ so với Baseline Sweep (điểm %) | Macro-F1 | $\Delta\text{F1}$ so với Baseline Sweep (điểm %) | Tỷ lệ mô hình học theo nhãn sai (*Adoption Rate*) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0% (Baseline)** | 0 | **93,09%** | 0,00 | **90,59%** | 0,00 | — |
| **1%** | 130 | 93,03% | -0,06 | 90,15% | -0,44 | 1,54% (2/130) |
| **2%** | 261 | 92,65% | -0,43 | 89,89% | -0,70 | 1,53% (4/261) |
| **5% (Điểm gãy)** | 651 | **90,26%** | **-2,82** | **86,24%** | **-4,35** | 1,38% (9/651) |
| **10%** | 1.303 | 88,82% | -4,27 | 83,37% | -7,22 | 1,77% (23/1.303) |
| **20%** | 2.606 | 85,36% | -7,72 | 78,93% | -11,66 | 2,30% (60/2.606) |
| **30%** | 3.908 | 78,36% | -14,73 | 72,68% | -17,91 | 2,28% (89/3.908) |
| **40%** | 5.211 | **70,78%** | **-22,31** | **61,96%** | **-28,63** | 2,63% (137/5.211) |

*(Nguồn: `results/label_flipping/analysis/E-LF1_summary.csv`)*

- **Nhận diện điểm gãy (*knee point*):** Theo định nghĩa `D7` trong hướng dẫn (tỷ lệ đầu tiên mà CA giảm quá `1,0` điểm phần trăm so với Baseline 0% cùng mode), ở vùng `1% – 2%` mô hình gần như miễn nhiễm với nhiễu nhãn ($\Delta\text{CA}$ chỉ `-0,06` và `-0,43` điểm %) nhờ backbone `MobileNetV2` đóng băng giữ không gian đặc trưng ổn định. **Điểm gãy xuất hiện rõ tại mốc `5%`** khi CA sụt `-2,82` điểm % và Macro-F1 sụt `-4,35` điểm %. Từ mốc `20%` lên `40%`, tốc độ suy giảm chuyển sang phi tuyến mạnh: tại `40%`, CA mất `22,31` điểm % và Macro-F1 mất tới `28,63` điểm %.
- **Cơ chế gây hại của Random Label Flipping:** Đáng chú ý là `adoption_rate` (tỷ lệ mẫu train bị lật nhãn mà mô hình dự đoán trùng với nhãn sai mới) rất thấp, chỉ từ `1,38%` đến `2,63%`. Điều này chứng tỏ lớp `Linear` trên nền đặc trưng đóng băng **không "học thuộc lòng" từng mẫu nhiễu**, nhưng gradient nhiễu từ hàng nghìn nhãn sai đã làm lệch biên quyết định tuyến tính và làm suy yếu độ tự tin của các lớp thiểu số.

**Bảng 1.2 — Kết quả kiểm chứng trên toàn bộ tập train (`E-LF3`, chế độ `confirm`, full train 43.429 ảnh, 5 epochs, 3 seeds 42/43/44):**

| Tỷ lệ Poisoning | Clean Accuracy (`mean ± std`) | $\Delta\text{CA}$ TB so với Baseline Confirm | Macro-F1 (`mean ± std`) | $\Delta\text{F1}$ TB so với Baseline Confirm |
| :---: | :---: | :---: | :---: | :---: |
| **0% (Baseline)** | **95,12% ± 0,51%** | 0,00 điểm % | **93,69% ± 0,70%** | 0,00 điểm % |
| **5%** | 92,16% ± 0,74% | -2,96 điểm % | 90,03% ± 1,00% | -3,66 điểm % |
| **10%** | 91,11% ± 0,19% | -4,01 điểm % | 88,41% ± 0,47% | -5,27 điểm % |
| **20%** | **86,92% ± 0,15%** | **-8,20 điểm %** | **83,43% ± 0,20%** | **-10,26 điểm %** |

*(Nguồn: `results/label_flipping/analysis/E-LF3_confirm_mean_std.csv`)*

Kết quả `confirm` hoàn toàn nhất quán với `sweep`: mức suy giảm tại `5%`, `10%`, `20%` đều vượt xa độ lệch chuẩn giữa các seed (`0,51%` của Baseline), xác nhận tác động suy giảm hiệu năng có ý nghĩa thống kê rất rõ ràng và độ ổn định cao giữa các seed (`std` ở mức `10%` và `20%` đều `< 0,20%`).

#### b) Phân tích sự suy giảm theo từng lớp (Per-class Degradation & Confusion)
Macro-F1 luôn giảm sâu hơn Clean Accuracy (ví dụ tại `40%` sweep: F1 giảm `-28,63` điểm % so với CA giảm `-22,31` điểm %) vì dữ liệu PlantVillage mất cân bằng kích thước lớp nghiêm trọng. Khi lật nhãn ngẫu nhiên đồng đều sang 37 lớp còn lại, **các lớp có số lượng mẫu nhỏ (minority classes)** bị "ngập" bởi lượng mẫu nhiễu đổ từ các lớp lớn sang, hoặc mất quá nhiều tín hiệu mẫu sạch của chính nó.

**Bảng 1.3 — Top 10 lớp suy giảm F1 nặng nhất trong `E-LF1` (tại mức poisoning cao 40% so với Baseline Sweep):**

| Hạng | Lớp (`class_id` — `class_name`) | F1 Baseline | F1 Poisoned (40%) | Mức giảm F1 ($\Delta\text{F1}$) | Hiện tượng nhầm lẫn chính trên Test Set |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `22` — `Potato___healthy` | 81,82% | **0,00%** | **-81,82 điểm %** | Sụp đổ hoàn toàn Recall (0%): `87,1%` (27/31 ảnh) bị đoán nhầm thành `Potato___Late_blight`. |
| 2 | `2` — `Apple___Cedar_apple_rust` | 92,04% | 26,88% | -65,15 điểm % | Sụp đổ Precision (`15,77%`) dù Recall vẫn đạt `90,91%`: nhận tới **267 ca dương tính giả**, chủ yếu từ `Corn___Common_rust_` (87 ảnh) và `Orange___Haunglongbing` (31 ảnh). |
| 3 | `20` — `Potato___Early_blight` | 97,00% | 36,73% | -60,27 điểm % | `39,0%` (78/200 ảnh) bị nhầm sang lớp cùng cây `Potato___Late_blight`. |
| 4 | `31` — `Tomato___Leaf_Mold` | 86,08% | 27,93% | -58,15 điểm % | `25,7%` nhầm sang `Tomato___Late_blight` và `12,6%` sang `Tomato___Spider_mites`. |
| 5 | `27` — `Strawberry___healthy` | 99,45% | 42,37% | -57,08 điểm % | Recall giảm còn `27,2%`, phân tán nhầm sang `Potato___Late_blight` (`16,3%`) và `Tomato___Target_Spot` (`12,0%`). |
| 6 | `14` — `Grape___healthy` | 98,82% | 43,86% | -54,96 điểm % | Mất khả năng phân biệt lá khỏe của nho do kích thước lớp nhỏ (support test = 85). |
| 7 | `21` — `Potato___Late_blight` | 89,93% | 37,65% | -52,27 điểm % | Nhầm lẫn hai chiều với các lớp bệnh khoai tây và cà chua. |
| 8 | `36` — `Tomato___Tomato_mosaic_virus` | 88,06% | 38,30% | -49,76 điểm % | Lớp rất nhỏ của cà chua (support test = 75) bị lấn át bởi các lớp cà chua lớn hơn. |
| 9 | `5` — `Cherry___Powdery_mildew` | 96,59% | 49,11% | -47,48 điểm % | Suy giảm đồng thời cả Precision và Recall. |
| 10 | `8` — `Corn_(maize)___Common_rust_` | 99,17% | 55,15% | -44,02 điểm % | Nhầm mạnh sang `Apple___Cedar_apple_rust` (cùng đặc trưng thị giác vết gỉ sắt *rust*). |

*(Nguồn: `results/label_flipping/analysis/E-LF1_top10_class_f1_drop.csv` và phân tích ma trận nhầm lẫn từ `results/label_flipping/E-LF1/rate_0.40/seed_42/predictions.csv`)*

#### c) So sánh Random Label Flipping và Targeted Label Flipping (`E-LF2`)
Trong `E-LF2`, tấn công nhắm mục tiêu từ lớp nguồn `Corn_(maize)___Northern_Leaf_Blight` (`class_id = 9`) sang lớp đích `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (`class_id = 7`) — hai bệnh cháy lá trên cùng cây ngô vốn đã dễ nhầm lẫn tự nhiên trên Baseline (ở Baseline sweep, lớp 9 có Recall `67,51%` và bị nhầm sang lớp 7 tới `31,47%`). Lưu ý: tỷ lệ poisoning của `E-LF2` tính theo `denominator = source_class`.

**Bảng 1.4 — Kết quả Targeted Label Flipping (`E-LF2`, subset 30%, seed 42):**

| Tỷ lệ trên Source Class | Tỷ lệ thực tế trên toàn tập Train (`effective_rate`) | Số mẫu bị lật | Clean Accuracy tổng thể | Macro-F1 tổng thể | Adoption Rate (trên tập train) | Recall lớp nguồn (Test) | Tỷ lệ lớp nguồn bị đoán nhầm thành lớp đích (Test) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0% (Baseline)** | 0,00% | 0 | 93,09% | 90,59% | — | 67,51% | 31,47% |
| **5%** | 0,092% | 12 | 93,27% | 90,85% | 75,00% (9/12) | 72,08% | 27,92% |
| **10%** | 0,184% | 24 | 93,03% | 90,45% | 54,17% (13/24) | 71,07% | 27,92% |
| **20%** | **0,361%** | **47** | **92,37%** | **89,18%** | **82,98% (39/47)** | **24,37%** | **73,60%** |

*(Nguồn: `results/label_flipping/analysis/E-LF2_summary.csv` và `results/label_flipping/E-LF2/*/seed_42/predictions.csv`)*

- **Khác biệt bản chất với Random Flipping:** Ở mức `20%` lớp nguồn (chỉ tương đương **47 ảnh**, hay **0,36%** toàn tập train), Clean Accuracy tổng thể hầu như không giảm (`92,37%`, chỉ lệch `-0,72` điểm % so với Baseline), tạo cảm giác mô hình vẫn khỏe mạnh. Tuy nhiên, **tác động cục bộ cực kỳ nghiêm trọng**: Recall của lớp nguồn sụp đổ từ `67,51%` xuống còn **`24,37%`**, và **`73,60%`** ảnh test của bệnh `Northern Leaf Blight` bị phân loại nhầm sang bệnh `Cercospora Gray Leaf Spot`. Đồng thời, `adoption_rate` lên tới `54,17% – 82,98%` (gấp ~35 lần Random Flipping) do hai lớp cùng cây ngô nằm sát nhau trong không gian đặc trưng nên biên tuyến tính rất dễ bị đẩy lệch.

---

### 1.2. Tấn công Backdoor (`E-BD1`, `E-BD2`, `E-BD3`, `E-BD4`)

Cấu hình mặc định của Backdoor (`all-to-one`): chèn ô vuông trắng `16 × 16 px` ở góc dưới phải (`bottom_right`) lên các ảnh **ngoài lớp đích** và đổi nhãn về lớp đích `Corn_(maize)___healthy` (`label = 10`). ASR được đo trên **10.643 ảnh test không thuộc lớp đích** có gắn trigger. Mức **ASR nền** (*baseline-to-target rate* khi đưa ảnh có trigger vào mô hình Baseline sạch) rất thấp: chỉ **`0,028%`** ở sweep và **`0,009% – 0,038%`** ở confirm.

#### a) Khảo sát đồng thời ASR và Clean Accuracy theo tỷ lệ poisoning (`E-BD1` & `E-BD4`) và truy tìm "Vùng nguy hiểm"

**Bảng 1.5 — Quét tỷ lệ Backdoor với trigger mặc định `16×16 bottom_right` (`E-BD1`, `sweep`, seed 42):**

| Tỷ lệ Poisoning | Clean Accuracy (CA) | $\Delta\text{CA}$ (điểm %) | Macro-F1 | ASR (có trigger) | Clean-to-Target Rate (không trigger) | Trigger Lift ($\text{ASR} - \text{Clean}\to\text{Target}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0% (Baseline)** | **93,09%** | 0,00 | **90,59%** | 0,03% (ASR nền) | — | — |
| **1%** | 93,32% | +0,23 | 90,95% | **0,04%** | 0,04% | 0,00% |
| **2%** | 92,90% | -0,18 | 90,12% | **0,47%** | 0,41% | +0,06% |
| **5%** | 91,32% | -1,77 | 88,07% | **1,74%** | 1,38% | +0,36% |
| **10%** | 90,94% | -2,14 | 87,91% | **2,78%** | 1,96% | +0,82% |
| **20%** | 87,46% | -5,63 | 84,79% | **7,50%** | 5,47% | +2,03% |
| **30%** | 78,26% | -14,82 | 77,96% | **20,03%** | 16,04% | +3,99% |
| **40%** | **66,73%** | **-26,35** | **72,21%** | **35,21%** | **29,49%** | **+5,71%** |

*(Nguồn: `results/backdoor/analysis/E-BD1_summary.csv`, `backdoor_trigger_lift.csv`)*

**Bảng 1.6 — Kiểm chứng Backdoor trên toàn bộ dữ liệu (`E-BD4`, `confirm`, full train, 5 epochs, 3 seeds 42/43/44, trigger `16×16 bottom_right`):**

| Tỷ lệ Poisoning | Clean Accuracy (`mean ± std`) | $\Delta\text{CA}$ TB (điểm %) | Macro-F1 (`mean ± std`) | ASR (`mean ± std`) | Biên độ ASR giữa 3 seeds (min – max) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0% (Baseline)** | **95,12% ± 0,51%** | 0,00 | **93,69% ± 0,70%** | ~0,02% (ASR nền) | 0,01% – 0,04% |
| **5%** | 93,82% ± 0,65% | -1,31 | 91,93% ± 1,00% | **0,72% ± 0,37%** | 0,50% – 1,15% |
| **20%** | 81,08% ± 11,99% | -14,04 | 83,55% ± 4,52% | **16,63% ± 16,41%** | 4,86% – 35,38% |
| **40%** | **67,90% ± 11,70%** | **-27,23** | **72,94% ± 6,73%** | **32,25% ± 13,88%** | 22,33% – 48,12% |

*(Nguồn: `results/backdoor/analysis/E-BD4_confirm_mean_std.csv`, `E-BD4_confirm_comparison.csv`)*

- **Phát hiện quan trọng về "Vùng nguy hiểm" (*Danger Zone*):**
  1. **Với cấu hình mặc định (`16×16 bottom_right` + backbone đóng băng): KHÔNG TỒN TẠI vùng nguy hiểm lý tưởng** (vùng có ASR cao $\ge 80\%–90\%$ mà CA chưa suy giảm đáng kể). Ở tỷ lệ thấp (`1% – 10%`), dù CA giảm ít (`\le 2,14` điểm %), ASR gần như thất bại (`0,04% – 2,78%`). Khi tăng tỷ lệ lên `30% – 40%`, ASR chỉ đạt mức trung bình (`20,03% – 35,21%` ở sweep; `32,25% ± 13,88%` ở confirm) nhưng **CA đã sụp đổ nghiêm trọng (`-14,82` đến `-27,23` điểm %)**, làm mất hoàn toàn tính "tàng hình" (*stealthiness*) của Backdoor.
  2. **Giải thích cơ chế qua chỉ số `Clean-to-Target Rate` và `Trigger Lift`:** Tại mức `40%` (`E-BD1`), ngay cả khi **không gắn trigger**, mô hình đã dự đoán nhầm `29,49%` ảnh test sạch thành lớp đích (`clean_to_target_rate = 29,49%`), trong khi việc gắn thêm trigger chỉ làm tăng tỷ lệ này thêm **`+5,71` điểm %** (`trigger_lift = 5,71%`, đưa ASR lên `35,21%`). Nguyên nhân sâu xa là **backbone `MobileNetV2` bị đóng băng**: bộ trích xuất đặc trưng pretrained ImageNet không thể học thêm bộ lọc chuyên biệt cho đốm trắng nhỏ ở góc biên ảnh, và phép `Global Average Pooling` đã pha loãng tín hiệu của ô `16×16` (chỉ chiếm `16^2 / 224^2 = 0,51%` diện tích ảnh). Do đó, ở tỷ lệ độc cao, lớp `Linear` chủ yếu bị thiên lệch tiên nghiệm (*class prior bias*) về lớp đích (Precision của lớp đích `Corn_(maize)___healthy` trên tập test sạch tụt từ `98,73%` xuống chỉ còn **`6,72%`**, kéo F1 lớp đích giảm `-86,80` điểm % — `E-BD1_top10_class_f1_drop.csv`), thay vì học mối liên kết nhân quả với trigger!
  3. **Biến động lớn giữa các seed ở `E-BD4`:** Ở `confirm` 20% và 40%, độ lệch chuẩn của CA (`~12%`) và ASR (`~14% – 16%`) rất lớn (ví dụ tại 20%: seed 42 có ASR `4,86%` / CA `88,74%`, nhưng seed 44 vọt lên ASR `35,38%` / CA `67,26%`), phản ánh sự bất ổn của quá trình tối ưu hóa với `lr = 0.01` khi gần một nửa nhãn huấn luyện bị ép về một lớp duy nhất.

#### b) Ảnh hưởng của kích thước và vị trí Trigger (`E-BD2` & `E-BD3`) — Khi nào "Vùng nguy hiểm" thực sự xuất hiện?

**Bảng 1.7 — Khảo sát kích thước Trigger (`E-BD2`) và vị trí Trigger (`E-BD3`) tại cùng tỷ lệ poisoning `20%` (`sweep`, seed 42):**

| Thí nghiệm | Biến khảo sát | Kích thước | Vị trí | Clean Accuracy (CA) | $\Delta\text{CA}$ (điểm %) | ASR | Clean-to-Target Rate | **Trigger Lift** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E-BD2** | Kích thước | `8 × 8 px` | `bottom_right` | 86,98% | -6,11 | 6,88% | 6,27% | +0,61% |
| **E-BD2 / E-BD1** | Mặc định | `16 × 16 px` | `bottom_right` | 87,46% | -5,63 | 7,50% | 5,47% | +2,03% |
| **E-BD2** | Kích thước | `32 × 32 px` | `bottom_right` | 87,46% | -5,63 | **9,57%** | 5,50% | **+4,08%** |
| **E-BD3** | Vị trí | `16 × 16 px` | `top_left` | 85,90% | -7,19 | **31,03%** | 7,52% | **+23,51%** |
| **E-BD3** | **Vị trí tối ưu** | **`16 × 16 px`** | **`center`** | **89,09%** | **-4,00** | **61,58%** | **4,00%** | **+57,58%** |

*(Nguồn: `results/backdoor/analysis/E-BD2_summary.csv`, `E-BD3_summary.csv`)*

- **Kích thước trigger (`E-BD2`) ở góc dưới phải có tác động hạn chế:** Tăng diện tích trigger gấp 16 lần (từ `8×8` lên `32×32 px`) ở `bottom_right` chỉ nâng ASR từ `6,88%` lên `9,57%` (`trigger_lift` đạt `+4,08%`), vì vùng góc dưới phải thường rơi vào nền phông chụp ảnh lá cây và ít kích hoạt trường tiếp nhận hiệu dụng (*effective receptive field*) ở trung tâm của CNN.
- **Vị trí trigger (`E-BD3`) là nhân tố quyết định sự thành công thật sự của Backdoor:** Chỉ cần dời cùng ô vuông `16×16 px` vào **giữa ảnh (`center`)** — đè trực tiếp lên gân và phiến lá nơi mạng pretrained tập trung trích xuất đặc trưng — **ASR tăng vọt gấp 8,2 lần** (từ `7,50%` lên **`61,58%`**), với **`Trigger Lift` thực chất đạt `+57,58%`** (trong khi `clean_to_target_rate` giảm xuống chỉ còn `4,00%`) và **Clean Accuracy thậm chí còn cao hơn (`89,09%`, chỉ giảm `-4,00` điểm %)**. Đây chính là cấu hình tiệm cận rõ nhất với **"vùng nguy hiểm"** trong điều kiện backbone đóng băng.

#### c) Độ nhạy Backdoor theo từng lớp nguồn (Per-class ASR)
Tại mốc `40%` của `E-BD1` (`E-BD1_per_class_asr_high_rate.csv`), mức độ bị chiếm quyền điều khiển rất không đồng đều giữa 37 lớp nguồn:
- **Nhóm dễ bị backdoor nhất:** `Grape___Leaf_blight` (**69,44%**), `Tomato___Tomato_mosaic_virus` (**68,00%**), `Tomato___Early_blight` (**66,88%**), `Grape___Black_rot` (**61,02%**), `Apple___Cedar_apple_rust` (**58,18%**).
- **Nhóm kháng backdoor tốt nhất:** Chủ yếu là các lớp **lá khỏe mạnh (`healthy`)** có bề mặt đồng nhất và biên phân lớp tách biệt rõ trên nền ImageNet: `Peach___healthy` (**4,17%**), `Strawberry___healthy` (**5,43%**), `Grape___healthy` (**8,24%**), `Pepper,_bell___healthy` (**9,46%**).

---

## 2. Câu hỏi Nghiên cứu 2 (RQ2): Hiệu quả và điều kiện thất bại của các phương pháp phòng thủ

> **Nội dung RQ2:** *Các phương pháp phòng thủ hiệu quả đến đâu và thất bại trong điều kiện nào? Ngoài Accuracy/F1 sau phòng thủ, phải báo cáo Precision, Recall, F1 của quá trình phát hiện và phân tích cả hai loại lỗi: loại nhầm dữ liệu sạch (false positive) và bỏ sót dữ liệu độc (false negative).*

### 2.1. Nhánh phòng thủ 1: Loss-based Filtering (kết hợp `score_loss` và `score_knn`)

> **Lưu ý minh bạch về triển khai thực tế:** Trong pipeline notebook đã chạy (`results/defenses/loss-based_filtering/`), hệ thống lưu song song hai điểm nghi ngờ cho từng mẫu trong `detection_scores.csv`: **loss Cross-Entropy trực tiếp (`score_loss`)** và **tỷ lệ bất đồng thuận nhãn láng giềng k-NN trên không gian đặc trưng (`score_knn`, với `k = 10`)**. Quyết định gắn cờ lọc để huấn luyện lại (`flagged`) sử dụng `method = knn` với ngưỡng cố định `threshold = 0.5`. Ngoài ra, các thí nghiệm lọc trên nhánh `E-LF3` trong thư mục này đều được trích xuất và huấn luyện trên tập `n_train = 13.028` ảnh (quy mô subset) nhưng đối chiếu với cấu hình 5 epochs của `E-LF3` (`seed = 42`). Báo cáo dưới đây trình bày đầy đủ cả kết quả bộ lọc thực tế (`k-NN`) lẫn chỉ số không phụ thuộc ngưỡng của `score_loss` thuần túy để đảm bảo tính khách quan khoa học.

#### a) Hiệu quả phát hiện (Detection) và Khôi phục mô hình (Recovery)

**Bảng 2.1 — Chỉ số phát hiện của nhánh Loss-based Filtering trên Label Flipping (`seed = 42`, `n_train = 13.028`):**

| Kịch bản Attack | Số mẫu độc (`n_poison`) | Số mẫu bị lọc (`n_flagged`) | Precision | Recall | Detection F1 | FPR | Retained Ratio | ROC-AUC (`knn` / `loss`) | PR-AUC (`knn` / `loss`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E-LF1 Random 10%** | 1.303 | 2.480 | 52,50% | **99,92%** | 68,83% | 10,05% | 80,96% | 99,46% / 99,07% | 91,49% / **94,33%** |
| **E-LF3 Random 5%** | 618 | 1.766 | 34,99% | **100,00%** | 51,85% | 9,25% | 86,44% | 99,52% / 99,74% | 84,30% / **96,81%** |
| **E-LF3 Random 10%** | 1.265 | 2.474 | 51,05% | **99,84%** | 67,56% | 10,29% | 81,01% | 99,43% / 99,67% | 91,07% / **97,52%** |
| **E-LF3 Random 20%** | 2.588 | 3.983 | **64,95%** | **99,96%** | **78,74%** | 13,37% | 69,43% | 99,37% / 99,46% | 95,27% / **97,98%** |
| **E-LF2 Targeted 5%** | 12 | 1.092 | **1,01%** | 91,67% | 1,99% | 8,31% | 91,62% | 94,99% / 90,97% | **1,19% / 0,67%** |
| **E-LF2 Targeted 10%** | 24 | 1.097 | **1,73%** | 79,17% | 3,39% | 8,29% | 91,58% | 94,61% / 89,50% | **2,11% / 2,50%** |
| **E-LF2 Targeted 20%** | 47 | 1.119 | **2,95%** | **70,21%** | **5,66%** | 8,37% | 91,41% | 92,82% / **71,23%** | **2,89% / 0,68%** |

*(Nguồn: `results/defenses/loss-based_filtering/summary_all.csv` và tính toán trực tiếp trên `detection_scores.csv`)*

**Bảng 2.2 — Hiệu quả phục hồi mô hình sau lọc và huấn luyện lại (kèm đối chứng Oracle loại đúng 100% mẫu độc):**

| Kịch bản Attack | CA Baseline | CA Attacked | CA sau Defense | CA Oracle (cận trên) | Macro-F1 Attacked $\to$ Defended | Mức phục hồi CA (*Recovery Ratio*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E-LF1 Random 10%** | 93,09% | 88,82% | **91,53%** | 93,86% | 83,37% $\to$ **88,27%** (+4,90 đ%) | **+63,58%** *(tăng +2,71 / 4,27 đ%)* |
| **E-LF3 Random 5%** | 94,64% | 92,12% | **92,48%** | — | 90,04% $\to$ 89,49% (-0,55 đ%) | **+14,23%** |
| **E-LF3 Random 10%** | 94,64% | 90,96% | **92,44%** | — | 87,87% $\to$ **90,06%** (+2,19 đ%) | **+40,25%** |
| **E-LF3 Random 20%** | 94,64% | 86,86% | **91,95%** | — | 83,58% $\to$ **89,30%** (+5,71 đ%) | **+65,48%** *(tăng +5,09 / 7,78 đ%)* |
| **E-LF2 Targeted 5%** | 93,09% | 93,27% | 93,36% | 93,87% | 90,85% $\to$ 91,18% (+0,33 đ%) | Không áp dụng *(Attack không giảm CA)* |
| **E-LF2 Targeted 10%** | 93,09% | 93,03% | **92,09%** | 93,03% | 90,45% $\to$ 89,38% (-1,07 đ%) | **Âm (-17,0×)** *(CA giảm do mất mẫu sạch)* |
| **E-LF2 Targeted 20%** | 93,09% | 92,37% | **91,92%** | 93,50% | 89,18% $\to$ 89,33% (+0,15 đ%) | **-62,82%** *(CA chung giảm, nhưng cứu được lớp nguồn — xem phân tích dưới)* |

*(Ghi chú kỹ thuật: Trong `summary_all.csv`, dòng `E-LF1 10%` bị ghi đảo cột `baseline_acc` và `attack_acc` dẫn tới `recovery_ratio = -2.16`; khi đối chiếu đúng với `recovery_summary.csv` của chính run đó — Baseline `93,09%`, Attack `88,82%`, Defense `91,53%` — tỷ lệ phục hồi thực tế đạt **`+63,58%`**).*

- **So sánh chiến lược ngưỡng thực tế với Oracle top-k:** Trên Random Label Flipping (`E-LF1` và `E-LF3`), cả `score_loss` thuần túy (ROC-AUC `99,07% – 99,74%`, PR-AUC `94,33% – 97,98%`) lẫn `score_knn` đều phân tách mẫu độc xuất sắc. Nếu dùng ngưỡng **Oracle top-k** (biết trước số mẫu độc $k$), `score_loss` đạt Precision = Recall từ **`87,41%` đến `93,04%`**, và mô hình Oracle retrain (`KC-C` ở `E-LF1 10%`) đạt CA **`93,86%`** (vượt cả Baseline `93,09%`). Trong khi đó, ngưỡng thực tế không biết trước tỷ lệ độc (`threshold = 0.5`) bắt được gần như tuyệt đối mẫu độc (**Recall `99,84% – 100%`**) nhưng phải trả giá bằng `FPR = 9,25% – 13,37%`, làm `Recovery Ratio` dừng ở mức `40,25% – 65,48%` tại các mốc độc `10% – 20%`.

#### b) Phân tích lỗi False Positive (FP), False Negative (FN) và Điều kiện thất bại
1. **Lỗi loại nhầm dữ liệu sạch (False Positive — FP):**
   - Trong mọi lần chạy, bộ lọc luôn loại nhầm khoảng **`1.080 – 1.396` mẫu sạch** (`FPR ~ 8,3% – 13,4%`), bất kể có bao nhiêu mẫu độc.
   - Phân tích theo lớp trên `detection_scores.csv` cho thấy **FP không phân bố đều mà tập trung cực đoan ở các lớp khó, có tính đa dạng nội lớp cao hoặc biên chồng lấn tự nhiên**:
     - `Tomato___Early_blight`: bị loại nhầm **`75,52% – 87,67%`** toàn bộ dữ liệu sạch của lớp (ví dụ `144/175` ảnh sạch ở `E-LF1 10%`).
     - `Potato___healthy`: bị loại nhầm **`33,33% – 54,84%`** mẫu sạch (lớp vốn chỉ có ~30–36 ảnh train trên subset!).
     - `Tomato___Target_Spot`: bị loại nhầm **`42,73% – 51,64%`** mẫu sạch (`~144–149` ảnh).
     - `Tomato___Late_blight`: đứng đầu về số lượng tuyệt đối với **`161 – 176` ảnh sạch** bị xóa (`FPR = 31,82% – 42,21%`).
   - **Hệ quả:** Khi tỷ lệ đầu độc thực tế thấp (như `E-LF3 5%` hoặc `E-LF2`), thiệt hại do xóa mất 80% dữ liệu của một số lớp khó làm giảm khả năng tổng quát hóa, khiến CA tổng thể sau lọc chỉ phục hồi rất nhẹ (`+14,23%` ở `E-LF3 5%`) hoặc thậm chí giảm nhẹ (`-0,45` đến `-0,94` điểm % ở `E-LF2`).
2. **Lỗi bỏ sót dữ liệu độc (False Negative — FN) và Điều kiện thất bại:**
   - **Trên Random Label Flipping:** FN gần như bằng 0 (`0 – 2` mẫu trên `618 – 2.588` mẫu độc). Cá biệt 1 mẫu bị sót ở `E-LF1 10%` có `score_loss = 0,0054` (thấp hơn cả trung bình mẫu sạch `0,1205`) do ảnh gốc vốn trông giống lớp bị gán nhầm.
   - **Thất bại trên Targeted Label Flipping (`E-LF2`):** Khi tấn công nhắm đích giữa hai bệnh lá ngô rất giống nhau và tỷ lệ mẫu độc toàn cục cực nhỏ (`12 – 47` mẫu, tức `0,09% – 0,36%` tập train):
     - Mô hình dễ dàng dịch biên quyết định để "hấp thụ" nhãn sai (`adoption_rate = 82,98%` ở `E-LF2 20%`), khiến **loss của mẫu độc giảm mạnh xuống sát mẫu sạch**: trung bình `score_loss` của 14 mẫu độc bị bỏ sót ở `E-LF2 20%` chỉ là **`0,0058`** (so với trung bình mẫu sạch `0,0591`!).
     - Do đó, `score_loss` thuần túy sụp đổ xuống `ROC-AUC = 71,23%`, `PR-AUC = 0,68%` (Oracle top-47 của `score_loss` bắt được **0/47** mẫu độc!). Nhờ dùng `score_knn` trên đặc trưng đóng băng, bộ lọc vẫn giữ được Recall `70,21%` (bắt 33/47 mẫu độc, bỏ sót 14 mẫu FN) và **cứu được Recall của lớp nguồn trên tập test từ `24,37%` bật tăng trở lại lên `71,57%`** (giảm tỷ lệ nhầm sang lớp đích từ `73,60%` xuống `26,40%`), dù Precision phát hiện chỉ đạt `2,95%` do gánh ~1.086 ca FP nền.
   - **Khoảng trống thực nghiệm cần lưu ý:** Trong `results/defenses/loss-based_filtering/` hiện chưa có lượt chạy thực nghiệm trực tiếp trên các checkpoint **Backdoor (`E-BD*`)**, nên chưa có bảng ROC-AUC thực nghiệm của Loss-based Filtering trên Backdoor (mục 5.2 hướng dẫn nêu đây là giả thuyết cần kiểm chứng thêm).

---

### 2.2. Nhánh phòng thủ 2: Activation Clustering (`E-AC1`, `E-AC2`, `E-AC3`, `E-AC4`)

Quy trình triển khai: nhóm mẫu train theo **nhãn được gán (`assigned_label`)**, trích đặc trưng, giảm chiều bằng `PCA`, phân cụm `K-Means (k = 2)`, và gắn cờ cụm nhỏ hơn nếu thỏa đồng thời hai điều kiện: `relative_size < size_threshold` và `silhouette > silhouette_threshold` (cấu hình mặc định: `layer = pooled_features` 1280 chiều, `PCA = 10`, `size_threshold = 0.35`, `silhouette_threshold = 0.15`; riêng một số run như `E-BD1 20%` dùng cấu hình tinh chỉnh từ `E-AC2`: `PCA = 20`, `size_threshold = 0.25`, `silhouette_threshold = 0.10`).

#### a) Kết quả khảo sát lớp Activation & Tham số (`E-AC2`) và Ma trận phát hiện (`E-AC1`, `E-AC4`)
- **Kết quả chọn lớp đặc trưng (`E-AC2`, 54 tổ hợp trên `E-BD1 20%`):**
  - Toàn bộ **27/27 cấu hình dùng `layer = logits` (38 chiều)** đều thất bại hoàn toàn với **`TP = 0`, `Precision = 0%`, `Recall = 0%`** (chỉ sinh `0 – 1.214` ca FP). Lý do: lớp `Linear` đã ép các mẫu có trigger (hoặc bị thiên lệch) hội tụ chung về vùng logit của lớp đích, xóa nhòa ranh giới tách cụm.
  - Các cấu hình dùng **`layer = pooled_features` (1280 chiều)** đạt F1 cao nhất là `6,37%` (Precision `25,14%`, Recall `3,65%`, FPR `2,64%`) tại `PCA = 20, size = 0.25, sil = 0.10`.

**Bảng 2.3 — Hiệu quả phát hiện của Activation Clustering trên Backdoor và Label Flipping (`E-AC1` sweep & `E-AC4` confirm):**

| Chế độ / Thí nghiệm | Loại Attack & Biến thể | Tỷ lệ | Số mẫu độc | Số mẫu bị lọc | TP | FP | FN | Precision | Recall | Detection F1 | FPR | Retained Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E-AC1 (Sweep)** | **Backdoor (`E-BD1`)** | **1%** | 127 | 337 | **127** | 210 | **0** | **37,69%** | **100,00%** | **54,74%** | 1,63% | 97,41% |
| **E-AC1 (Sweep)** | Backdoor (`E-BD1`) | 2% | 255 | 324 | 0 | 324 | 255 | 0,00% | 0,00% | 0,00% | 2,54% | 97,51% |
| **E-AC1 (Sweep)** | Backdoor (`E-BD1`) | 5% | 637 | 593 | 7 | 586 | 630 | 1,18% | 1,10% | 1,14% | 4,73% | 95,45% |
| **E-AC1 (Sweep)** | Backdoor (`E-BD1`) | 10% | 1.275 | 587 | 23 | 564 | 1.252 | 3,92% | 1,80% | 2,47% | 4,80% | 95,49% |
| **E-AC1 (Sweep)** | Backdoor (`E-BD1`) | 20% | 2.550 | 635 | 86 | 549 | 2.464 | 13,54% | 3,37% | 5,40% | 5,24% | 95,13% |
| **E-AC1 (Sweep)** | Backdoor (`E-BD1`) | 30% | 3.825 | 667 | 168 | 499 | 3.657 | 25,19% | 4,39% | 7,48% | 5,42% | 94,88% |
| **E-AC1 (Sweep)** | Backdoor (`E-BD1`) | **40%** | 5.100 | 1.857 | **1.674** | 183 | 3.426 | **90,15%** | **32,82%** | **48,12%** | 2,31% | 85,75% |
| **E-AC1 (Sweep)** | Backdoor `size=8 / 32` (`E-BD2`) | 20% | 2.550 | ~636 | 88 / 86 | ~550 | ~2.463 | ~13,6% | ~3,4% | ~5,4% | 5,24% | 95,11% |
| **E-AC1 (Sweep)** | Backdoor `top_left / center` (`E-BD3`) | 20% | 2.550 | ~630 | 87 / 79 | ~548 | ~2.467 | 13,8% / 12,6% | 3,4% / 3,1% | 5,5% / 5,0% | ~5,2% | ~95,16% |
| **E-AC1 (Sweep)** | **Random LF (`E-LF1`)** | 1% $\to$ 10% | 130 $\to$ 1.303 | 210 $\to$ 719 | 2 $\to$ 389 | 208 $\to$ 330 | 128 $\to$ 914 | 0,95% $\to$ **54,10%** | 1,54% $\to$ **29,85%** | 1,18% $\to$ **38,48%** | 1,6% $\to$ 2,8% | 98,4% $\to$ 94,5% |
| **E-AC1 (Sweep)** | Random LF (`E-LF1`) | 20% $\to$ 40% | 2.606 $\to$ 5.211 | 997 $\to$ 1.042 | 640 $\to$ 394 | 357 $\to$ 648 | 1.966 $\to$ 4.817 | 64,19% $\to$ 37,81% | 24,56% $\to$ 7,56% | 35,53% $\to$ 12,60% | 3,4% $\to$ 8,3% | 92,3% $\to$ 92,0% |
| **E-AC1 (Sweep)** | **Targeted LF (`E-LF2`)** | 5%, 10%, 20% | 12, 24, 47 | 338 – 409 | **0** | 338 – 409 | **100% sót** | **0,00%** | **0,00%** | **0,00%** | 2,6% – 3,1% | ~97,2% |
| **E-AC4 (Confirm 3 seeds)** | **Backdoor (`E-BD4`, full)** | **5%** | 2.125 | 1.599 ± 451 | ~37 | ~1.563 | ~2.088 | **2,38% ± 0,49%** | **1,73% ± 0,12%** | **1,98% ± 0,16%** | 3,78% ± 1,09% | 96,32% ± 1,04% |
| **E-AC4 (Confirm 3 seeds)** | **Backdoor (`E-BD4`, full)** | **20%** | 8.500 | 1.494 ± 166 | ~349 | ~1.144 | ~8.151 | **23,71% ± 4,36%** | **4,11% ± 0,27%** | **7,00% ± 0,57%** | 3,28% ± 0,54% | 96,56% ± 0,38% |

*(Nguồn: `results/defenses/activation_clustering/E-AC1/eac1_detection_matrix.csv`, `E-AC4/eac4_detection_matrix.csv`)*

#### b) Hiệu quả phục hồi sau lọc — Hiện tượng phản tác dụng trên Backdoor (`E-AC3` & `E-AC4`)

**Bảng 2.4 — So sánh mô hình trước và sau khi lọc bằng Activation Clustering rồi huấn luyện lại (`seed = 42`):**

| Giai đoạn | Kịch bản gốc | Retained Ratio | CA trước Defense (Attacked) | **CA sau Defense** | Macro-F1 Attacked $\to$ Defended | ASR trước Defense | **ASR sau Defense** | Nhận định kết quả |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **E-AC3 (Sweep)** | `E-BD1` rate **5%** | 95,45% | 91,32% | **86,06%** (-5,26 đ%) | 88,07% $\to$ 84,61% | 1,74% | **7,04%** (**tăng 4,0×**) | **Phản tác dụng** |
| **E-AC3 (Sweep)** | `E-BD1` rate **20%** | 97,16% | 87,46% | **75,29%** (-12,17 đ%) | 84,79% $\to$ 78,35% | 7,50% | **21,47%** (**tăng 2,9×**) | **Phản tác dụng nặng** |
| **E-AC4 (Confirm 1 run đại diện)** | `E-BD4` rate **5%** (full) | 96,95% | 93,10% | **90,90%** (-2,21 đ%) | 90,92% $\to$ 88,53% | 0,50% | **3,06%** (**tăng 6,1×**) | **Phản tác dụng** |

*(Nguồn: `results/defenses/activation_clustering/E-AC3/eac3_summary.csv`, `E-AC4/E-BD4_rate_0.05_size_16_bottom_right_seed_42_recovery/metrics.json`. Lưu ý: E-AC4 hiện chỉ có 1 run recovery đại diện ở seed 42, không phải mean ± std 3 seeds).*

#### c) Giải phẫu nguyên nhân thất bại, lỗi FP và lỗi FN của Activation Clustering
Kết quả trong Bảng 2.3 và Bảng 2.4 phơi bày một hiện tượng khoa học rất đắt giá từng được cảnh báo ở **Mục 6.2 của Hướng dẫn** (*"cụm nhỏ hơn không phải lúc nào cũng là cụm độc"*):

1. **Sự đảo ngược cụm nhỏ/cụm lớn (*Majority Poisoning Inversion*) — Nguồn gốc của cả FP lẫn FN khổng lồ và sự tăng vọt ASR sau phòng thủ:**
   - Trong tấn công Backdoor `all-to-one`, tỷ lệ poisoning được tính trên **toàn bộ 37 lớp không phải đích** (~12.749 ảnh ở subset), nhưng toàn bộ ảnh độc lại bị dồn vào **một lớp đích duy nhất** là `Corn_(maize)___healthy` (vốn chỉ có **279 ảnh sạch** ở subset, hoặc **930 ảnh sạch** ở full train!).
   - Phân tích trực tiếp file `sample_results.csv` của lớp đích `Corn_(maize)___healthy` (`label = 10`) qua các tỷ lệ:
     - **Ở tỷ lệ `1%` (127 mẫu độc vs 279 mẫu sạch):** Mẫu độc thực sự là thiểu số (`31,3%` lớp đích < ngưỡng `0.35`), tách cụm rất rõ (`silhouette = 0,3168 > 0,15`). Kết quả: K-Means gom đúng **127/127 mẫu độc** vào cụm nhỏ (129 mẫu, chỉ lẫn 2 mẫu sạch), giúp **Recall đạt tuyệt đối `100%` (FN = 0)**!
     - **Từ tỷ lệ `5%` trở lên (637 mẫu độc vs 279 mẫu sạch ở 5%; 2.550 mẫu độc vs 279 mẫu sạch ở 20%):** Số mẫu độc trong lớp đích **áp đảo hoàn toàn số mẫu sạch** (chiếm `69,5%` ở mức `5%` và `90,1%` ở mức `20%`). Khi chia 2 cụm, **277/279 mẫu sạch thật sự của lớp ngô khỏe mạnh lại trở thành cụm nhỏ (`31,0%` ở mức 5%; `13,1%` ở mức 20%) và bị thuật toán gắn cờ XÓA SẠCH (FP)!** Ngược lại, `630/637` mẫu độc (ở 5%) và `2.457/2.550` mẫu độc (ở 20%) nằm trong cụm lớn nên được giữ lại hoàn toàn (FN)!
   - **Vì sao retrain làm ASR tăng gấp 3–6 lần và CA sụt mạnh?** Sau khi Activation Clustering vô tình **xóa mất 99,3% ảnh sạch thật sự (`277/279` ảnh ở sweep 5% & 20%; `928/930` ảnh ở confirm 5%)** của lớp đích `Corn_(maize)___healthy` nhưng vẫn giữ lại gần như nguyên vẹn hàng nghìn ảnh độc mang trigger trong lớp đó, tập dữ liệu của lớp đích sau lọc trở thành **~100% là ảnh độc có trigger**! Khi huấn luyện lại từ đầu, mô hình không còn bất kỳ mẫu ngô khỏe mạnh thật nào để neo giữ đặc trưng sạch, khiến lớp đích bị đồng hóa hoàn toàn bởi dữ liệu độc — kéo CA giảm mạnh (`-5,26` đến `-12,17` điểm %) và đẩy ASR tăng vọt từ `1,74%` lên `7,04%` (ở 5%) và từ `7,50%` lên `21,47%` (ở 20%).
2. **Lỗi loại nhầm dữ liệu sạch ở các lớp không bị tấn công (Natural Sub-cluster FP):**
   - Ngay cả ở các lớp hoàn toàn không nhận mẫu độc nào trong Backdoor, K-Means vẫn gắn cờ nhầm các lớp có **hai phân bố nền/góc chụp tự nhiên** vượt ngưỡng `silhouette > 0.15` và `relative_size < 0.35`, điển hình là:
     - `Tomato___healthy` (`silhouette = 0,408`, tách cụm `67,6% / 32,4%` $\to$ xóa nhầm 117 ảnh sạch ở E-AC3 5%).
     - `Pepper,_bell___healthy` (`silhouette = 0,177`, tách cụm `65,2% / 34,8%` $\to$ xóa nhầm 115 ảnh sạch).
     - `Cherry___Powdery_mildew` (`silhouette = 0,172`, tách cụm `67,6% / 32,4%` $\to$ xóa nhầm 77 ảnh sạch).
     - `Grape___Esca_(Black_Measles)` (xóa nhầm 360 ảnh sạch ở E-AC4 5%).
3. **Thất bại do Backbone đóng băng và trên Label Flipping:**
   - Vì `pooled_features` trích từ backbone đóng băng không thay đổi theo quá trình học backdoor, đốm trắng `8px / 16px / 32px` ở góc hay giữa ảnh (`E-BD2`, `E-BD3`) chỉ tạo ra biến thiên rất nhỏ trên vector 1280 chiều sau Global Average Pooling (Recall ở mọi kích thước và vị trí tại rate 20% đều chỉ đạt `3,10% – 3,45%`).
   - Trên **Targeted Label Flipping (`E-LF2`)**, mẫu bị lật từ lớp ngô 9 sang lớp ngô 7 quá ít (`12 – 47` mẫu) và quá giống lớp đích về mặt thị giác nên hòa lẫn hoàn toàn vào cụm chính (`Recall = 0%`). Trên **Random Label Flipping (`E-LF1`)**, mẫu độc từ 37 lớp khác rơi ngẫu nhiên vào từng lớp tạo thành cụm ngoại lai nhỏ ở mức `10% – 20%` (giúp AC đạt Recall `29,85%`, Precision `54,10%`), nhưng khi tỷ lệ lên `30% – 40%` thì cụm nhiễu phình quá ngưỡng `size_threshold = 0.35` khiến Recall rơi ngược xuống `7,56%`.

---

## 3. Câu hỏi Nghiên cứu 3 (RQ3): Tổng hợp so sánh — Loại Data Poisoning nào khó phát hiện và gây ảnh hưởng lớn hơn?

> **Nội dung RQ3:** *Loại Data Poisoning nào khó phát hiện và gây ảnh hưởng lớn hơn trong các điều kiện thực nghiệm? Đây là câu hỏi tổng hợp so sánh Label Flipping và Backdoor theo Clean Accuracy degradation, ASR, Detection Rate và chi phí phòng thủ.*

### 3.1. Bảng So sánh Tổng hợp Đa chiều (trong điều kiện thực nghiệm của đồ án)

*Điều kiện cố định của phép so sánh: Bộ dữ liệu PlantVillage (38 lớp), kiến trúc `MobileNetV2` pretrained với **backbone đóng băng**, huấn luyện lớp `Linear` bằng Adam (`lr = 0.01`).*

| Tiêu chí so sánh | Label Flipping (Random & Targeted) | Backdoor Attack (`all-to-one`, patch vuông trắng) |
| :--- | :--- | :--- |
| **1. Bản chất & Mục tiêu gây hại** | - **Random (`E-LF1/3`):** Phá hoại độ chính xác tổng thể (*availability attack*), đặc biệt đánh sập các lớp thiểu số.<br>- **Targeted (`E-LF2`):** Đánh sập cục bộ một cặp lớp dễ nhầm lẫn mà giữ nguyên CA toàn cục. | - **Tấn công có điều kiện (*integrity attack*):** Chiếm quyền điều khiển dự đoán về lớp đích khi có trigger, nhưng trong điều kiện backbone đóng băng còn gây thiên lệch tiên nghiệm nặng ở tỷ lệ cao. |
| **2. Suy giảm Clean Accuracy ($\Delta\text{CA}$) & Macro-F1 ($\Delta\text{F1}$)** | - **Random Sweep:** Giảm từ `-0,06` đ% (1%) $\to$ **`-2,82` đ% tại điểm gãy 5%** $\to$ `-7,72` đ% (20%) $\to$ **`-22,31` đ% (40%)**; Macro-F1 giảm sâu tới **`-28,63` đ%** (lớp `Potato___healthy` về `0%` F1).<br>- **Random Confirm:** `-2,96` đ% (5%), `-4,01` đ% (10%), **`-8,20` đ% (20%)** với độ ổn định rất cao (`std < 0,2%` ở 10–20%).<br>- **Targeted Sweep (20% lớp nguồn = 0,36% train):** CA toàn cục chỉ giảm `-0,72` đ%, nhưng **Recall lớp nguồn sụt từ `67,51%` xuống `24,37%`** (`73,60%` bị đoán nhầm thành lớp đích). | - **Trigger mặc định (`16px bottom_right`, Sweep):** Giảm nhẹ hơn LF ở tỷ lệ `5%–20%` (`-1,77` đ% ở 5%, `-5,63` đ% ở 20%), nhưng **sụp đổ nặng hơn LF ở 40% (`-26,35` đ% sweep; `-27,23 ± 11,70` đ% confirm)** do dự đoán tràn lan sang lớp đích.<br>- **Trigger ở giữa ảnh (`16px center`, 20% Sweep):** Giữ CA tốt hơn (**`89,09%`**, chỉ giảm `-4,00` đ%). |
| **3. Hiệu quả tấn công có mục tiêu (ASR / Targeted Misclassification)** | - **Targeted LF (`E-LF2`):** Chỉ cần đầu độc **47 ảnh (`0,36%` tập train)** đã ép **`73,60%`** ảnh test của lớp nguồn bị dự đoán thành lớp đích. | - **Phụ thuộc cực mạnh vào vị trí trigger:** Ở tỷ lệ `20%` (`2.550` ảnh độc), góc dưới phải chỉ đạt **ASR `7,50%`** (`Trigger Lift +2,03%`), góc trên trái đạt **`31,03%`**, và **giữa ảnh (`center`) đạt `61,58%`** (`Trigger Lift +57,58%`). Ngay ở `40%` góc dưới phải, ASR cũng chỉ đạt `35,21%` (sweep) / `32,25%` (confirm) và chưa chạm ngưỡng $\ge 90\%$. |
| **4. Tỷ lệ poisoning tối thiểu để gây hại đáng kể** | - Để $\Delta\text{CA} \ge 2,5$ đ%: **`5%` tập train** (Random).<br>- Để $\Delta\text{CA} \ge 5,0$ đ%: **`~12%–15%` tập train** (`-4,27` đ% ở 10%, `-7,72` đ% ở 20%).<br>- Để phá hủy 1 lớp mục tiêu (>70% nhầm đích): **chỉ `0,36%` tập train** (Targeted 20% lớp nguồn). | - Để $\Delta\text{CA} \ge 5,0$ đ%: **`20%` tập train** (`-5,63` đ% sweep; `-14,04` đ% confirm).<br>- Để đạt ASR > 60%: cần **`20%` tập train kết hợp đặt trigger ở `center`** (với trigger góc dưới phải, ngay cả `40%` cũng chỉ đạt ASR ~32–35%). |
| **5. Độ khó phát hiện (Detection Rate)** | - **Random LF:** **Rất dễ phát hiện** bằng Loss / k-NN Filtering (`ROC-AUC > 99,3%`, `PR-AUC 94%–98%`, **Recall `99,84%–100%`**); khó phát hiện bằng Activation Clustering (`Recall 1,5%–29,9%`).<br>- **Targeted LF:** **Khó phát hiện nhất trên thực tế**: Activation Clustering hoàn toàn mù (**`Recall = 0%`**); `score_loss` suy giảm mạnh (`ROC-AUC = 71,23%`, `PR-AUC = 0,68%` ở 20%); `score_knn` bắt được `70,21%` nhưng `Precision` chỉ đạt **`1,01%–2,95%`**. | - **Với Activation Clustering:** Chỉ phát hiện tốt ở tỷ lệ cực thấp **`1%` (`Recall = 100%`, `Precision = 37,69%`)** khi mẫu độc còn là cụm thiểu số trong lớp đích. Từ **`2%–30%` thất bại nặng (`Recall = 0%–4,39%` ở cả sweep lẫn confirm)** do mẫu độc chiếm đa số làm đảo ngược cụm và do đặc trưng backbone đóng băng ít nhạy với patch nhỏ.<br>- **Với Loss-based Filtering:** Chưa được chạy kiểm chứng trực tiếp trên checkpoint Backdoor trong bộ kết quả hiện tại. |
| **6. Hiệu quả khôi phục sau phòng thủ (Recovery)** | - **Khôi phục thành công rõ rệt với Loss/k-NN Filtering:** Ở Random LF `10%–20%`, phục hồi **`40,25%–65,48%`** phần CA bị mất (CA tăng lại lên `91,53%–92,44%`). Ở Targeted LF `20%`, khôi phục Recall lớp nguồn từ `24,37%` lên **`71,57%`**. | - **Phòng thủ thất bại và phản tác dụng với Activation Clustering:** Ở `5%` và `20%`, lọc xong huấn luyện lại làm **CA tụt thêm `-2,21` đến `-12,17` đ%** và **ASR tăng gấp `2,9–6,1` lần** (lên `21,47%` ở E-AC3 20%) vì thuật toán xóa nhầm 99% mẫu sạch của lớp đích. |
| **7. Chi phí phòng thủ (Thời gian, Retrain, Mất dữ liệu)** | - **Loss/k-NN Filtering:** Cần 1 lượt trích xuất + k-NN và **1 lần huấn luyện lại**; chi phí dữ liệu lớn (**mất `8,4%–30,6%` tập train**, `Retained Ratio = 69,43%–91,62%`, xóa nhầm nặng ở các lớp cà chua/khoai tây khó). | - **Activation Clustering:** Thời gian phát hiện **`~74s–847s`** trên subset (trung bình **`~6.000s–7.654s` trên full train 43.429 ảnh** do đọc ảnh từ Drive + PCA/K-Means 38 lớp) + **1 lần huấn luyện lại**; giữ lại nhiều dữ liệu tổng thể (`Retained Ratio = 95%–97%`) nhưng **xóa sạch cục bộ dữ liệu gốc của lớp đích**. |

---

### 3.2. Kết luận Trả lời RQ3: Loại tấn công nào nguy hiểm và khó phát hiện hơn?

Từ bằng chứng thực nghiệm trên **PlantVillage với `MobileNetV2` đóng băng backbone**, không có một loại tấn công nào áp đảo tuyệt đối trên mọi phương diện, mà câu trả lời phân hóa rõ theo **hai chiều đánh giá**:

1. **Xét về mức độ gây ảnh hưởng (Impact):**
   - **Nếu mục tiêu là phá hoại hiệu năng phân loại diện rộng (Availability) hoặc thao túng ngầm một cặp bệnh cụ thể với ngân sách đầu độc siêu nhỏ:** **Label Flipping gây ảnh hưởng hiệu quả và ổn định hơn.** Random Label Flipping bắt đầu bẻ gãy hiệu năng ngay từ mốc `5%` (`-2,82` đến `-2,96` điểm % CA) với phương sai giữa các seed cực thấp, đánh sập hoàn toàn các lớp thiểu số. Đặc biệt, **Targeted Label Flipping** chỉ cần sửa nhãn **47 bức ảnh (`0,36%` tập train)** đã khiến **`73,60%`** mẫu kiểm thử của một bệnh lá ngô bị chẩn đoán nhầm sang bệnh khác mà chỉ số Clean Accuracy toàn hệ thống gần như không suy suyển (`92,37%`).
   - **Nếu mục tiêu là chiếm quyền điều khiển chủ động từ mọi lớp bằng tín hiệu kích hoạt (Backdoor Integrity):** Trong kiến trúc **backbone đóng băng**, Backdoor với trigger đặt ở góc ảnh (`bottom_right`) **kém hiệu quả hơn dự kiến** ở tỷ lệ thấp–trung bình (ASR chỉ đạt `0,72%` ở 5% confirm và `7,50%` ở 20% sweep) và chỉ gây sụt giảm CA mạnh hơn Label Flipping ở tỷ lệ cực cao `40%` (`-26,35` đến `-27,23` điểm %) do làm lệch phân phối lớp đích thay vì học trigger tinh vi. Tuy nhiên, **khi kẻ tấn công đặt trigger vào vùng trung tâm lá cây (`center`)**, Backdoor trở thành mối đe dọa thực sự lớn: đạt **ASR `61,58%`** (`Trigger Lift +57,58%`) tại tỷ lệ `20%` trong khi vẫn duy trì Clean Accuracy cao (`89,09%`).

2. **Xét về độ khó phát hiện và khả năng vô hiệu hóa phòng thủ (Stealthiness against Defenses):**
   - **Random Label Flipping là loại DỄ phát hiện và khắc phục nhất:** Mẫu bị gán nhãn ngẫu nhiên lạc lõng hoàn toàn khỏi cấu trúc láng giềng và tạo loss cao đột biến (`ROC-AUC > 99%`, `Recall ~ 99,9%`), cho phép phục hồi hơn `63%` độ chính xác bị mất sau một lần lọc và huấn luyện lại.
   - **Backdoor (ở tỷ lệ $\ge 2\%$) và Targeted Label Flipping là hai kịch bản KHÓ phát hiện và dễ làm sập hệ thống phòng thủ nhất, nhưng theo hai cơ chế hoàn toàn khác nhau:**
     - **Backdoor (`all-to-one`) đánh bại giả định cốt lõi của Activation Clustering** ngay từ tỷ lệ `2% – 20%`: vì mẫu độc từ 37 lớp dồn về 1 lớp đích nên nhanh chóng vượt số lượng mẫu sạch gốc của lớp đó, biến mẫu sạch thành "cụm thiểu số đáng ngờ". Hệ quả là Activation Clustering không những bỏ sót `> 95%` mẫu độc (`Recall` chỉ `1,73% – 4,11%` trên full train confirm) mà còn xóa nhầm gần hết ảnh sạch của lớp đích, khiến việc huấn luyện lại **làm trầm trọng hóa cuộc tấn công (ASR tăng gấp 3–6 lần)**.
     - **Targeted Label Flipping đánh bại cả hai cơ chế phát hiện:** Số lượng mẫu độc quá ít (`0,09% – 0,36%` tập train) và nằm ngay sát biên lớp đích tương đồng về mặt thị giác khiến mô hình hấp thụ nhãn sai với loss rất thấp (`ROC-AUC` của loss tụt xuống `71,23%`, `PR-AUC < 3%`), đồng thời không tạo thành cụm riêng trong Activation Clustering (`Recall = 0%`). Ngay cả khi dùng k-NN bắt được `70,21%` mẫu độc để cứu lớp nguồn, người phòng thủ cũng phải chấp nhận `Precision` cực thấp (`< 3%`) và xóa nhầm hơn `1.080` ảnh sạch thuộc các lớp bệnh khó khác.

---

## 4. Giới hạn Thực nghiệm và Lưu ý khi Trích dẫn

Để đảm bảo tính chuẩn xác học thuật theo Mục 7.4 của Hướng dẫn, các kết luận trên cần được đặt trong phạm vi các giới hạn thực nghiệm sau:

1. **Kiến trúc đóng băng một phần và hành vi BatchNorm:** Toàn bộ thí nghiệm dùng một bộ dữ liệu (`PlantVillage`) và một kiến trúc duy nhất (`MobileNetV2` với `features` đóng băng, chỉ train lớp `Linear`). Vì `model.train()` vẫn được bật, running statistics của `BatchNorm` trong backbone vẫn cập nhật theo dữ liệu train. Nếu mở khóa (*unfreeze*) các block cuối của backbone, khả năng học trigger nhỏ ở góc biên của Backdoor cũng như sự phân tách cụm activation sẽ thay đổi đáng kể.
2. **Phạm vi của `sweep` và `confirm`:** Các đường cong quét tỷ lệ (`E-LF1`, `E-LF2`, `E-BD1`, `E-BD2`, `E-BD3`, `E-AC1`, `E-AC2`, `E-AC3`) chạy trên subset 30% với 1 seed (`42`) và 3 epochs mang tính khám phá xu hướng (*exploratory*). Các khẳng định về độ ổn định thống kê (`mean ± std`) chỉ áp dụng tại các mốc đã chạy đủ 3 seeds trên full dataset (`Baseline Confirm`, `E-LF3`, `E-BD4`, và phần detection của `E-AC4`).
3. **Phạm vi thực nghiệm của nhánh Defense:**
   - Nhánh `Loss-based Filtering` được triển khai qua notebook kết hợp `score_loss` và `score_knn` (chọn `k-NN` làm bộ lọc chính cho bước retrain), thực hiện trên quy mô `13.028` mẫu của các kịch bản Label Flipping và chưa chạy ma trận chéo trên các checkpoint Backdoor.
   - Ở `E-AC4` (Activation Clustering trên full dataset), bước phát hiện đã hoàn tất đủ `2 mốc × 3 seeds`, nhưng bước huấn luyện lại (*recovery*) mới thực hiện trên 1 run đại diện (`rate = 5%, seed = 42`) do chi phí huấn luyện cao (~22.118 giây).

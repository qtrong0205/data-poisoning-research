# Data Poisoning Research trên PlantVillage

## Thông tin nhóm thực hiện

| Thông tin                         | Nội dung                                                                                 |
| --------------------------------- | ---------------------------------------------------------------------------------------- |
| Môn học                           | IE105 – Nhập môn đảm bảo và an ninh thông tin                                            |
| Thành viên                        | Huỳnh Bảo Hân – 24520446                                                                 |
| Thành viên                        | Nguyễn Ngọc Khánh – 24520791                                                             |
| Thành viên                        | Đỗ Thanh Trí – 24521828                                                                  |
| Thành viên                        | Trần Đặng Quốc Trọng – 24521866                                                          |
| Google Drive – dữ liệu và kết quả | **https://drive.google.com/drive/folders/1tmwM08gH_YhiTQjoVeCXOghSvl7V7lP5?usp=sharing** |

## Giới thiệu đồ án

Đồ án nghiên cứu ảnh hưởng của **data poisoning** đối với mô hình phân loại bệnh cây trồng trên bộ dữ liệu **PlantVillage**, đồng thời khảo sát khả năng phát hiện và giảm thiểu dữ liệu bị đầu độc. Các thực nghiệm tập trung vào hai kiểu tấn công **Label Flipping** và **Backdoor**, cùng hai hướng phòng thủ **Loss-based Filtering** và **Activation Clustering**.

Mục tiêu là trả lời ba câu hỏi:

1. Tỷ lệ poisoning ảnh hưởng thế nào đến độ chính xác phân loại và hiệu quả tấn công?
2. Các phương pháp phòng thủ phát hiện được bao nhiêu mẫu độc, loại nhầm bao nhiêu mẫu sạch và khôi phục mô hình ra sao?
3. Label Flipping và Backdoor khác nhau thế nào về mức ảnh hưởng, khả năng phát hiện và chi phí phòng thủ?

## Dữ liệu và thiết kế thực nghiệm

- **Dataset:** PlantVillage, 38 lớp; ảnh đầu vào được resize về `224 × 224`.
- **Mô hình:** MobileNetV2 pretrained; đóng băng phần trích xuất đặc trưng và huấn luyện lại classifier cho 38 lớp.
- **Chia dữ liệu:** 80% train và 20% test, seed chia dữ liệu cố định là 42. Manifest và class mapping được tái sử dụng giữa các thí nghiệm.
- **Sweep:** subset train phân tầng 30% (13.028 ảnh), 3 epochs, seed 42. Đây là kết quả khám phá với một seed, không dùng để ước lượng độ biến thiên giữa các seed.
- **Confirm:** full train (43.429 ảnh), 5 epochs và ba seed 42/43/44 tại một số mốc. Chỉ tổng hợp mean ± std trong cùng điều kiện và cùng cấu hình.
- Test sạch được giữ nguyên khi đo Clean Accuracy (CA). Với Backdoor, ASR được tính trên ảnh test có trigger và loại ảnh thuộc target class khỏi mẫu số.

Tỷ lệ poisoning của Label Flipping random tính trên tập train đang dùng; targeted tính trên số mẫu thuộc source class. Vì vậy, không so sánh trực tiếp hai tỷ lệ nếu chưa nêu rõ mẫu số. Backdoor mặc định dùng patch vuông trắng 16 px ở góc dưới phải, target là `Corn_(maize)___healthy`.

## Kết quả thực nghiệm nổi bật

Các số liệu dưới đây là kết quả của cấu hình và seed được ghi rõ; chúng không đại diện cho mọi kiến trúc hoặc dataset.

| Thí nghiệm                      | Kết quả quan sát được                                                                                                                                                                                                                                                                                                                                                                                  | Cách diễn giải                                                                                                                         |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| Baseline                        | Sweep đạt CA **93,09%** trên subset 30%. Confirm full train có CA trung bình **95,12% ± 0,51 điểm %** trên ba seed.                                                                                                                                                                                                                                                                                    | Đây là các mốc riêng cho sweep và confirm; không so sánh chéo hai chế độ.                                                              |
| Label Flipping random (E-LF1)   | Trong sweep seed 42, CA giảm từ **93,03%** ở mức 1% xuống **70,78%** ở mức 40%; F1 tương ứng từ **90,15%** xuống **61,96%**. Confirm random tại các mức 5%, 10%, 20% có CA lần lượt khoảng **92,16%**, **91,11%**, **86,92%** (trung bình ba seed).                                                                                                                                                    | Trong cấu hình này, poisoning random tăng đi kèm suy giảm hiệu năng rõ hơn ở các mức cao.                                              |
| Label Flipping targeted (E-LF2) | Với seed 42, CA tại các mức 5%, 10%, 20% lần lượt là **93,27%**, **93,03%**, **92,37%**.                                                                                                                                                                                                                                                                                                               | Kết quả thuộc cặp source–target đã cấu hình; không đồng nhất mẫu số với E-LF1 random.                                                  |
| Backdoor (E-BD1)                | Ở sweep seed 42 với trigger mặc định, ASR tăng từ **0,04%** tại mức 1% lên **35,21%** tại mức 40%; CA giảm từ **93,32%** xuống **66,73%**.                                                                                                                                                                                                                                                             | Với trigger góc dưới phải, ASR còn thấp ở các mức poisoning thấp. Đây là kết quả cụ thể của một vị trí/kích thước trigger và một seed. |
| Vị trí trigger (E-BD3)          | Tại poisoning 20%, seed 42, ASR là **7,50%** ở góc dưới phải, **31,03%** ở góc trên trái và **61,58%** ở giữa ảnh.                                                                                                                                                                                                                                                                                     | Vị trí trigger ảnh hưởng đáng kể đến ASR trong cấu hình đã thử.                                                                        |
| Loss-based Filtering            | Notebook có lưu đồng thời `score_loss` và `score_knn`; kết quả minh họa E-LF1, rate 10%, seed 42 dùng k-NN disagreement làm điểm phát hiện chính. Run này ghi nhận Precision **52,50%**, Recall **99,92%**, FPR **10,05%**, ROC-AUC **99,46%**. Accuracy sau lọc và huấn luyện lại là **91,53%**, so với **88,82%** ở attack và **93,09%** ở baseline đối chiếu (đọc từ recovery summary đã kiểm tra). | Đây là một run cụ thể. Không nên gọi đây là kết quả của loss-score thuần túy hoặc khái quát thành hiệu quả chung của phương pháp.      |
| Activation Clustering           | Trong một run E-AC1 trên E-BD1 rate 20%, seed 42, detection có Precision **13,54%**, Recall **3,37%**, FPR **5,24%**. E-AC3 ở rate 20% giữ lại **97,16%** dữ liệu; recovery run ghi CA **75,29%** và ASR **21,47%**.                                                                                                                                                                                   | Kết quả cho thấy detection/recovery phụ thuộc mạnh vào cấu hình; các số này không phải tổng kết nhiều seed.                            |

### Nhận xét tổng hợp

- Label Flipping random gây suy giảm CA/F1 rõ dần khi tăng tỷ lệ poisoning trong sweep đã chạy.
- Hiệu quả Backdoor phụ thuộc trigger: chỉ thay đổi vị trí đã làm ASR khác nhau đáng kể ở cùng tỷ lệ 20%.
- Các defense thể hiện trade-off giữa bắt được mẫu độc và loại nhầm dữ liệu sạch. Kết quả một run không đủ để kết luận phương pháp nào luôn tốt hơn.
- Các run confirm Backdoor ở một số rate có biến động lớn giữa seed; cần trình bày đủ độ phân tán thay vì chỉ chọn một seed đại diện.

## Các pipeline trong đồ án

- **Baseline:** huấn luyện mô hình sạch, tạo mốc so sánh cho các attack.
- **Label Flipping:** thay đổi nhãn train theo chiến lược random hoặc targeted; test set không bị sửa nhãn.
- **Backdoor:** chèn trigger và gán nhãn target cho một phần ảnh train; đo CA trên test sạch và ASR trên test có trigger.
- **Loss-based Filtering:** notebook tính điểm `score_loss` và `score_knn`, đánh giá detection, loại các mẫu bị gắn cờ và huấn luyện mô hình khôi phục.
- **Activation Clustering:** trích activation theo nhãn được gán, giảm chiều PCA, phân cụm K-means và đánh giá detection; có các bước khảo sát tham số và recovery.

## Demo trực quan

Ứng dụng Streamlit hỗ trợ upload ảnh để xem dự đoán Baseline/Attack, duyệt kết quả và trực quan hóa các phân tích Backdoor, Label Flipping, Loss-based Filtering và Activation Clustering.

Demo là lớp trình bày kết quả, **không thay thế pipeline thực nghiệm**:

- Trang Backdoor gắn trigger minh họa lên ảnh upload; đây không phải phép đo ASR trên test set.
- Label Flipping xảy ra trên nhãn train, không phải thao tác biến đổi ảnh ở inference.
- Các trang defense đọc artifact đã xuất; không tự chạy detector hoặc retrain mô hình.
- Mã `E-LF*` xuất hiện trong cả Label Flipping và nhánh Loss-based Filtering; cần phân biệt theo thư mục và loại pipeline.
- Có thể dùng dữ liệu tổng hợp để kiểm tra giao diện, nhưng các số liệu đó không phải kết quả nghiên cứu.

## Dữ liệu và kết quả trên Google Drive

Toàn bộ dataset, manifest, checkpoint và kết quả thực nghiệm đã được tải lên Google Drive. Repository tập trung vào mã nguồn, cấu hình, notebook và demo; sử dụng đúng dữ liệu và artifact trên Drive để xem kết quả hoặc tái lập các run.

**Liên kết Google Drive:**

> [\[Drive\]](https://drive.google.com/drive/folders/1tmwM08gH_YhiTQjoVeCXOghSvl7V7lP5?usp=sharing)

## Cài đặt và bắt đầu

Yêu cầu Python tương thích với phiên bản PyTorch/Torchvision sử dụng. Nếu chạy GPU, cài PyTorch/Torchvision phù hợp với CUDA trên máy.

```bash
pip install -r requirements.txt
```

Sau khi đặt PlantVillage theo đường dẫn `data/plantvillage dataset/color/<class_name>/<image>`, chuẩn bị split và manifest:

```bash
python scripts/prepare_dataset.py
```

Baseline sweep:

```bash
python -m experiments.baseline.experiment --mode sweep --seed 42
```

Chạy ứng dụng demo:

```bash
pip install -r demo/requirements.txt
python -m streamlit run demo/app.py
```

Các cấu hình dataset, baseline, attack và Activation Clustering nằm trong `configs/`. Thực nghiệm Label Flipping, Backdoor và Loss-based Filtering được điều phối qua notebook/config tương ứng; Activation Clustering có thêm script trong `experiments/defenses/`.

> `scripts/prepare_dataset.py` giữ nguyên split/manifest hợp lệ. Không dùng `--force-split` hoặc `--force-manifest` trừ khi chủ động tạo lại bộ dữ liệu dùng chung.

## Cấu trúc repository

```text
configs/       Cấu hình dataset, mô hình, attack và defense
demo/          Ứng dụng Streamlit, phân tích và inference
docs/          Tài liệu kỹ thuật cho một số pipeline
experiments/   Entry point thí nghiệm và script Activation Clustering
notebooks/     Notebook thực nghiệm và phân tích
scripts/       Chuẩn bị dữ liệu và công cụ tổng hợp
src/           Logic attack, data, defense, evaluation và model
```

## Giới hạn và lưu ý khi trích dẫn kết quả

1. Thử nghiệm tập trung vào một dataset và MobileNetV2 pretrained với feature extractor đóng băng. Training engine vẫn gọi `model.train()`, do đó trạng thái BatchNorm có thể tiếp tục cập nhật dù trọng số feature không được optimizer cập nhật.
2. Sweep chỉ có một seed và subset 30%; dùng để quan sát xu hướng, không dùng để khẳng định độ ổn định giữa seed.
3. Confirm hiện có tại một số mốc, không bao phủ mọi tỷ lệ hoặc cấu hình. Riêng E-AC4 có detection confirm nhưng chỉ một run recovery đại diện; không diễn giải nó như recovery confirm đủ ba seed.
4. Loss-based Filtering được triển khai theo notebook; nhánh này dùng song song loss-score và k-NN disagreement, trong đó kết quả notebook minh họa chọn k-NN làm detector chính.
5. Activation Clustering phụ thuộc layer activation, PCA và tiêu chí cụm. Detection và recovery là hai giai đoạn khác nhau, cần báo cáo riêng Precision/Recall/F1/FPR, tỷ lệ dữ liệu giữ lại, CA và ASR sau defense.
6. Khi báo cáo, ghi rõ mode, số mẫu train/test, số epoch, seed, tỷ lệ và mẫu số poisoning, trigger, metric cùng đường dẫn artifact. Chỉ tổng hợp mean ± std giữa các seed thuộc cùng một điều kiện thực nghiệm.

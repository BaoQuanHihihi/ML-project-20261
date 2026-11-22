# Giao thức đánh giá

> **Trạng thái:** đây là bản nháp, chưa khóa, và sẽ khóa ở **Cổng 1**.
> Giá trị chính thức nằm trong [`configs/protocol.yaml`](../configs/protocol.yaml). File này giải thích lý do và quy tắc, về các cổng thì xem trong [`progress.md`](progress.md).

## 1. Mục đích và quy tắc thay đổi

Giao thức gồm dataset, cách chia tập, thước đo và các cột bị loại. Đây là **thỏa thuận chung của mọi mô hình và thí nghiệm**: hai kết quả chỉ so sánh được khi chạy cùng một giao thức. Code dùng chung thực thi giao thức nên không ai phải tự nhớ quy tắc:

| Thành phần | Việc nó làm |
|---|---|
| `src/protocol.py` | Đọc `protocol.yaml`, chặn trường còn `TBD`, kiểm tra checksum |
| `load_split()` (`src/data.py`) | Kiểm tra checksum, trả train/val. Chỉ trả test khi `test_set_open: true` |
| `evaluate()` (`src/evaluate.py`) | Tính cùng một bộ thước đo cho mọi mô hình |
| `run_experiment()` (`src/experiment.py`) | Bắt mọi mô hình đi qua hai hàm trên và ghi lại thông tin lần chạy |

**Sửa giao thức sau Cổng 1:**
1. Cả nhóm đồng ý.
2. Ghi một mục vào [`decisions.md`](decisions.md).
3. Làm trong một commit riêng.
4. Ghi chú các kết quả chạy dưới giao thức cũ là không còn so sánh được với kết quả mới.

## 2. Dữ liệu

| Mục | Giá trị |
|---|---|
| Dataset | NF-ToN-IoT-v2, University of Queensland |
| Nguồn | https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets |
| Quy mô | 16.940.496 flow, 43 đặc trưng NetFlow + 2 cột nhãn (nhãn nhị phân và loại tấn công); CSV 2,68 GB, hơi lệch so với bài báo ghi khoảng 2,47 GB |
| File gốc | `data/raw/NF-ToN-IoT-v2.csv`, SHA-256 `7751fb955ca50a2c113ec455eddd39ca23fcfa99eb1ab488c4526c43c2a20081` |
| Dữ liệu đã xử lý | `data/processed/`; checksum: TBD (điền sau khi chạy `prepare`) |
| Nơi chia sẻ | Drive chung (`shared_drive_url`): TBD |

Phân bố lớp theo bài báo. Đã đối chiếu với CSV: số liệu khớp từng lớp. Tên lớp trong CSV viết thường, trừ `Benign`.

Kiểm tra dữ liệu thô: không có giá trị thiếu, `inf` hay giá trị âm. Hai cột `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES` có giá trị cực lớn (tối đa khoảng 8,9×10³⁰⁴ và 1,9×10²⁵⁷), cần xử lý trước khi chuẩn hóa cho LR/MLP (xem mục 11).

| Lớp | Số flow | Tỷ lệ |
|---|---:|---:|
| Benign | 6.099.469 | 36,01% |
| Scanning | 3.781.419 | 22,32% |
| XSS | 2.455.020 | 14,49% |
| DDoS | 2.026.234 | 11,96% |
| Password | 1.153.323 | 6,81% |
| DoS | 712.609 | 4,21% |
| Injection | 684.465 | 4,04% |
| Backdoor | 16.809 | 0,10% |
| MITM | 7.723 | 0,05% |
| Ransomware | 3.425 | 0,02% |

## 3. Nhãn

- Cột nhãn đa lớp (`target`): `Attack`.
- Tên các lớp trong CSV: `Benign`, `backdoor`, `ddos`, `dos`, `injection`, `mitm`, `password`, `ransomware`, `scanning`, `xss`. Thứ tự (`class_names`): TBD (đề xuất: số dòng giảm dần). Thứ tự này là nhãn số 0..K−1 trong mọi kết quả.
- Cột nhãn nhị phân `Label` phải bị loại khỏi đặc trưng: đã xác nhận `Label` = 1 khi `Attack` khác `Benign`.

## 4. Các bước xử lý dữ liệu

Lệnh `python -m src.data prepare`, thứ tự cố định như sau:
1. Kiểm tra checksum file gốc.
2. Bỏ cột theo `drop_columns`.
3. **Chặn rò rỉ nhãn:** còn cột nào suy ra trực tiếp từ nhãn (mỗi lớp chỉ có một giá trị, ví dụ quên bỏ `Label`) thì `prepare` dừng và báo lỗi.
4. Khử trùng lặp nếu `deduplicate: true`. Số dòng trùng đặc trưng nhưng khác nhãn được ghi vào `prepare_summary.json` (`rows_with_conflicting_labels`).
5. Chia tập ngẫu nhiên, phân tầng theo nhãn (mục 6).
6. Lấy mẫu **chỉ tập train** (mục 7). Dòng train không được chọn ghi là `unused`.
7. Ghi `dataset.parquet` và `split.parquet`, in checksum để ghi vào giao thức.

`prepare` chỉ chạy **một lần**. Hai file kết quả đưa lên Drive chung, các thành viên khác tải về chứ không chạy lại.

## 5. Cột bị loại

Quyết định #3 trong [`decisions.md`](decisions.md), đang TBD.

| Nhóm | Cột | Lý do |
|---|---|---|
| Bắt buộc | `Label` (nhãn nhị phân) | Suy ra trực tiếp từ nhãn đa lớp, giữ lại là rò rỉ nhãn |
| Đề xuất bỏ | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT` | Định danh máy hoặc phiên trong testbed: mô hình sẽ học "ai" thay vì "hành vi". Bài báo gốc cũng bỏ các cột này "to avoid learning bias towards attacking and victim end nodes". `L4_DST_PORT` còn gây tranh cãi vì cũng mang thông tin dịch vụ hợp lệ |
| Nghi ngờ (quyết sau EDA và phép thử cây độ sâu ≤ 3) | `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` | `DNS_QUERY_ID` là mã giao dịch ngẫu nhiên. TTL có thể là "dấu vân tay" hệ điều hành của máy tấn công (bài báo chỉ bỏ TTL ở UNSW-NB15) |

## 6. Khử trùng lặp và chia tập

Quyết định #2, đang TBD.

- **Đề xuất chia tập:** ngẫu nhiên, phân tầng theo nhãn đa lớp, train/val/test = **60/20/20**, seed cố định.
  - Không chia theo thời gian được vì CSV không có cột thời gian (đã xác nhận).
  - Chọn 60/20/20 thay vì 70/10/20 vì macro-F1 bị lớp hiếm chi phối: val có khoảng 685 dòng Ransomware thay vì khoảng 342, nên tinh chỉnh và chọn k ổn định hơn.
- **Đề xuất khử trùng lặp:** có, làm **sau** khi bỏ cột và **trước** khi chia. Không khử thì một flow có thể nằm ở cả train lẫn test, làm điểm số cao giả tạo.
- **Còn mở:** xử lý các dòng trùng đặc trưng nhưng khác nhãn. Đếm ở EDA, quyết ở Cổng 1.

## 7. Lấy mẫu

Quyết định #1, đang TBD.

- **Đề xuất:**
  - **chỉ lấy mẫu train**, val và test giữ nguyên;
  - train lấy mẫu phân tầng theo tỷ lệ, tổng khoảng **1.000.000** dòng;
  - lớp có dưới **50.000** dòng trong train thì giữ toàn bộ.
- Lý do:
  - Máy 16 GB RAM, chạy 5 seed kèm tinh chỉnh, không thể train RF/MLP trên khoảng 10 triệu dòng.
  - Giữ nguyên test thì test có khoảng 685 dòng Ransomware và đúng phân bố thật.
- Hệ quả:
  - Lớp hiếm trong train có tỷ lệ cao hơn thực tế. Đây là chủ ý.
  - Mọi lớp lớn lấy mẫu cùng tỷ lệ, nên lớp chỉ hơi vượt `keep_all_below` có thể còn ít hơn ngưỡng này sau khi lấy mẫu.
- Số cuối cùng chốt ở Cổng 1, sau khi biết số dòng còn lại sau khử trùng lặp.

## 8. Thước đo

| Thước đo | Ghi chú |
|---|---|
| **macro-F1** | Thước đo chính, tính trên mọi lớp trong `class_names` |
| Recall từng lớp | |
| Confusion matrix | Theo thứ tự `class_names`; lưu CSV (số đếm) và PNG (màu là tỷ lệ theo hàng) |
| Thời gian train / infer | Giây, đo theo đồng hồ thực; máy chạy ghi trong `meta.json` |

- **Báo cáo:** trung bình ± độ lệch chuẩn mẫu (ddof = 1) qua các seed. Số seed là quyết định #4 (TBD; đề xuất 5 seed, từ 0 đến 4). Cách chia tập cố định nên seed chỉ đổi phần ngẫu nhiên của mô hình.
- **Dòng tham chiếu lớp đa số:** dự đoán mọi mẫu là lớp nhiều nhất của train (sau khi lấy mẫu). Không phải mô hình, chỉ là mức sàn; tự ghi vào `metrics.json` của mọi run.

## 9. Quy tắc chống rò rỉ

1. Tiền xử lý riêng của mô hình (ví dụ chuẩn hóa cho LR/MLP) **chỉ fit trên train** và nằm trong `fit()`.
2. Val dùng để tinh chỉnh, early stopping và chọn k.
3. Chọn đặc trưng bằng TreeSHAP **chỉ dùng train/val**.
4. Test **khóa tới Cổng 3**. Mở bằng một commit đặt `test_set_open: true`; mỗi cấu hình cuối chạy test **một lần**, sau đó không sửa thí nghiệm dựa trên kết quả test.
5. EDA trước Cổng 1 làm trên toàn bộ dữ liệu, chỉ để quyết định giao thức. Sau Cổng 1 chỉ làm trên train.

## 10. Ngân sách tinh chỉnh

Quyết định #4, đang TBD, đề xuất **cùng ngân sách** cho mọi mô hình để so sánh công bằng:

| Mô hình | Cách tinh chỉnh |
|---|---|
| RF, LightGBM, MLP | Random search **20 lần thử**, tối ưu macro-F1 trên val, seed 0 |
| Logistic regression | Lưới 5 giá trị C |
| Cây quyết định | Chỉ thử các độ sâu ≤ 3 |

## 11. Câu hỏi còn mở

- Ở Cổng 3, có gộp train + val để train lại không? Đề xuất: **không**, giữ nguyên mô hình đã chọn trên val (đơn giản, nhất quán với early stopping). (TBD)
- Xử lý các dòng trùng đặc trưng nhưng khác nhãn (mục 6).
- Xử lý các giá trị cực lớn ở `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES` (mục 2): TBD.
- Ngưỡng giảm macro-F1 tối đa trên val khi chọn top-k đặc trưng bằng TreeSHAP (B10): TBD. Phải chốt **trước** khi xem kết quả B10.

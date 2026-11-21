# Giao thức đánh giá

> **Trạng thái:** bản nháp, chưa khóa. Giao thức sẽ khóa ở **Cổng 1** (cuối tuần 1, ngày: TBD — cần duyệt).
> Giá trị chính thức của giao thức nằm trong [`configs/protocol.yaml`](../configs/protocol.yaml). File này giải thích lý do và quy tắc đi kèm.

## 1. Mục đích và quy tắc thay đổi

Giao thức đánh giá gồm dataset, cách chia tập, thước đo và các cột bị loại. Đây là **thỏa thuận chung của mọi mô hình và mọi thí nghiệm**: hai kết quả chỉ so sánh được với nhau khi cùng chạy dưới một giao thức.

Code dùng chung thực thi giao thức, nên không ai phải tự nhớ quy tắc:

| Thành phần | Việc nó làm |
|---|---|
| `src/protocol.py` | Đọc `protocol.yaml`, chặn trường còn `TBD`, kiểm tra checksum |
| `load_split()` (`src/data.py`) | Kiểm tra checksum dữ liệu và file chia tập, trả về train/val. Chỉ trả test khi `test_set_open: true` |
| `evaluate()` (`src/evaluate.py`) | Tính cùng một bộ thước đo cho mọi mô hình |
| `run_experiment()` (`src/experiment.py`) | Bắt mọi mô hình đi qua hai hàm trên và ghi lại toàn bộ thông tin lần chạy |

**Muốn sửa giao thức sau Cổng 1:**
1. Cả nhóm đồng ý.
2. Ghi một mục vào [`decisions.md`](decisions.md).
3. Tạo một commit riêng, chỉ sửa giao thức.
4. Mọi kết quả chạy dưới giao thức cũ phải được ghi chú là không còn so sánh được với kết quả mới.

## 2. Dữ liệu

| Mục | Giá trị |
|---|---|
| Dataset | NF-ToN-IoT-v2 (phiên bản NetFlow v2 của ToN-IoT), University of Queensland |
| Nguồn | https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets |
| Quy mô (theo bài báo gốc) | 16.940.496 flow, 43 đặc trưng NetFlow, 2 cột nhãn (nhị phân và loại tấn công), CSV khoảng 2,47 GB |
| File gốc | `dataset.raw_file`, checksum `dataset.raw_sha256`: TBD — cần duyệt |
| Dữ liệu đã xử lý | `data/processed/dataset.parquet` + `split.parquet`; checksum: TBD (điền sau khi chạy `prepare`) |
| Nơi chia sẻ | Drive chung (`shared_drive_url`): TBD — cần duyệt |

Phân bố lớp theo bài báo (dùng để lập kế hoạch; số thật sẽ xác nhận ở EDA):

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

- Cột nhãn đa lớp (`target`): TBD — cần duyệt. Dự kiến là `Attack`; xác nhận tên cột ở EDA.
- Tên các lớp và thứ tự của chúng (`class_names`): TBD — cần duyệt. Thứ tự này quy định nhãn số 0..K−1 trong mọi kết quả.
- Cột nhãn nhị phân phải bị loại khỏi đặc trưng, vì nó suy ra trực tiếp từ nhãn đa lớp.

## 4. Các bước xử lý dữ liệu (`python -m src.data prepare`)

Thứ tự cố định:
1. Kiểm tra checksum của file gốc.
2. Bỏ cột theo `drop_columns` (mục 5).
3. **Chặn rò rỉ nhãn:** nếu còn cột nào suy ra trực tiếp từ nhãn (mỗi lớp chỉ có đúng một giá trị, ví dụ quên bỏ `Label`), `prepare` dừng và báo lỗi.
4. Khử trùng lặp, nếu `deduplicate: true` (mục 6). Số dòng trùng đặc trưng nhưng khác nhãn được ghi vào `prepare_summary.json` (`rows_with_conflicting_labels`).
5. Chia tập ngẫu nhiên, phân tầng theo nhãn (mục 6).
6. Lấy mẫu **chỉ tập train** (mục 7). Các dòng train không được chọn ghi là `unused`.
7. Ghi `dataset.parquet` và `split.parquet`, rồi in checksum để ghi vào giao thức.

`prepare` chỉ chạy **một lần**. Hai file kết quả được đưa lên Drive chung, và các thành viên khác tải về chứ không tự chạy lại.

## 5. Cột bị loại — quyết định #3 (TBD — cần duyệt)

| Nhóm | Cột | Lý do |
|---|---|---|
| Bắt buộc | `Label` (nhãn nhị phân) | Suy ra trực tiếp từ nhãn đa lớp, giữ lại là rò rỉ nhãn |
| Đề xuất bỏ | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT` | Đây là định danh máy hoặc phiên trong testbed: mô hình sẽ học "ai" thay vì học "hành vi". Bài báo gốc cũng bỏ các cột này "to avoid learning bias towards attacking and victim end nodes". `L4_DST_PORT` còn gây tranh cãi vì cũng mang thông tin dịch vụ hợp lệ |
| Nghi ngờ (quyết sau EDA và phép thử bằng cây độ sâu ≤ 3) | `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` | `DNS_QUERY_ID` là mã giao dịch ngẫu nhiên. TTL có thể là "dấu vân tay" hệ điều hành của máy tấn công trong testbed (bài báo chỉ bỏ TTL ở UNSW-NB15) |

## 6. Khử trùng lặp và chia tập — quyết định #2 (TBD — cần duyệt)

- **Đề xuất chia tập:** ngẫu nhiên, phân tầng theo nhãn đa lớp, tỷ lệ train/val/test = **60/20/20**, seed chia cố định.
  - Không chia theo thời gian được, vì 43 đặc trưng NetFlow v2 không có cột thời gian (sẽ xác nhận ở EDA).
  - Chọn 60/20/20 thay vì 70/10/20 vì macro-F1 bị lớp hiếm chi phối. Với 60/20/20, val có khoảng 685 dòng Ransomware thay vì khoảng 342, nên việc tinh chỉnh và chọn k ổn định hơn.
- **Đề xuất khử trùng lặp:** có, thực hiện **sau** khi bỏ cột và **trước** khi chia. Nếu không khử, cùng một flow có thể nằm ở cả train lẫn test và làm điểm số cao giả tạo.
- **Còn mở:** cách xử lý các dòng trùng đặc trưng nhưng khác nhãn. Đếm ở EDA, quyết định ở Cổng 1.

## 7. Lấy mẫu — quyết định #1 (TBD — cần duyệt)

- **Đề xuất:**
  - **chỉ lấy mẫu tập train**, val và test giữ nguyên;
  - train lấy mẫu phân tầng theo tỷ lệ, tổng khoảng **1.000.000** dòng;
  - lớp nào có dưới **50.000** dòng trong train thì giữ toàn bộ.
- Lý do:
  - Máy 16 GB RAM, chạy 5 seed kèm tinh chỉnh, nên không thể huấn luyện RF/MLP trên khoảng 10 triệu dòng.
  - Giữ nguyên test thì test có khoảng 685 dòng Ransomware và giữ đúng phân bố thật.
- Hệ quả cần biết:
  - Trong train, các lớp hiếm có tỷ lệ cao hơn thực tế. Đây là chủ ý.
  - Mọi lớp lớn bị lấy mẫu theo cùng một tỷ lệ, nên một lớp chỉ hơi vượt ngưỡng `keep_all_below` có thể còn lại ít dòng hơn ngưỡng đó sau khi lấy mẫu.
- Các con số cuối cùng chốt ở Cổng 1, sau khi đã biết số dòng còn lại sau khử trùng lặp.

## 8. Thước đo

| Thước đo | Ghi chú |
|---|---|
| **macro-F1** | Thước đo chính, tính trên đủ mọi lớp trong `class_names` |
| Recall từng lớp | |
| Confusion matrix | Theo thứ tự `class_names`; lưu dạng CSV (số đếm) và PNG (màu thể hiện tỷ lệ theo hàng) |
| Thời gian train / infer | Giây, đo theo đồng hồ thực; máy chạy được ghi trong `meta.json` |

- **Báo cáo:** trung bình ± độ lệch chuẩn mẫu (ddof = 1) qua các seed. Số seed là quyết định #4 (TBD — cần duyệt; đề xuất 5 seed, từ 0 đến 4). Vì cách chia tập cố định, seed chỉ thay đổi phần ngẫu nhiên của mô hình.
- **Dòng tham chiếu lớp đa số:** dự đoán mọi mẫu là lớp nhiều nhất của tập train (tập train *sau khi lấy mẫu*). Đây không phải mô hình, chỉ là mức sàn, được tự động ghi vào `metrics.json` của mọi run.

## 9. Quy tắc chống rò rỉ

1. Tiền xử lý riêng của từng mô hình (ví dụ chuẩn hóa cho LR/MLP) **chỉ được fit trên train** và phải nằm bên trong `fit()` của mô hình.
2. Tập val dùng để tinh chỉnh, early stopping và chọn số đặc trưng k.
3. Lựa chọn đặc trưng bằng TreeSHAP **chỉ được dùng train/val**.
4. Tập test **khóa tới Cổng 3**. Mở bằng một commit đặt `test_set_open: true`, mỗi cấu hình cuối chạy test **một lần**, sau đó không sửa thí nghiệm dựa trên kết quả test.
5. EDA trước Cổng 1 làm trên toàn bộ dữ liệu, nhưng chỉ để quyết định giao thức. Sau Cổng 1, EDA chỉ làm trên train.

## 10. Ngân sách tinh chỉnh — quyết định #4 (TBD — cần duyệt)

Đề xuất áp dụng **cùng ngân sách** cho mọi mô hình để so sánh công bằng:

| Mô hình | Cách tinh chỉnh |
|---|---|
| RF, LightGBM, MLP | Random search **20 lần thử**, tối ưu macro-F1 trên val, seed 0 |
| Logistic regression | Lưới 5 giá trị C |
| Cây quyết định | Chỉ thử các độ sâu ≤ 3 |

## 11. Câu hỏi còn mở (chốt ở Cổng 1)

- Khi chạy test ở Cổng 3, có gộp train + val để huấn luyện lại không? Đề xuất: **không**, giữ nguyên mô hình đã chọn trên val. Cách này đơn giản và nhất quán với early stopping. (TBD — cần duyệt)
- Xử lý các dòng trùng đặc trưng nhưng khác nhãn (mục 6).

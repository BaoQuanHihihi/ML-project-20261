# Giao thức đánh giá

> **Trạng thái:** đã khóa ở **Cổng 1**; tập test đã mở ở **Cổng 3** (2026-12-22, D18). Muốn sửa thì theo quy tắc ở §1.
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
| Dữ liệu đã xử lý | `data/processed/`; 1.038.096 dòng, 33 đặc trưng + `row_id` + `dup_count` (không phải đặc trưng, xem §4). SHA-256 `dataset.parquet` = `460c7ffd0ff139cdd3afef56a3711d120baddd5ec87fa4adab0d9a8022bb0501`, `split.parquet` = `a85ab9f953556292cd0de5275316499bb409d35afc1b32865d2b3cced2e58d15` (B02 chạy lại: bỏ 11 cột theo D11 và D15, sửa giá trị lỗi theo D15) |
| Nơi chia sẻ | Drive chung (`shared_drive_url`) |

Phân bố lớp theo bài báo. Đã đối chiếu với CSV: số liệu khớp từng lớp. Tên lớp trong CSV viết thường, trừ `Benign`.

Kiểm tra dữ liệu thô: không có giá trị thiếu, `inf` hay giá trị âm. Hai cột `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES` có giá trị cực lớn (tối đa khoảng 8,9×10³⁰⁴ và 1,9×10²⁵⁷), cần xử lý trước khi chuẩn hóa cho LR/MLP (xem mục 9). Đã chốt bỏ hai cột này; các cột khác bị nProbe ghi sai (tràn số, rác bộ nhớ) được sửa trong `prepare` (D15).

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
- Tên các lớp trong CSV: `Benign`, `backdoor`, `ddos`, `dos`, `injection`, `mitm`, `password`, `ransomware`, `scanning`, `xss`. Thứ tự (`class_names`), đã chốt: theo số dòng **gốc** (trước khử trùng lặp) giảm dần, tức `Benign, scanning, xss, ddos, password, dos, injection, backdoor, mitm, ransomware`. Thứ tự này là nhãn số 0..K−1 trong mọi kết quả, không đổi lại sau khi khử trùng lặp.
- Cột nhãn nhị phân `Label` phải bị loại khỏi đặc trưng: đã xác nhận `Label` = 1 khi `Attack` khác `Benign`.

## 4. Các bước xử lý dữ liệu

Lệnh `python -m src.data prepare`, thứ tự cố định như sau:
1. Kiểm tra checksum file gốc.
2. Bỏ cột theo `drop_columns`.
3. **Sửa giá trị lỗi của nProbe** theo danh sách `repairs` (D15, `src/repair.py`), trước khi khử trùng lặp để các dòng chỉ khác nhau ở phần lỗi được gộp lại. Số dòng mỗi phép sửa đã đổi được ghi vào `prepare_summary.json` (`repairs`). Không khai báo `repairs` thì không sửa gì.
4. **Chặn rò rỉ nhãn:** còn cột nào suy ra trực tiếp từ nhãn (mỗi lớp chỉ có một giá trị, ví dụ quên bỏ `Label`) thì `prepare` dừng và báo lỗi.
5. Khử trùng lặp nếu `deduplicate: true`, giữ dòng xuất hiện đầu tiên. Mỗi dòng giữ lại mang cột `dup_count` = số dòng gốc nó đại diện (bằng 1 nếu không khử trùng lặp), nên tổng `dup_count` luôn bằng số dòng gốc và `prepare_summary.json` ghi `class_counts_before_dedup` (số dòng gốc từng lớp). `dup_count` **không phải đặc trưng**: `load_split()` loại nó khỏi `X`, chỉ dùng làm trọng số khi muốn mô phỏng dữ liệu chưa khử trùng lặp. Số dòng trùng đặc trưng nhưng khác nhãn được ghi vào `prepare_summary.json` (`rows_with_conflicting_labels`).
6. Chia tập ngẫu nhiên, phân tầng theo nhãn (mục 6).
7. Lấy mẫu **chỉ tập train** (mục 7). Dòng train không được chọn ghi là `unused`.
8. Ghi `dataset.parquet` và `split.parquet`, in checksum để ghi vào giao thức.

`prepare` chỉ chạy **một lần**. Hai file kết quả đưa lên Drive chung, các thành viên khác tải về chứ không chạy lại.

## 5. Cột bị loại

Quyết định #3 (D11) và D15 trong [`decisions.md`](decisions.md), đã chốt.

| Nhóm | Cột | Lý do |
|---|---|---|
| Bắt buộc | `Label` (nhãn nhị phân) | Suy ra trực tiếp từ nhãn đa lớp, giữ lại là rò rỉ nhãn |
| Bỏ (D11) | `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT` | Định danh máy hoặc phiên trong testbed: mô hình sẽ học "ai" thay vì "hành vi". Bài báo gốc cũng bỏ các cột này "to avoid learning bias towards attacking and victim end nodes". `L4_DST_PORT` còn gây tranh cãi vì cũng mang thông tin dịch vụ hợp lệ |
| Bỏ sau B03 (D11) | `DNS_QUERY_ID` | Mã giao dịch ngẫu nhiên, không mang hành vi; giữ lại thì các dòng chỉ khác mã này không được gộp khi khử trùng lặp |
| Giữ, theo dõi ở B10 (D11) | `MIN_TTL`, `MAX_TTL` | TTL có thể là "dấu vân tay" hệ điều hành của máy tấn công (bài báo chỉ bỏ TTL ở UNSW-NB15), nhưng cây nông ở B03 không dùng tới. B10 và B15: bỏ cặp TTL cùng hai cột cửa sổ TCP làm LightGBM mất 0,0092 trên val và 0,0163 trên test |
| Rác không sửa được (D15) | `SRC_TO_DST_SECOND_BYTES`, `DST_TO_SRC_SECOND_BYTES` | 95,5% là bản sao `IN_BYTES`/`OUT_BYTES`, phần còn lại là rác tới 8,9×10³⁰⁴ |
| Trùng 100% cột khác (D15) | `MAX_IP_PKT_LEN`, `ICMP_IPV4_TYPE`, `MIN_IP_PKT_LEN` | Lần lượt bằng `LONGEST_FLOW_PKT`, `ICMP_TYPE // 256`, `SHORTEST_FLOW_PKT` (khi khác 0) |

## 6. Khử trùng lặp và chia tập

Quyết định #2 (D10), đã chốt một phần.

- **Khử trùng lặp (đã chốt):** có, làm **sau** khi bỏ cột và **trước** khi chia. Không khử thì một flow có thể nằm ở cả train lẫn test, làm điểm số cao giả tạo.
- **Cách chia (đã chốt):** ngẫu nhiên, phân tầng theo nhãn đa lớp (`stratified_random`), seed chia `42`. Mỗi lớp được chia riêng theo tỷ lệ rồi gộp lại, nên ba tập giữ đúng tỷ lệ lớp của dữ liệu sau khử trùng lặp.
  - Không chia theo thời gian được vì CSV không có cột thời gian (đã xác nhận).
  - *Hạn chế, ghi thêm 2026-12-23, không đổi giao thức:* các flow của cùng một đợt tấn công có thể nằm ở cả train và test, dù không giống hệt nhau, nên điểm có thể lạc quan. Cross-validation ở B16 cũng chia ngẫu nhiên nên không khắc phục được.
- **Tỷ lệ chia (đã chốt, D10):** train/val/test = **60/20/20**.
  - Chọn 60/20/20 thay vì 70/10/20 vì macro-F1 bị lớp hiếm chi phối: val nhiều dòng lớp hiếm gấp đôi (trên dữ liệu gốc: khoảng 685 dòng Ransomware thay vì khoảng 342), nên tinh chỉnh và chọn k ổn định hơn.
  - Sau khử trùng lặp (1.038.096 dòng), val có 112 dòng `ransomware`, 693 `mitm`, 25 `backdoor`; test có 112, 693, 24 (số từng lớp ở `prepare_summary.json`).
- **Dòng trùng đặc trưng nhưng khác nhãn (đã chốt, D15):** giữ nguyên 19.983 dòng (1,92%) và nêu là hạn chế trong báo cáo. Ảnh hưởng nặng nhất ở `dos` (56,4% số dòng của lớp) và `mitm` (15,5%), đếm trên train + val.

## 7. Lấy mẫu

Quyết định #1 (D09), đã chốt: **không lấy mẫu** (`train_sampling: null`). Train dùng toàn bộ 622.857 dòng sau khử trùng lặp; val và test giữ nguyên.

- **Lý do:** sau khử trùng lặp chỉ còn 1.038.096 dòng (từ 16,9 triệu), đủ nhỏ để train trên máy 16 GB RAM. Ở B06, lần fit RF lâu nhất khi tinh chỉnh mất 129 giây.
- **Dự phòng:** nếu một lần fit RF trên toàn bộ train lâu hơn 15 phút thì đổi thành `{max_rows: 1000000, keep_all_below: 50000}`: chỉ lấy mẫu train, phân tầng theo tỷ lệ, lớp có dưới 50.000 dòng trong train thì giữ toàn bộ; val và test giữ nguyên.

## 8. Thước đo

| Thước đo | Ghi chú |
|---|---|
| **macro-F1** | Thước đo chính, tính trên mọi lớp trong `class_names` |
| Recall từng lớp | |
| Confusion matrix | Theo thứ tự `class_names`; lưu CSV (số đếm) và PNG (màu là tỷ lệ theo hàng) |
| Thời gian train / infer | Giây, đo theo đồng hồ thực; máy chạy ghi trong `meta.json` |

- **Báo cáo:** trung bình ± độ lệch chuẩn mẫu (ddof = 1) qua các seed. Số seed là quyết định #4 (D12, đã chốt): 5 seed, từ 0 đến 4, cho mọi run. Cách chia tập cố định nên seed chỉ đổi phần ngẫu nhiên của mô hình.
- **Dòng tham chiếu lớp đa số:** dự đoán mọi mẫu là lớp nhiều nhất của train (sau khi lấy mẫu, nếu có lấy mẫu). Không phải mô hình, chỉ là mức sàn; tự ghi vào `metrics.json` của mọi run.

## 9. Quy tắc chống rò rỉ

1. Tiền xử lý riêng của mô hình **chỉ fit trên train** và nằm trong `fit()`. Với LR/MLP: chuẩn hóa (`StandardScaler`). Hai cột `*_SECOND_BYTES` đã bỏ (D15) nên bước `log1p` và cắt phân vị của D13 không còn dùng; trước `StandardScaler` áp `log1p` (float64) cho cả 33 cột (D15, TV1 duyệt; dùng ở B05, B08, B11).
2. Val dùng để tinh chỉnh, early stopping và chọn k.
3. Chọn đặc trưng bằng TreeSHAP **chỉ dùng train/val**.
4. Test **khóa tới Cổng 3**. Mở bằng một commit đặt `test_set_open: true`; mỗi cấu hình cuối chạy test **một lần**, sau đó không sửa thí nghiệm dựa trên kết quả test.
5. EDA trước Cổng 1 làm trên toàn bộ dữ liệu, chỉ để quyết định giao thức. Sau Cổng 1 chỉ làm trên train.

## 10. Ngân sách tinh chỉnh

Quyết định #4 (D12), đã chốt: **cùng ngân sách** cho mọi mô hình để so sánh công bằng. Giá trị nằm ở `tuning_budget` trong `protocol.yaml`.

| Mô hình | Cách tinh chỉnh |
|---|---|
| RF, LightGBM, MLP | Random search **20 lần thử**, tối ưu macro-F1 trên val, seed 0. Không gian tìm kiếm của MLP: D14 |
| Logistic regression | Lưới C ∈ {0,01; 0,1; 1; 10; 100} |
| Cây quyết định | Độ sâu ∈ {1, 2, 3} |

Công cụ: `python -m src.tune <mô hình>` (B04), chỉ dùng train/val. Không gian random search nằm trong config mô hình (`search_space`); của RF đã chốt ở B06 (D12, TV1 duyệt); của LightGBM đã chốt ở B07 (D12, TV2 duyệt).

## 11. Câu hỏi còn mở

- ~~Ở Cổng 3, có gộp train + val để train lại không?~~ Đã chốt (D13): **không gộp**, mô hình cuối vẫn train trên train rồi chấm trên test.
- ~~Xử lý các dòng trùng đặc trưng nhưng khác nhãn~~: đã chốt (D15) là giữ nguyên (mục 6).
- ~~Xử lý các giá trị cực lớn ở `*_SECOND_BYTES`~~: đã chốt (D13), sau đó thay thế bởi D15: bỏ hai cột.
- ~~B11 dùng lại siêu tham số của bản toàn bộ đặc trưng hay tinh chỉnh lại (D12)~~: đã chốt (D12, TV1) là dùng lại, không tinh chỉnh lại.
- ~~Ngưỡng giảm macro-F1 khi chọn top-k (B10)~~: đã chốt (D13) là không đặt ngưỡng; nhóm chọn k dựa trên biểu đồ macro-F1 trên val theo k.

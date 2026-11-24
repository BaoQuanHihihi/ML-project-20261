# Nhật ký quyết định

Cụ thể:
- Mỗi quyết định gồm: **bối cảnh, lựa chọn, phương án đã loại, lý do**.
- Trạng thái: *Đã chốt*, *Chờ duyệt*, *Thay thế bởi <mã thành viên>*.
- Không xóa quyết định cũ, nếu đổi ý thì thêm mục mới và đánh dấu mục cũ là đã bị thay thế.

| ID | Quyết định | Trạng thái |
|---|---|---|
| D01 | Bộ mô hình so sánh | Đã chốt |
| D02 | Không dùng XGBoost, CatBoost, CNN, LSTM | Đã chốt |
| D03 | Công cụ theo dõi thí nghiệm | Đã chốt |
| D04 | Ngôn ngữ của docs và code | Đã chốt |
| D05 | Phiên bản Python và thư viện | Đã chốt |
| D06 | Thư viện viết MLP | Đã chốt |
| D07 | Quy trình git | Đã chốt |
| D08 | Cấu trúc dự án và cách tổ chức run | Đã chốt |
| D09 | Kích thước mẫu (#1) | Chờ duyệt |
| D10 | Cách chia tập và khử trùng lặp (#2) | Chờ duyệt (đã chốt một phần) |
| D11 | Các cột loại bỏ vì nghi rò rỉ (#3) | Chờ duyệt |
| D12 | Số seed và ngân sách tinh chỉnh (#4) | Đã chốt |
| D13 | Các câu hỏi giao thức nhỏ còn mở | Chờ duyệt (đã chốt một phần) |
| D14 | Phạm vi MLP | Đã chốt |

---

## D01 — Bộ mô hình so sánh
**Trạng thái:** Đã chốt · 2026-11-21

**Bối cảnh:** Đề tài là phân loại đa lớp tấn công mạng trên NF-ToN-IoT-v2, dùng LightGBM và TreeSHAP để chọn đặc trưng. Cần các mô hình đối chứng để biết LightGBM và tập đặc trưng do SHAP chọn có thật sự tốt hơn không.

**Lựa chọn:**
- **Baseline:** logistic regression, và cây quyết định độ sâu ≤ 3 (phép thử rò rỉ).
- **Random Forest.**
- **LightGBM**: mô hình chính, cũng là nguồn TreeSHAP.
- **MLP.**
- **Lớp đa số** chỉ là dòng tham chiếu, không phải mô hình; tự ghi vào `metrics.json` của mọi run.

**Phương án đã loại:** dùng lớp đa số và logistic regression làm baseline.

**Lý do chọn baseline:**
- Lớp đa số cho biết mô hình không học gì thì được bao nhiêu điểm, và cũng cho thấy accuracy là thước đo sai.
- Logistic regression trả lời câu hỏi bài toán có cần mô hình phi tuyến không. Nếu LR đã đạt điểm cao thì phần LightGBM vượt lên không còn nhiều ý nghĩa.
- Cây quyết định nông là phép thử rò rỉ dữ liệu rất rẻ.


**Lý do chọn Random Forest:** RF đại diện họ bagging, nên là đối chứng trực tiếp với boosting trong cùng họ mô hình cây. RF cũng dùng được TreeSHAP, nên kiểm tra được tập đặc trưng chọn từ LightGBM có dùng tốt cho mô hình cây khác không.

**Lý do chọn deep learning**: dùng để kiểm chứng giả thuyết rằng ưu thế trên dữ liệu bảng đến từ cấu trúc cây.

---

## D02 — Không dùng XGBoost, CatBoost, CNN, LSTM
**Trạng thái:** Đã chốt · 2026-11-21

**Bối cảnh:** Có nhiều mô hình phổ biến cho phát hiện xâm nhập (NIDS), nhưng thời gian của nhóm có hạn.

**Lựa chọn:** không đưa XGBoost, CatBoost, CNN, LSTM vào đồ án.

**Lý do:**
- XGBoost và CatBoost cùng họ GBDT với LightGBM: không thêm thông tin cho câu hỏi nghiên cứu mà tốn thời gian tinh chỉnh.
- CNN và LSTM: mỗi dòng là một flow dạng bảng độc lập, không có cột thời gian để dựng chuỗi. Thêm vào dễ làm phạm vi deep learning phình ra (rủi ro R2 trong [`risks.md`](risks.md)).

---

## D03 — Công cụ theo dõi thí nghiệm: thư mục `runs/` tự viết, không dùng MLflow
**Trạng thái:** Đã chốt · 2026-11-21

**Bối cảnh:** Mỗi run cần lưu config, commit, checksum, phiên bản thư viện, kết quả và trọng số.

**Lựa chọn:** `run_experiment()` ghi tất cả vào `runs/<model>/<YYYYMMDD-HHMM>_<model>_<commit>/`. Bảng so sánh giữa các run do một script nhỏ tổng hợp (backlog B14).

**Phương án đã loại:** chạy thêm MLflow trên máy cá nhân.

**Lý do:** `runs/` đã đủ. MLflow tạo nguồn dữ liệu thứ hai mà nhóm phải giữ khớp, và kéo theo một thư viện nặng.

---

## D04 — Ngôn ngữ của docs và code
**Trạng thái:** Đã chốt · 2026-11-21

**Lựa chọn:** docs, comment, docstring và thông báo lỗi bằng **tiếng Việt**. Tên biến, hàm, file và khóa config bằng **tiếng Anh**.

**Phương án đã loại:** docs tiếng Việt nhưng comment tiếng Anh; hoặc toàn bộ tiếng Anh.

**Lý do:** Báo cáo nộp bằng tiếng Việt, và mọi thành viên cần đọc hiểu phần của người khác (rủi ro R5 trong [`risks.md`](risks.md)). Tên tiếng Anh theo quy ước Python và khớp API thư viện.

---

## D05 — Python 3.12 và phiên bản thư viện
**Trạng thái:** Đã chốt · 2026-11-21

**Lựa chọn:** Python 3.12. Thư viện khóa phiên bản bằng `==` trong `requirements.txt` (tra trên PyPI ngày 2026-11-21).

**Phương án đã loại:**
- Python 3.15: `pyyaml 6.0.3` chưa có wheel cho bản này.
- Python 3.14: máy thành viên dễ chưa cài.
- Python 3.11: `numpy 2.5` và `shap 0.54` yêu cầu Python ≥ 3.12.

**Lý do:** Mọi thư viện đều có wheel cp312, kể cả macOS arm64.

---

## D06 — MLP viết bằng PyTorch
**Trạng thái:** Đã chốt · 2026-11-21

**Phương án đã loại:** `scikit-learn MLPClassifier`: không có dropout hay batchnorm, chỉ chạy CPU, ít chỗ kiểm soát.

**Lý do:**
- Dùng được loss có trọng số theo lớp, quan trọng vì Ransomware chỉ chiếm 0,02% dữ liệu.
- Tự kiểm soát early stopping, batch và dropout.
- Chạy được MPS trên Mac.
- Cổng 2 có chỗ để quyết định mở rộng hay không.

---

## D07 — Quy trình git
**Trạng thái:** Đã chốt · 2026-11-21

**Lựa chọn:**
- Không sửa trực tiếp trên `main`.
- Mỗi việc làm trên một nhánh riêng, xong mới merge vào `main`.
- Commit theo dạng `<type>: <mô tả>`, với type là feat / fix / refactor / docs / test / chore / perf / ci.

**Lý do:** Giữ `main` luôn chạy được. Commit hash trong `runs/` chỉ có ý nghĩa khi trỏ tới code nhóm đã chấp nhận.

---

## D08 — Cấu trúc dự án và cách tổ chức run
**Trạng thái:** Đã chốt · 2026-11-21 (duyệt cùng kế hoạch dựng khung)

| Lựa chọn | Lý do |
|---|---|
| Giá trị giao thức nằm trong `configs/protocol.yaml`; `docs/evaluation_protocol.md` giải thích lý do | Code đọc và tự kiểm tra được (checksum, cột bị loại, tỷ lệ chia, khóa test); đọc từ markdown thì dễ vỡ |
| Mỗi mô hình một config riêng (`logreg`, `dtree`, `rf`, `lgbm`, `mlp`), không có `baseline.yaml` | Mỗi run là một mô hình nên tên thư mục run luôn rõ |
| Có `tests/` (pytest) cho code giao thức | Code giao thức là thỏa thuận chung, cần test chứng minh đúng |
| Tách `data/raw/` (gốc, không sửa) và `data/processed/` (do `prepare` tạo, chia sẻ qua Drive) | Mỗi loại có checksum riêng |
| Một run = một config chạy với **mọi** seed; mỗi seed một thư mục con `seed_<s>/` | `metrics.json` có sẵn mean ± std, mỗi run ứng với đúng một dòng log |
| Experiment log thêm cột *Ngày* và *Người đọc lại* | Để kiểm tra được DoD "đã có người khác đọc" |

---

## D09 — Kích thước mẫu (quyết định #1)
**Trạng thái:** Chờ duyệt (chốt ở Cổng 1, sau khi có số liệu EDA)

**Bối cảnh:**
- 16,9 triệu flow; máy 16 GB RAM; cần chạy 5 seed kèm tinh chỉnh.
- Lớp hiếm rất nhỏ: Ransomware có 3.425 dòng, MITM 7.723, Backdoor 16.809.
- Kinh nghiệm của thành viên từng làm với dataset này: sau khi bỏ 4 cột IP/port và khử trùng lặp, chỉ còn khoảng 2,5 triệu dòng. B01 cần xác nhận lại với đúng tập cột bị bỏ (D11).

**Phương án thay thế (nếu B01 xác nhận khoảng 2,5 triệu dòng):** không lấy mẫu (`train_sampling: null`). Train khi đó khoảng 1,5 triệu dòng, lấy mẫu xuống 1 triệu tiết kiệm không đáng kể. Dự phòng: nếu một lần fit RF trên toàn bộ train lâu hơn 15 phút thì quay lại đề xuất dưới đây.

**Đề xuất:**
- **Chỉ lấy mẫu tập train**; val và test giữ nguyên.
- Train lấy mẫu phân tầng theo tỷ lệ, tổng khoảng 1.000.000 dòng.
- Lớp nào có dưới 50.000 dòng trong train thì giữ toàn bộ.
- Trong `protocol.yaml`: `train_sampling: {max_rows: 1000000, keep_all_below: 50000}`.

**Phương án đã loại (đề xuất):** lấy mẫu toàn bộ dữ liệu trước (ví dụ 10%) rồi mới chia. Test chỉ còn khoảng 70 dòng Ransomware, recall lớp này sẽ dao động rất mạnh.

**Lý do:**
- Macro-F1 bị lớp hiếm chi phối. Giữ nguyên test thì test có khoảng 685 dòng Ransomware và đúng phân bố thật.
- Giữ toàn bộ lớp hiếm trong train để mô hình đủ mẫu học.

---

## D10 — Cách chia tập và khử trùng lặp (quyết định #2)
**Trạng thái:** Chờ duyệt (đã chốt một phần · 2026-11-24)

**Đã chốt:**
- **Có** khử trùng lặp, làm sau khi bỏ cột và trước khi chia (`deduplicate: true`).
- Chia ngẫu nhiên, phân tầng theo nhãn đa lớp (`split.method: stratified_random`): chia từng lớp theo tỷ lệ rồi gộp lại, nên train/val/test giữ đúng tỷ lệ lớp của dữ liệu **sau khử trùng lặp**.
- Seed chia: `split.seed: 42`, khác dải seed mô hình 0–4 để khỏi nhầm.

**Còn chờ (chốt ở Cổng 1, sau B01):** tỷ lệ chia. Đề xuất **60/20/20**; cần xem số dòng lớp hiếm sau khử trùng lặp còn đủ cho val và test không.

**Phương án đã loại:**
- Chia theo thời gian: vì không có cột thời gian.
- Tỷ lệ 70/10/20: val chỉ có khoảng 342 dòng Ransomware.
- Không khử trùng lặp.

**Lý do:**
- Val cần đủ mẫu lớp hiếm để tinh chỉnh và chọn k ổn định; train của các lớp lớn vốn dư và sẽ bị lấy mẫu.
- Không khử trùng lặp thì một flow có thể nằm ở cả train lẫn test, làm điểm số cao giả tạo, và cũng tốn dung lượng lưu trữ.

---

## D11 — Các cột loại bỏ vì nghi rò rỉ (quyết định #3)
**Trạng thái:** Chờ duyệt (chốt sau EDA và phép thử B03)

**Đề xuất:**
- **Bắt buộc:** `Label` (nhãn nhị phân).
- **Bỏ:** `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`.
- **Nghi ngờ:** `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL`.

**Lý do:**
- IP và port là định danh máy hoặc phiên trong testbed. Bài báo gốc cũng bỏ các cột này "to avoid learning bias towards attacking and victim end nodes".
- `L4_DST_PORT` còn gây tranh cãi vì cũng mang thông tin dịch vụ hợp lệ.
- `DNS_QUERY_ID` là mã giao dịch ngẫu nhiên.
- TTL có thể là "dấu vân tay" hệ điều hành của máy tấn công.

---

## D12 — Số seed và ngân sách tinh chỉnh (quyết định #4)
**Trạng thái:** Đã chốt · 2026-11-24

**Lựa chọn:**
- **5 seed (0–4)** cho **mọi run** (theo D08, mỗi run chạy đủ các seed), không riêng cấu hình cuối. Cách chia tập cố định nên seed chỉ đổi phần ngẫu nhiên của mô hình.
- Tinh chỉnh (`tuning_budget` trong `protocol.yaml`):
  - RF, LightGBM, MLP: random search **20 lần thử**, tối ưu macro-F1 trên val, seed 0. Không gian tìm kiếm của MLP: D14.
  - Logistic regression: lưới C ∈ {0,01; 0,1; 1; 10; 100}.
  - Cây quyết định: độ sâu ∈ {1, 2, 3}.

**Còn mở:** ở B11 (train lại với top-k đặc trưng), dùng lại siêu tham số đã tìm với toàn bộ đặc trưng hay tinh chỉnh lại? TBD — cần duyệt.

**Lý do:**
- Cùng ngân sách thì so sánh mới công bằng.
- 5 seed là mức tối thiểu để ước lượng độ lệch chuẩn.
- Chi phí sẽ ước lượng lại sau khi đo thời gian run đầu tiên.

---

## D13 — Các câu hỏi giao thức nhỏ còn mở
**Trạng thái:** Chờ duyệt

| Câu hỏi | Đề xuất |
|---|---|
| Ở Cổng 3, có gộp train + val để train lại trước khi chạy test không? | **Đã chốt: không gộp.** Mô hình cuối vẫn train trên train, chấm trên test (đúng như `--test` đang làm). Lý do: LightGBM và MLP cần val để dừng sớm; val không được lấy mẫu nên gộp vào sẽ thêm khoảng 3 triệu dòng, phá cách lấy mẫu của D09; không phải sửa code |
| Xử lý thế nào với các dòng trùng đặc trưng nhưng khác nhãn? | TBD |
| Xử lý thế nào với giá trị cực lớn (tới khoảng 10³⁰⁴) ở `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES`? | **Đã chốt (2026-11-24):** chỉ với LR và MLP, trong `fit()`: biến đổi `log1p`, rồi cắt ở phân vị 99,9 tính trên train, sau đó mới chuẩn hóa. Mô hình cây không cần xử lý (cây chỉ dùng thứ tự giá trị). `prepare` không sửa dữ liệu |
| Độ lệch chuẩn qua các seed tính kiểu gì? | Độ lệch chuẩn mẫu (ddof = 1); code đang tính theo cách này |
| Khi chọn top-k đặc trưng bằng TreeSHAP (B10), chọn k thế nào? | **Đã chốt:** không đặt ngưỡng giảm macro-F1 cố định. Vẽ biểu đồ macro-F1 trên val (mean ± std qua các seed) theo số đặc trưng k; nhóm xem biểu đồ rồi chọn k phù hợp và ghi lý do vào một mục mới trong file này. Chỉ dùng train/val, test vẫn khóa |

---

## D14 — Phạm vi MLP: dừng ở MLP cơ bản
**Trạng thái:** Đã chốt · 2026-11-24

**Bối cảnh:** Cổng 2 hỏi có đầu tư thêm cho MLP không. Thời gian còn khoảng 4 tuần, mọi mục backlog đều chưa làm, và rủi ro R2 (phạm vi deep learning phình ra) đang được theo dõi.

**Lựa chọn:** chỉ làm **MLP cơ bản**, tức MLP làm đúng như B08 mô tả, với cùng ngân sách tinh chỉnh như các mô hình khác (D12):

| Thành phần | Nội dung |
|---|---|
| Tiền xử lý | Xử lý giá trị cực lớn ở `*_SECOND_BYTES` theo D13, rồi chuẩn hóa (`StandardScaler`); tất cả chỉ fit trên train |
| Kiến trúc | Mạng truyền thẳng (feed-forward) vài lớp ẩn, ReLU, dropout |
| Loss | Cross-entropy; thêm trọng số lớp chỉ khi B09 cho thấy có lợi, giống các mô hình cây |
| Tối ưu | Adam, learning rate cố định |
| Dừng sớm | Theo macro-F1 trên val, patience 5 epoch, tối đa 50 epoch |
| Tinh chỉnh | Theo `tuning_budget` (D12), cùng ngân sách với RF và LightGBM |

Không gian tìm kiếm cho 20 lần thử (đã chốt 2026-11-24):

| Siêu tham số | Giá trị |
|---|---|
| Số lớp ẩn | {2, 3} |
| Độ rộng mỗi lớp ẩn | {128, 256, 512} |
| Dropout | {0; 0,1; 0,3} |
| Learning rate | log-uniform trong [1e-4, 1e-2] |
| Batch size | {1024, 4096} |
| Weight decay | {0; 1e-5; 1e-4} |

**Phương án đã loại:** đầu tư thêm sau Cổng 2: tinh chỉnh nhiều hơn ngân sách chung, learning-rate scheduler, kiến trúc sâu hơn hoặc có residual, focal loss, oversampling/SMOTE cho lớp hiếm, ensemble nhiều MLP, embedding cho cột rời rạc.

**Lý do:**
- MLP dùng để kiểm chứng giả thuyết "ưu thế trên dữ liệu bảng đến từ cấu trúc cây" (D01). Câu hỏi này cần MLP được tinh chỉnh **cùng ngân sách** với mô hình cây; các kỹ thuật thêm chỉ dành cho MLP sẽ làm so sánh không còn công bằng.
- Giữ thời gian cho các mục Must (B10, B11, B15) và tránh R2.

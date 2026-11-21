# Nhật ký quyết định

Mỗi quyết định gồm: **bối cảnh, lựa chọn, phương án đã loại, lý do**. Có ba trạng thái: *Đã chốt*, *Chờ duyệt*, và *Thay thế bởi Dxx*. Không xóa quyết định cũ; nếu đổi ý thì thêm một mục mới và đánh dấu mục cũ là đã bị thay thế.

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
| D10 | Cách chia tập và khử trùng lặp (#2) | Chờ duyệt |
| D11 | Các cột loại bỏ vì nghi rò rỉ (#3) | Chờ duyệt |
| D12 | Số seed và ngân sách tinh chỉnh (#4) | Chờ duyệt |
| D13 | Các câu hỏi giao thức nhỏ còn mở | Chờ duyệt |

---

## D01 — Bộ mô hình so sánh
**Trạng thái:** Đã chốt · 2026-11-21

**Bối cảnh:** Đề tài là phân loại đa lớp tấn công mạng trên NF-ToN-IoT-v2, dùng LightGBM và TreeSHAP để lựa chọn đặc trưng. Cần các mô hình đối chứng để biết LightGBM và tập đặc trưng do SHAP chọn có thực sự tốt hơn hay không.

**Lựa chọn:**
- **Baseline:** logistic regression, và cây quyết định độ sâu ≤ 3 (dùng làm phép thử rò rỉ).
- **Random Forest.**
- **LightGBM**: mô hình chính, cũng là nguồn TreeSHAP.
- **MLP.**
- **Lớp đa số** chỉ là dòng tham chiếu, không phải mô hình. Nó được tự động ghi vào `metrics.json` của mọi run.

**Phương án đã loại:** dùng lớp đa số và logistic regression làm baseline.

**Lý do chọn baseline:**


**Lý do chọn Random Forest:** RF là đại diện của họ bagging cây, nên là đối chứng trực tiếp với boosting (LightGBM) trong cùng họ mô hình cây. RF cũng dùng được TreeSHAP, nhờ đó kiểm tra được tập đặc trưng chọn từ LightGBM có dùng tốt cho một mô hình cây khác hay không.

---

## D02 — Không dùng XGBoost, CatBoost, CNN, LSTM
**Trạng thái:** Đã chốt · 2026-11-21

**Bối cảnh:** Có nhiều mô hình phổ biến cho bài toán phát hiện xâm nhập (NIDS), nhưng thời gian của nhóm có hạn.

**Lựa chọn:** không đưa XGBoost, CatBoost, CNN, LSTM vào phạm vi đồ án.

**Lý do:**
- XGBoost và CatBoost cùng họ GBDT với LightGBM, nên không thêm thông tin cho câu hỏi nghiên cứu mà còn tốn thời gian tinh chỉnh.
- CNN và LSTM: mỗi dòng dữ liệu là một flow độc lập dạng bảng, không có cột thời gian để dựng chuỗi. Thêm vào dễ làm phạm vi deep learning phình ra (rủi ro R2).

---

## D03 — Công cụ theo dõi thí nghiệm: thư mục `runs/` tự viết, không dùng MLflow
**Trạng thái:** Đã chốt · 2026-11-21

**Bối cảnh:** Mỗi run cần lưu lại config, commit, checksum, phiên bản thư viện, kết quả và trọng số.

**Lựa chọn:** `run_experiment()` ghi toàn bộ vào `runs/<YYYYMMDD-HHMM>_<model>_<commit>/`. Khi đã có run thật, bảng so sánh giữa các run sẽ do một script nhỏ tổng hợp (backlog B11).

**Phương án đã loại:** chạy thêm MLflow trên máy cá nhân.

**Lý do:** `runs/` đã đủ cho yêu cầu. Thêm MLflow sẽ tạo nguồn dữ liệu thứ hai mà nhóm phải giữ khớp, và kéo theo một thư viện nặng.

---

## D04 — Ngôn ngữ của docs và code
**Trạng thái:** Đã chốt · 2026-11-21

**Lựa chọn:** docs, comment, docstring và thông báo lỗi viết bằng **tiếng Việt**. Tên biến, hàm, file và khóa config viết bằng **tiếng Anh**.

**Phương án đã loại:** docs tiếng Việt nhưng comment tiếng Anh; hoặc toàn bộ tiếng Anh.

**Lý do:** Báo cáo nộp bằng tiếng Việt, và mọi thành viên cần đọc hiểu được phần của người khác (rủi ro R5). Tên tiếng Anh theo quy ước của Python và khớp với API của thư viện.

---

## D05 — Python 3.12 và phiên bản thư viện
**Trạng thái:** Đã chốt · 2026-11-21

**Lựa chọn:** Python 3.12. Các thư viện được khóa phiên bản bằng `==` trong `requirements.txt` (tra trên PyPI ngày 2026-11-21).

**Phương án đã loại:**
- Python 3.15: `pyyaml 6.0.3` chưa có wheel cho bản này.
- Python 3.14: máy của các thành viên dễ chưa cài.
- Python 3.11: `numpy 2.5` và `shap 0.54` yêu cầu Python ≥ 3.12.

**Lý do:** Mọi thư viện đều có wheel cp312, kể cả trên macOS arm64.

---

## D06 — MLP viết bằng PyTorch
**Trạng thái:** Đã chốt · 2026-11-21

**Phương án đã loại:** `scikit-learn MLPClassifier`. Nó không có dropout hay batchnorm, chỉ chạy trên CPU, và ít chỗ để kiểm soát.

**Lý do:**
- Có thể dùng loss có trọng số theo lớp, quan trọng vì Ransomware chỉ chiếm 0,02% dữ liệu.
- Tự kiểm soát early stopping, batch và dropout.
- Chạy được MPS trên Mac.
- Cổng 2 có chỗ để quyết định mở rộng hay không.

---

## D07 — Quy trình git
**Trạng thái:** Đã chốt · 2026-11-21

**Lựa chọn:**
- Không sửa trực tiếp trên `main`.
- Mỗi việc làm trên một nhánh riêng, xong việc mới merge vào `main`.
- Commit theo dạng `<type>: <mô tả>`, với type là feat / fix / refactor / docs / test / chore / perf / ci.

**Lý do:** Giữ `main` luôn ở trạng thái chạy được. Commit hash trong `runs/` chỉ có ý nghĩa khi trỏ tới code đã được nhóm chấp nhận.

---

## D08 — Cấu trúc dự án và cách tổ chức run
**Trạng thái:** Đã chốt · 2026-11-21 (duyệt cùng kế hoạch dựng khung)

| Lựa chọn | Lý do |
|---|---|
| Giá trị giao thức nằm trong `configs/protocol.yaml`; `docs/evaluation_protocol.md` giải thích lý do | Code đọc được và tự kiểm tra (checksum, cột bị loại, tỷ lệ chia, khóa test); đọc từ markdown thì dễ vỡ |
| Mỗi mô hình có một config riêng (`logreg`, `dtree`, `rf`, `lgbm`, `mlp`), không có `baseline.yaml` | Mỗi run là một mô hình, nên tên thư mục run luôn rõ ràng |
| Có `tests/` (pytest) cho code giao thức | Code giao thức là thỏa thuận chung, cần test chứng minh nó đúng |
| Tách `data/raw/` (gốc, không sửa) và `data/processed/` (do `prepare` tạo, chia sẻ qua Drive) | Mỗi loại có checksum riêng |
| Một run = một config chạy với **mọi** seed; mỗi seed có thư mục con `seed_<s>/` | `metrics.json` có sẵn mean ± std, và mỗi run tương ứng đúng một dòng log |
| Experiment log có thêm cột *Ngày* và *Người đọc lại* | Để kiểm tra được DoD "đã có người khác đọc" |

---

## D09 — Kích thước mẫu (quyết định #1)
**Trạng thái:** Chờ duyệt (chốt ở Cổng 1, sau khi có số liệu EDA)

**Bối cảnh:**
- Bộ dữ liệu có 16,9 triệu flow; máy 16 GB RAM; cần chạy 5 seed kèm tinh chỉnh.
- Lớp hiếm rất nhỏ: Ransomware có 3.425 dòng, MITM 7.723, Backdoor 16.809.

**Đề xuất:**
- **Chỉ lấy mẫu tập train**; val và test giữ nguyên.
- Train lấy mẫu phân tầng theo tỷ lệ, tổng khoảng 1.000.000 dòng.
- Lớp nào có dưới 50.000 dòng trong train thì giữ toàn bộ.
- Trong `protocol.yaml`: `train_sampling: {max_rows: 1000000, keep_all_below: 50000}`.

**Phương án đã loại (đề xuất):** lấy mẫu toàn bộ dữ liệu trước (ví dụ 10%) rồi mới chia. Khi đó test chỉ còn khoảng 70 dòng Ransomware, nên recall của lớp này dao động rất mạnh.

**Lý do:**
- Macro-F1 bị lớp hiếm chi phối. Giữ nguyên test thì test có khoảng 685 dòng Ransomware và đúng phân bố thật.
- Giữ toàn bộ lớp hiếm trong train giúp mô hình có đủ mẫu để học.

---

## D10 — Cách chia tập và khử trùng lặp (quyết định #2)
**Trạng thái:** Chờ duyệt

**Đề xuất:**
- Chia ngẫu nhiên, phân tầng theo nhãn đa lớp, tỷ lệ **60/20/20**, seed chia cố định.
- **Có** khử trùng lặp, làm sau khi bỏ cột và trước khi chia.

**Phương án đã loại (đề xuất):**
- Chia theo thời gian: không làm được vì không có cột thời gian (xác nhận ở EDA).
- Tỷ lệ 70/10/20: val chỉ có khoảng 342 dòng Ransomware.
- Không khử trùng lặp.

**Lý do:**
- Val cần đủ mẫu của lớp hiếm để tinh chỉnh và chọn k cho ổn định; phần train của các lớp lớn vốn dư và sẽ bị lấy mẫu.
- Nếu không khử trùng lặp, cùng một flow có thể nằm ở cả train lẫn test, làm điểm số cao giả tạo.

---

## D11 — Các cột loại bỏ vì nghi rò rỉ (quyết định #3)
**Trạng thái:** Chờ duyệt (chốt sau EDA và phép thử B03)

**Đề xuất:**
- **Bắt buộc:** `Label` (nhãn nhị phân).
- **Bỏ:** `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`.
- **Nghi ngờ:** `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL`.

**Lý do:**
- IP và port là định danh máy hoặc phiên trong testbed. Bài báo gốc của bộ dữ liệu cũng bỏ các cột này "to avoid learning bias towards attacking and victim end nodes".
- `L4_DST_PORT` còn gây tranh cãi, vì nó cũng mang thông tin dịch vụ hợp lệ.
- `DNS_QUERY_ID` là mã giao dịch ngẫu nhiên.
- TTL có thể là "dấu vân tay" hệ điều hành của máy tấn công.

---

## D12 — Số seed và ngân sách tinh chỉnh (quyết định #4)
**Trạng thái:** Chờ duyệt

**Đề xuất:**
- **5 seed (0–4)** cho mỗi cấu hình cuối. Cách chia tập cố định, nên seed chỉ thay đổi phần ngẫu nhiên của mô hình.
- Tinh chỉnh:
  - RF, LightGBM, MLP: random search **20 lần thử**, tối ưu macro-F1 trên val, seed 0.
  - Logistic regression: lưới 5 giá trị C.
  - Cây quyết định: chỉ thử các độ sâu ≤ 3.

**Lý do:**
- Cùng ngân sách thì so sánh mới công bằng.
- 5 seed là mức tối thiểu để ước lượng độ lệch chuẩn.
- Chi phí cụ thể sẽ ước lượng lại sau khi đo thời gian của run đầu tiên.

---

## D13 — Các câu hỏi giao thức nhỏ còn mở
**Trạng thái:** Chờ duyệt

| Câu hỏi | Đề xuất |
|---|---|
| Ở Cổng 3, có gộp train + val để huấn luyện lại trước khi chạy test không? | Không. Giữ nguyên mô hình đã chọn trên val, nhất quán với early stopping |
| Xử lý thế nào với các dòng trùng đặc trưng nhưng khác nhãn? | Quyết định sau khi EDA đếm được số dòng này; `prepare` cũng ghi con số này vào `prepare_summary.json` (`rows_with_conflicting_labels`) |
| Độ lệch chuẩn qua các seed tính kiểu gì? | Độ lệch chuẩn mẫu (ddof = 1); code hiện đang tính theo cách này |

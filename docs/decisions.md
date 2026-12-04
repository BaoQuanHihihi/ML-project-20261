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
| D09 | Kích thước mẫu (#1) | Đã chốt |
| D10 | Cách chia tập và khử trùng lặp (#2) | Đã chốt |
| D11 | Các cột loại bỏ vì nghi rò rỉ (#3) | Đã chốt một phần (có kết quả B03, chờ đọc lại và duyệt) |
| D12 | Số seed và ngân sách tinh chỉnh (#4) | Đã chốt |
| D13 | Các câu hỏi giao thức nhỏ còn mở | Đã chốt (một mục phụ thuộc D11) |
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
**Trạng thái:** Đã chốt · 2026-12-03 (TV1 duyệt, dựa trên bằng chứng B01 ngày 2026-11-26)

**Đã chốt:** `train_sampling: null` (không lấy mẫu). Dự phòng: nếu một lần fit RF trên toàn bộ train lâu hơn 15 phút thì quay lại phương án lấy mẫu bên dưới.

**Bối cảnh:**
- 16,9 triệu flow; máy 16 GB RAM; cần chạy 5 seed kèm tinh chỉnh.
- Lớp hiếm rất nhỏ: Ransomware có 3.425 dòng, MITM 7.723, Backdoor 16.809.
- **Kết quả B01 (Q3, Q8):**
  - Kịch bản A (bỏ 5 cột cơ bản `Label`, `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`) và khử trùng lặp: còn **2.477.944 dòng** (bỏ 14.462.552 dòng = 85,37%). Tập train 60% chỉ còn **1.486.767 dòng**.
  - Kịch bản B (bỏ thêm `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL`) và khử trùng lặp: còn **1.048.496 dòng** (bỏ 93,81%). Tập train 60% chỉ còn **629.097 dòng**.
  - Đo RAM thực tế sau khi bỏ 5 cột và ép kiểu như `src/data.py` (Q8): **128,0 B/dòng** (giảm từ 325,9 B/dòng). Đỉnh `prepare` (~2,5×) ≈ **5,05 GB**; toàn bảng sau khử trùng ≈ **302,5 MB**; tập train không lấy mẫu (~1,49 triệu dòng × 39 đặc trưng) chỉ tốn **181,5 MB** (downcast) / **221,2 MB** (`float32`) / **442,4 MB** (`float64`).

**Đề xuất chốt sau B01 (ưu tiên):** **không lấy mẫu (`train_sampling: null`)**. Tập train chỉ còn 1,49 triệu dòng (Kịch bản A) hoặc 0,63 triệu dòng (Kịch bản B) và tốn dưới 450 MB RAM ở `float64`, nên lấy mẫu xuống 1 triệu không tiết kiệm đáng kể. Dự phòng: nếu một lần fit RF trên toàn bộ train lâu hơn 15 phút thì quay lại phương án lấy mẫu dưới đây.

**Phương án dự phòng:**
- **Chỉ lấy mẫu tập train**; val và test giữ nguyên.
- Train lấy mẫu phân tầng theo tỷ lệ, tổng khoảng 1.000.000 dòng.
- Lớp nào có dưới 50.000 dòng trong train thì giữ toàn bộ.
- Trong `protocol.yaml`: `train_sampling: {max_rows: 1000000, keep_all_below: 50000}`.

**Phương án đã loại (đề xuất):** lấy mẫu toàn bộ dữ liệu trước (ví dụ 10%) rồi mới chia. Test chỉ còn khoảng 70 dòng Ransomware (và sau khử trùng lặp chỉ còn ~11 dòng Ransomware, ~3 dòng Backdoor), recall lớp hiếm sẽ dao động rất mạnh.

**Lý do:**
- Macro-F1 bị lớp hiếm chi phối. Giữ nguyên val/test đảm bảo giữ tối đa mẫu lớp hiếm và đúng phân bố sau khử trùng lặp.
- Không lấy mẫu train giúp tận dụng hết 1,49 triệu dòng với chi phí RAM hoàn toàn nhỏ.

---

## D10 — Cách chia tập và khử trùng lặp (quyết định #2)
**Trạng thái:** Đã chốt · 2026-12-03 (TV1 duyệt; phần đầu chốt 2026-11-24, bổ sung bằng chứng B01 ngày 2026-11-26)

**Đã chốt:**
- **Có** khử trùng lặp, làm sau khi bỏ cột và trước khi chia (`deduplicate: true`).
- Chia ngẫu nhiên, phân tầng theo nhãn đa lớp (`split.method: stratified_random`): chia từng lớp theo tỷ lệ rồi gộp lại, nên train/val/test giữ đúng tỷ lệ lớp của dữ liệu **sau khử trùng lặp**.
- Seed chia: `split.seed: 42`, khác dải seed mô hình 0–4 để khỏi nhầm.

**Bằng chứng từ B01 (Q1, Q3, Q7):**
- Không có cột thời gian (`DATE`/`TIME`/`TIMESTAMP` hay tên liên quan) → xác nhận không chia theo thời gian được.
- Thứ tự dòng có tính gom cụm rõ rệt theo đợt thu thập (tỷ lệ đổi nhãn giữa 2 dòng liên tiếp = **0,0882** so với kỳ vọng ngẫu nhiên **0,7772**; phần 7/10 có tới 90% `xss`) → tuyệt đối không dùng `head()` hay chia theo khối dòng.
- Trùng hoàn toàn mọi cột: **0 dòng**; sau bỏ 5 cột cơ bản (Kịch bản A), trùng **85,37%** (đặc biệt `scanning` -99,28%, `backdoor` -99,18%, `ransomware` -83,68%). Số dòng các lớp hiếm **sau khử trùng lặp** dưới tỷ lệ **60/20/20**:
  - Kịch bản A: `backdoor` tổng **137** (train 82 / val **27** / test **28**), `ransomware` tổng **559** (train 335 / val **112** / test **112**), `mitm` tổng **7.646** (val 1.529 / test 1.529), `scanning` tổng **27.188** (val 5.438 / test 5.437).
  - Kịch bản B (bỏ thêm `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL`): `backdoor` còn **122** (val **24** / test **25**), `ransomware` **559** (val 112 / test 112), `mitm` **3.590** (val 718 / test 718), `dos` giảm mạnh từ 278.171 xuống **7.833**.

**Đã chốt thêm (2026-12-03):** tỷ lệ chia **`60/20/20`** (`{train: 0.6, val: 0.2, test: 0.2}`), vì sau khử trùng lặp `backdoor` chỉ còn 137 dòng và `ransomware` còn 559 dòng; nếu dùng 70/10/20 thì val chỉ còn ~14 dòng `backdoor` và ~56 dòng `ransomware`, quá ít để tinh chỉnh và chọn k ổn định.

**Phương án đã loại:**
- Chia theo thời gian: vì không có cột thời gian.
- Tỷ lệ 70/10/20: val chỉ còn ~14 dòng Backdoor và ~56 dòng Ransomware sau khử trùng lặp.
- Không khử trùng lặp.

**Lý do:**
- Val cần đủ mẫu lớp hiếm để tinh chỉnh và chọn k ổn định; train của các lớp lớn vốn dư.
- Không khử trùng lặp thì 85,37% dòng trùng đặc trưng sẽ nằm ở cả train lẫn test, làm điểm số cao giả tạo.

---

## D11 — Các cột loại bỏ vì nghi rò rỉ (quyết định #3)
**Trạng thái:** Đã chốt một phần · TV1 duyệt 5 cột ngày 2026-12-03. Kết quả B03 ngày 2026-12-04 chờ TV2 đọc lại và nhóm duyệt đề xuất.

**Bằng chứng từ B01 (Q1, Q4, Q6) trên 16.940.496 dòng (`H(Attack) = 2,4445 bit`):**

| Cột | Số giá trị | Purity (tra 1 cột) | % dòng chỉ 1 lớp | `H(Y\|X)` | Theil's U | Ghi chú đáng chú ý |
|---|---:|---:|---:|---:|---:|---|
| `Label` | 2 | — | — | — | — | **0 dòng lệch** `Label = 0 ⇔ Attack = Benign` (bắt buộc bỏ) |
| `L4_DST_PORT` | 65.536 | 67,80% | 4,41% | 1,1084 | 0,5466 | Cao nhất trong 7 cột; port 21 → 90,99% `password`, port 9197 → 99,91% `Benign` |
| `IPV4_DST_ADDR` | 6.868 | 60,52% | 0,96% | 1,2968 | 0,4695 | `192.168.1.184` → 89,86% `ddos` |
| `IPV4_SRC_ADDR` | 23.079 | 57,90% | 1,73% | 1,5236 | 0,3767 | `192.168.1.39` → 94,85% `xss`; `192.168.1.35` → 82,19% `xss` |
| `L4_SRC_PORT` | 65.536 | 57,44% | 0,56% | 1,5990 | 0,3459 | Port nguồn 443 → 100,00% `Benign` (340k dòng); 80 → 99,98% `Benign` |
| `MIN_TTL` | 142 | 43,70% | 0,40% | 1,9237 | 0,2131 | `TTL=71` (52k dòng) & `TTL=234` (50,7k dòng) gần như **100% `dos`** |
| `MAX_TTL` | 109 | 43,70% | 0,40% | 1,9238 | 0,2130 | Tương tự `MIN_TTL` (`71` và `234` đều **100% `dos`**) |
| `DNS_QUERY_ID` | 65.536 | 40,93% | 0,00% | 2,1735 | 0,1109 | 85,8% dòng bằng 0; một số mã lặp lớn (53421 → 99,88% `Benign`) |

- Khi chỉ bỏ 5 cột cơ bản (Kịch bản A): **0 dòng trùng đặc trưng khác nhãn**. Khi bỏ thêm `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` (Kịch bản B): phát sinh **5.291 nhóm (20.603 dòng sau khử trùng)** trùng đặc trưng nhưng khác nhãn (chủ yếu giữa `Benign`, `dos`, `injection`, `xss`) và `dos` giảm từ 278.171 xuống 7.833 dòng. Điều này cho thấy các cột nghi ngờ này (đặc biệt TTL) thực sự phân tách nhiều flow có hành vi NetFlow giống hệt nhau.

**Đã chốt:**
- **Chắc chắn bỏ (5 cột):** `Label`, `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`.
- **Chờ nhóm duyệt đề xuất sau B03.** Ba cột đang xét là `DNS_QUERY_ID`, `MIN_TTL` và `MAX_TTL`.

**Lý do:**
- IP và port là định danh máy hoặc phiên trong testbed, có Theil's U rất cao (0,35–0,55). Bài báo gốc cũng bỏ 4 cột này "to avoid learning bias towards attacking and victim end nodes".
- `DNS_QUERY_ID` là mã giao dịch ngẫu nhiên.
- TTL có dấu hiệu "dấu vân tay" máy/công cụ tấn công (nhất là lớp `dos`), cần đối chiếu định lượng với B03 trước khi chốt.

### Bằng chứng B03 ngày 2026-12-04

Sáu cấu hình chạy qua `src.experiment` từ commit `95e662a` với seed 0–4, dùng cùng dữ liệu và split B02 đã kiểm tra SHA-256. Train có 1.486.766 dòng, val có 495.589 dòng. Các lượt bỏ cột dùng danh sách đặc trưng trong `configs/b03/` trên đúng các dòng train/val của lượt gốc. Mọi lượt đều chấm trên val. [Run ID và diễn giải](experiment_log.md)

| Cấu hình | Số đặc trưng | Macro-F1 val (mean ± std) | Recall `dos` |
|---|---:|---:|---:|
| Độ sâu 1, đủ cột | 39 | 0,1203 ± 0,0000 | 0,00% |
| Độ sâu 2, đủ cột | 39 | 0,1951 ± 0,0000 | 0,00% |
| Độ sâu 3, đủ cột | 39 | 0,2820 ± 0,0000 | 57,73% |
| Độ sâu 3, bỏ `DNS_QUERY_ID` | 38 | 0,2820 ± 0,0000 | 57,73% |
| Độ sâu 3, bỏ `MIN_TTL` và `MAX_TTL` | 37 | 0,2820 ± 0,0000 | 57,73% |
| Độ sâu 3, bỏ cả ba cột | 36 | 0,2820 ± 0,0000 | 57,73% |

- Dòng tham chiếu lớp đa số đạt macro-F1 0,0556. Cây sâu 3 dự đoán bốn lớp gồm `Benign`, `xss`, `ddos` và `dos`. Cây sâu tối đa 3 chỉ có tối đa 8 lá và dự đoán tối đa 8 nhãn, nên macro-F1 trên 10 lớp có trần 0,80.
- Nút đầu dùng `SRC_TO_DST_SECOND_BYTES` trên thang `log1p` với ngưỡng 4,241301. Các nút còn lại dùng tốc độ byte, độ dài gói, cửa sổ TCP, throughput và số gói theo khoảng kích thước. Ba lượt bỏ cột có cùng biến chia, ngưỡng, cấu trúc, phân bố nhãn ở các lá và confusion matrix như lượt đủ 39 cột ở từng seed. Luật chi tiết nằm trong `seed_<n>/tree_rules.txt` của mỗi run.
- Kiểm tra trực tiếp trên val cho thấy 258/260 dòng có `MIN_TTL` hoặc `MAX_TTL` bằng 71 hoặc 234 thuộc `dos`. Các dòng này chỉ chiếm 258/55.634 mẫu `dos` (0,46%). Đây là dấu hiệu tập trung vào một nhóm nhỏ trong split hiện tại. Giá trị `DNS_QUERY_ID=53421` cũng gắn với `Benign` ở 3.095/3.097 dòng val, phù hợp với dấu hiệu B01.

**Đề xuất để nhóm duyệt.** Bỏ `DNS_QUERY_ID` vì đây là mã giao dịch và cây B03 giữ nguyên kết quả khi bỏ cột. Tạm giữ `MIN_TTL` và `MAX_TTL` vì B03 chưa thấy cây nông dựa vào chúng. Hai dấu hiệu trên xuất phát từ cùng testbed và split ngẫu nhiên, nên cần bằng chứng từ một đợt thu thập độc lập nếu muốn kết luận về khả năng tổng quát hóa. Nếu nhóm duyệt bỏ cột, cập nhật `drop_columns` rồi chạy lại B02 và B03. So sánh trên cùng split ở đây đo tác động của việc bỏ đặc trưng. Lần `prepare` mới có thể thay đổi cả số dòng sau khử trùng lặp và thành phần các tập. [Điều kiện Cổng 1](progress.md#cổng-1--khóa-giao-thức)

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
**Trạng thái:** Đã chốt · 2026-12-03 (TV1 duyệt; mục dòng trùng khác nhãn: Kịch bản B chỉ áp dụng nếu D11 bỏ thêm 3 cột)

| Câu hỏi | Đề xuất |
|---|---|
| Ở Cổng 3, có gộp train + val để train lại trước khi chạy test không? | **Đã chốt: không gộp.** Mô hình cuối vẫn train trên train, chấm trên test (đúng như `--test` đang làm). Lý do: LightGBM và MLP cần val để dừng sớm; val không được lấy mẫu nên gộp vào sẽ thêm khoảng 3 triệu dòng, phá cách lấy mẫu của D09; không phải sửa code |
| Xử lý thế nào với các dòng trùng đặc trưng nhưng khác nhãn? | **Bằng chứng B01 (Q4):** Kịch bản A (bỏ 5 cột cơ bản) có **0 dòng xung đột** (không cần xử lý thêm). Kịch bản B (bỏ thêm `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL`) có **5.291 nhóm / 20.603 dòng sau khử trùng** xung đột (1,97% bảng sau dedup, chủ yếu giữa `Benign`, `dos`, `injection`, `xss`). Nếu Cổng 1 chốt Kịch bản B, đề xuất giữ nguyên như `src/data.py` đang làm (khử trùng lặp theo `(đặc trưng, nhãn)` và ghi nhận tỷ lệ xung đột ~2% trong báo cáo như nhiễu Bayes tự nhiên khi không dùng IP/port/TTL) hoặc bỏ nhóm xung đột; cần nhóm duyệt ở Cổng 1 |
| Xử lý thế nào với giá trị cực lớn (tới khoảng 10³⁰⁴) ở `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES`? | Với LR và MLP, giữ quy tắc đã chốt ngày 2026-11-24. Dùng `log1p`, cắt ở phân vị 99,9 tính trên train rồi chuẩn hóa. B03 xác nhận cả hai cột có giá trị vượt miền `float32` trong train và val. Cây scikit-learn chuyển đầu vào sang kiểu này nên pipeline B03 áp dụng `log1p` cho hai cột trước khi fit và predict. Parquet B02 giữ nguyên. [DecisionTreeClassifier](https://scikit-learn.org/1.9/modules/generated/sklearn.tree.DecisionTreeClassifier.html#sklearn.tree.DecisionTreeClassifier.fit) |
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

---

## Tổng hợp bằng chứng EDA (B01 — TV2, 2026-11-26)

Chạy `python -m src.eda --memory-limit 1GB` trên `data/raw/NF-ToN-IoT-v2.csv` (16.940.496 dòng × 45 cột, SHA-256 khớp `7751fb95...20081`; không có NULL/NaN/Inf/âm/cột hằng hay gần hằng; xác nhận `*_SECOND_BYTES` tối đa `8,912e304` và `1,872e257`).

| Quyết định | Bằng chứng từ EDA (B01) | Đề xuất chốt |
|---|---|---|
| `target`, `class_names` | 43 đặc trưng + 2 nhãn (`Label`, `Attack`); 10 lớp khớp bài báo (+0 chênh lệch); `Label=0 ⇔ Attack='Benign'` (0 dòng lệch) | Giữ nguyên `target: Attack`, `class_names` giảm dần theo số dòng gốc |
| #1 Kích thước mẫu (D09) | Sau bỏ 5 cột cơ bản + dedup còn **2.477.944 dòng** (train 60% ≈ 1,49M dòng, chỉ tốn 181,5 MB downcast / 442,4 MB `float64`; đỉnh `prepare` ≈ 5,05 GB). Nếu bỏ thêm 3 cột nghi ngờ còn 1.048.496 dòng (train ≈ 0,63M) | `train_sampling: null` (dự phòng quay lại 1M nếu RF fit > 15 phút) |
| #2 Chia tập, khử trùng lặp (D10) | Không có cột thời gian; thứ tự dòng gom cụm mạnh (tỷ lệ đổi nhãn 0,0882 vs ngẫu nhiên 0,7772). Bỏ 5 cột cơ bản + dedup loại 85,37%; lớp hiếm còn `backdoor` 137 (val 27 / test 28), `ransomware` 559 (val 112 / test 112), `mitm` 7.646 | Giữ `deduplicate: true`, `stratified_random` (`seed: 42`), chốt tỷ lệ `60/20/20` |
| #3 Cột loại bỏ (D11) | 4 cột IP/port có Theil's U 0,35–0,55 (`L4_DST_PORT` 0,55, `IPV4_DST_ADDR` 0,47, `IPV4_SRC_ADDR` 0,38, `L4_SRC_PORT` 0,35). `MIN_TTL`/`MAX_TTL` có Theil's U 0,21 nhưng giá trị 71 & 234 (102k dòng) là 100% `dos`; `DNS_QUERY_ID` Theil's U 0,11 (mã ngẫu nhiên) | Bỏ chắc chắn 5 cột (`Label`, IP/port); chạy B02/B03 để chốt `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` tại Cổng 1 |
| D13 Dòng trùng khác nhãn | Kịch bản A (bỏ 5 cột): **0 nhóm / 0 dòng** xung đột. Kịch bản B (bỏ thêm 3 cột nghi ngờ): **5.291 nhóm / 20.603 dòng sau dedup** (1,97%, chủ yếu `Benign/dos/injection/xss`) | Kịch bản A không cần xử lý; nếu chốt Kịch bản B thì quyết định giữ (ghi nhận nhiễu Bayes) hay loại ở Cổng 1 |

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
| D11 | Các cột loại bỏ vì nghi rò rỉ (#3) | Đã chốt |
| D12 | Số seed và ngân sách tinh chỉnh (#4) | Đã chốt |
| D13 | Các câu hỏi giao thức nhỏ còn mở | Đã chốt (mục `*_SECOND_BYTES` thay thế bởi D15; mục dòng trùng khác nhãn chốt ở D15) |
| D14 | Phạm vi MLP | Đã chốt |
| D15 | Sửa dữ liệu lỗi của nProbe trong `prepare`, bỏ cột rác và cột trùng | Đã chốt |
| D16 | Chọn top-k đặc trưng từ TreeSHAP (B10) | Đã chốt |
| D17 | Trọng số lớp (B09): giữ không trọng số | Đã chốt |
| D18 | Hoãn B12–B13, làm B14 cùng B15 và danh sách cấu hình cuối cho Cổng 3 | Đã chốt |
| D19 | Cross-validation 5 phần cho RF và LightGBM (B16), làm sau khi xem test | Đã chốt |
| D20 | Scalability và robustness (B17, B18), làm sau khi xem test | Đã chốt |

---

## D01 — Bộ mô hình so sánh
**Trạng thái:** Đã chốt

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
**Trạng thái:** Đã chốt

**Bối cảnh:** Có nhiều mô hình phổ biến cho phát hiện xâm nhập (NIDS), nhưng thời gian của nhóm có hạn.

**Lựa chọn:** không đưa XGBoost, CatBoost, CNN, LSTM vào đồ án.

**Lý do:**
- XGBoost và CatBoost cùng họ GBDT với LightGBM: không thêm thông tin cho câu hỏi nghiên cứu mà tốn thời gian tinh chỉnh.
- CNN và LSTM: mỗi dòng là một flow dạng bảng độc lập, không có cột thời gian để dựng chuỗi. Thêm vào dễ làm phạm vi deep learning phình ra (rủi ro R2 trong [`risks.md`](risks.md)).

**Bổ sung 2026-12-23, KNN, SVM và Naive Bayes** (khớp báo cáo mục 4.6). Đây là lập luận, nhóm chưa chạy thử:
- KNN: phải so mỗi flow mới với 622.857 dòng train, quá chậm cho giám sát; khoảng cách khó định nghĩa khi các cột có thang đo và ý nghĩa khác nhau.
- SVM: kernel phi tuyến có chi phí train tăng nhanh hơn tuyến tính theo số dòng; SVM tuyến tính có vai trò gần giống logistic regression.
- Naive Bayes: giả định các đặc trưng độc lập khi biết lớp, sai rõ ở đây (`TCP_FLAGS` suy ra được từ cờ TCP của hai chiều).

---

## D03 — Công cụ theo dõi thí nghiệm: thư mục `runs/` tự viết, không dùng MLflow
**Trạng thái:** Đã chốt

**Bối cảnh:** Mỗi run cần lưu config, commit, checksum, phiên bản thư viện, kết quả và trọng số.

**Lựa chọn:** `run_experiment()` ghi tất cả vào `runs/<model>/<YYYYMMDD-HHMM>_<model>_<commit>/`. Bảng so sánh giữa các run do một script nhỏ tổng hợp (backlog B14).

**Phương án đã loại:** chạy thêm MLflow trên máy cá nhân.

**Lý do:** `runs/` đã đủ. MLflow tạo nguồn dữ liệu thứ hai mà nhóm phải giữ khớp, và kéo theo một thư viện nặng.

---

## D04 — Ngôn ngữ của docs và code
**Trạng thái:** Đã chốt

**Lựa chọn:** docs, comment, docstring và thông báo lỗi bằng **tiếng Việt**. Tên biến, hàm, file và khóa config bằng **tiếng Anh**.

**Phương án đã loại:** docs tiếng Việt nhưng comment tiếng Anh; hoặc toàn bộ tiếng Anh.

**Lý do:** Báo cáo nộp bằng tiếng Việt, và mọi thành viên cần đọc hiểu phần của người khác (rủi ro R5 trong [`risks.md`](risks.md)). Tên tiếng Anh theo quy ước Python và khớp API thư viện.

---

## D05 — Python 3.12 và phiên bản thư viện
**Trạng thái:** Đã chốt

**Lựa chọn:** Python 3.12. Thư viện khóa phiên bản bằng `==` trong `requirements.txt` (tra trên PyPI khi dựng khung dự án).

**Phương án đã loại:**
- Python 3.15: `pyyaml 6.0.3` chưa có wheel cho bản này.
- Python 3.14: máy thành viên dễ chưa cài.
- Python 3.11: `numpy 2.5` và `shap 0.54` yêu cầu Python ≥ 3.12.

**Lý do:** Mọi thư viện đều có wheel cp312, kể cả macOS arm64.

---

## D06 — MLP viết bằng PyTorch
**Trạng thái:** Đã chốt

**Phương án đã loại:** `scikit-learn MLPClassifier`: không có dropout hay batchnorm, chỉ chạy CPU, ít chỗ kiểm soát.

**Lý do:**
- Dùng được loss có trọng số theo lớp, quan trọng vì Ransomware chỉ chiếm 0,02% dữ liệu.
- Tự kiểm soát early stopping, batch và dropout.
- Chạy được MPS trên Mac.
- Cổng 2 có chỗ để quyết định mở rộng hay không.

---

## D07 — Quy trình git
**Trạng thái:** Đã chốt

**Lựa chọn:**
- Không sửa trực tiếp trên `main`.
- Mỗi việc làm trên một nhánh riêng, xong mới merge vào `main`.
- Commit theo dạng `<type>: <mô tả>`, với type là feat / fix / refactor / docs / test / chore / perf / ci.

**Lý do:** Giữ `main` luôn chạy được. Commit hash trong `runs/` chỉ có ý nghĩa khi trỏ tới code nhóm đã chấp nhận.

---

## D08 — Cấu trúc dự án và cách tổ chức run
**Trạng thái:** Đã chốt (duyệt cùng kế hoạch dựng khung)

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
**Trạng thái:** Đã chốt (TV1 duyệt, dựa trên bằng chứng B01)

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
**Trạng thái:** Đã chốt (TV1 duyệt; phần đầu chốt khi dựng khung dự án, bổ sung bằng chứng B01)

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

**Đã chốt thêm (sau B01):** tỷ lệ chia **`60/20/20`** (`{train: 0.6, val: 0.2, test: 0.2}`), vì sau khử trùng lặp `backdoor` chỉ còn 137 dòng và `ransomware` còn 559 dòng; nếu dùng 70/10/20 thì val chỉ còn ~14 dòng `backdoor` và ~56 dòng `ransomware`, quá ít để tinh chỉnh và chọn k ổn định.

**Phương án đã loại:**
- Chia theo thời gian: vì không có cột thời gian.
- Tỷ lệ 70/10/20: val chỉ còn ~14 dòng Backdoor và ~56 dòng Ransomware sau khử trùng lặp.
- Không khử trùng lặp.

**Lý do:**
- Val cần đủ mẫu lớp hiếm để tinh chỉnh và chọn k ổn định; train của các lớp lớn vốn dư.
- Không khử trùng lặp thì 85,37% dòng trùng đặc trưng sẽ nằm ở cả train lẫn test, làm điểm số cao giả tạo.

---

## D11 — Các cột loại bỏ vì nghi rò rỉ (quyết định #3)
**Trạng thái:** Đã chốt (TV1 duyệt 5 cột sau B01; 3 cột nghi ngờ sau B03)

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
- **Đã chốt thêm (sau B03, TV1 duyệt):** bỏ `DNS_QUERY_ID`; **giữ** `MIN_TTL`, `MAX_TTL` và kiểm tra lại đóng góp của chúng ở TreeSHAP (B10). Theo đề xuất B03 (nhánh `feat/b03-leakage-check`): cây sâu 3 giữ nguyên luật và điểm khi bỏ từng cột; `DNS_QUERY_ID` là mã giao dịch, giữ lại thì khoảng 1,42 triệu dòng chỉ khác mã này không được gộp khi khử trùng lặp (`dos` từ 7.829 thành khoảng 278 nghìn dòng). Các cột bỏ vì lỗi dữ liệu: D15.
- *(Trước khi chốt 3 cột nghi ngờ)* **Còn chờ phép thử B03 (cây quyết định độ sâu ≤ 3) để chốt 3 cột nghi ngờ:** `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL`. Đề xuất chạy B02 tạm với 5 cột cơ bản để B03 kiểm tra xem luật cây nông có bám vào `MIN_TTL`/`MAX_TTL`/`DNS_QUERY_ID` tạo rò rỉ hay không (đặc biệt lưu ý `DNS_QUERY_ID` là mã giao dịch ngẫu nhiên không có ý nghĩa hành vi, còn `MIN_TTL`/`MAX_TTL` có giá trị 71 và 234 chỉ xuất hiện ở `dos`).

**Lý do:**
- IP và port là định danh máy hoặc phiên trong testbed, có Theil's U rất cao (0,35–0,55). Bài báo gốc cũng bỏ 4 cột này "to avoid learning bias towards attacking and victim end nodes".
- `DNS_QUERY_ID` là mã giao dịch ngẫu nhiên.
- TTL có dấu hiệu "dấu vân tay" máy/công cụ tấn công (nhất là lớp `dos`), cần đối chiếu định lượng với B03 trước khi chốt.

### Bằng chứng B03 lần 1 (B02 cũ, đã thay thế bởi lần 2 bên dưới)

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

### Bằng chứng B03 lần 2 (chạy lại trên B02 mới)

Chạy lại vì B02 đã chạy lại theo D11 và D15 (bỏ 11 cột, sửa lỗi nProbe): 33 đặc trưng, train 622.857 dòng, val 207.619 dòng; checksum `dataset.parquet`/`split.parquet` khớp `protocol.yaml`. Đã kiểm tra lại file tải từ Drive: không có giá trị thiếu, nhỏ nhất 0, lớn nhất 7,96×10¹⁰ (dưới ngưỡng `float32`, nên cây không cần `log1p` như lần 1), tổng `dup_count` = 16.940.496, số dòng mỗi lớp mỗi tập khớp `prepare_summary.json`, mọi bất biến sau sửa của D15 đều đúng. Mọi lượt chạy từ commit `1f71087`, seed 0–4, chấm trên val. `DNS_QUERY_ID` đã bỏ ở `prepare` nên không còn lượt "bỏ DNS". [Run ID và diễn giải](experiment_log.md)

| Cấu hình (`configs/b03/`, `configs/dtree.yaml`) | Số đặc trưng | Macro-F1 val | Lớp được dự đoán |
|---|---:|---:|---|
| Độ sâu 1 | 33 | 0,1235 ± 0,0000 | `Benign`, `ddos` |
| Độ sâu 2 | 33 | 0,2072 ± 0,0000 | thêm `xss` |
| Độ sâu 3 | 33 | 0,2989 ± 0,0000 | thêm `password`, `injection` |
| Độ sâu 3, bỏ `MIN_TTL`, `MAX_TTL` | 31 | 0,2989 ± 0,0000 | giống hệt độ sâu 3 |
| Độ sâu 3, `class_weight: balanced` | 33 | 0,2138 ± 0,0000 | 7 lớp, gồm `dos`, `backdoor`, `mitm`, `ransomware` |
| Độ sâu 3, `balanced`, bỏ TTL | 31 | 0,2137 ± 0,0000 | 7 lớp |

Recall / precision trên val của hai lượt cân bằng (giống nhau ở 5 seed):

| Lớp | `balanced` | `balanced`, bỏ TTL |
|---|---:|---:|
| `password` | 98,9% / 22,5% | 98,8% / 22,3% |
| `dos` | 71,8% / 8,8% (1.125/12.748 dòng đoán) | 71,8% / 8,8% |
| `backdoor` | 68,0% / 0,42% (17/4.079) | 56,0% / 0,49% (14/2.855) |
| `mitm` | 62,5% / 40,1% | 62,5% / 40,1% |
| `ransomware` | 2,7% / 0,43% | 2,7% / 0,43% |

Recall lớp hiếm tăng chỉ vì cây gom rộng (precision rất thấp), không phải vì có ngưỡng tách sạch lớp hiếm — thêm một lý do để không coi đây là rò rỉ.

Dòng tham chiếu lớp đa số: 0,0421. Độ lệch chuẩn bằng 0 vì cây xét mọi cột ở mỗi nút; seed chỉ đổi thứ tự xét cột, nên chỉ ảnh hưởng khi hai cách chia hòa điểm. Ở đây luật cây giống hệt ở cả 5 seed.

**Kết luận về rò rỉ:**
- **Không thấy rò rỉ nhãn.** Cây sâu 3 đạt 0,30, xa trần 0,80 (8 lá, 10 lớp). Nút gốc là `TCP_WIN_MAX_IN`, các nút sau dùng cờ TCP, kích thước gói, histogram gói và throughput, đều là hành vi flow. Chẩn đoán từng cột riêng lẻ (`python -m src.leakage`, run `20261217-2136_leakage_1f71087`): cột mạnh nhất chỉ đạt macro-F1 val 0,29 (`TCP_WIN_MAX_OUT`), Theil's U trên train tối đa 0,57 (`OUT_BYTES`, cột liên tục nhiều giá trị nên U bị thổi phồng).
- **Cây sâu 3 không dùng TTL**: bỏ TTL không đổi luật, ngưỡng hay điểm. Đúng như đề xuất ở lần 1 và D11 đã chốt.
- **Dấu vân tay của máy/công cụ tấn công (theo dõi ở B10):**
  - Sau khử trùng lặp `dos` chỉ còn 4.697 dòng train, nên TTL 71/234 giờ phủ **17,8%** `dos` train (17,3% val), so với 0,46% ở lần 1. Đúng 836 dòng này cũng có `TCP_WIN_MAX_IN` = 74 hoặc 1641 (100% `dos`). Nghĩa là bỏ TTL **không** xóa được dấu vân tay này: cửa sổ TCP mang cùng thông tin.
  - `backdoor`: 48/73 dòng train có `MIN_TTL = 128` (máy Windows). Cây cân bằng dùng `MIN_TTL > 126` để gom `backdoor`; bỏ TTL thì recall `backdoor` từ 68% xuống 56% (17 → 14 trên 25 dòng val, cỡ nhiễu với 25 dòng).
- **Dấu vết lỗi nProbe còn lại (D15):** trên train, `mitm` lệch quy tắc "`DURATION_IN = 0` thì throughput = `IN_BYTES` × 8000" ở **41,0%** dòng, các lớp khác ≤ 8,7%. Mô hình mạnh có thể học dấu vết này để nhận ra `mitm`. `password` chỉ còn 1,9% dòng train nằm đúng cận dưới `IN_BYTES` sau khử trùng lặp, nên dấu vết của phép sửa `in_bytes_lower_bound` nhỏ.
  - **Đọc đúng chỉ số `in_bytes_at_lower_bound` của `src.leakage`:** tỷ lệ cao ở `dos` 94,8%, `mitm` 89,2%, `Benign` 49,1% **không** phải dấu vết sửa dữ liệu. Phép sửa D15 chỉ đổi dòng `password`, `Benign`, `scanning` (64.954 / 1.584 / 114 dòng gốc), không đổi dòng `dos` hay `mitm`. Vì mọi gói ≥ `SHORTEST_FLOW_PKT` (luôn ≥ 20 trong dữ liệu), `IN_BYTES = IN_PKTS × SHORTEST_FLOW_PKT` nghĩa là mọi gói chiều vào đúng bằng gói ngắn nhất của flow, một đặc tính tự nhiên: ở `dos`, 98,6% số dòng này là flow 1 gói chiều vào hoặc mọi gói cùng kích thước; ở `Benign` 85,9%; ở `mitm` 35,7%, phần còn lại là flow có gói chiều vào cùng cỡ nhỏ nhất và gói chiều ra dài hơn. Chỉ số này chỉ là cận trên của số dòng bị sửa, không dùng để so giữa các lớp.

**Đề xuất (không đổi giao thức):** giữ `drop_columns` như D11/D15 đã chốt; B03 không cho lý do để mở lại Cổng 1. Ở B10 ghi rõ thứ hạng SHAP của `MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT`; nếu chúng đứng đầu thì chạy thêm một lượt LightGBM không có bốn cột này để báo cáo mức phụ thuộc vào dấu vân tay. Ở B13 xem `mitm` có bị nhận ra qua dấu vết throughput không.

**Cập nhật sau B10:** xem [D16](#d16--chọn-top-k-đặc-trưng-từ-treeshap-b10) về thứ hạng TreeSHAP của bốn cột trên (`TCP_WIN_MAX_OUT` hạng 2, `TCP_WIN_MAX_IN` hạng 3, `MIN_TTL` hạng 21, `MAX_TTL` hạng 27) và lượt đối chứng bỏ cả bốn cột (val macro-F1 0,7787 ± 0,0026, giảm 0,0092).

**Cập nhật sau B13 (sau khi xem test, chỉ dùng val):** LightGBM gần như không cần dấu vết throughput để nhận ra `mitm`. Khôi phục quy tắc ở các dòng `mitm` bị lệch, recall chỉ giảm từ 99,9% xuống 97,9% (sửa throughput) hoặc 92,1% (sửa `IN_BYTES`). Chi tiết: [`progress.md`](progress.md#b13--phân-tích-lỗi-trên-val).

---

## D12 — Số seed và ngân sách tinh chỉnh (quyết định #4)
**Trạng thái:** Đã chốt

**Lựa chọn:**
- **5 seed (0–4)** cho **mọi run** (theo D08, mỗi run chạy đủ các seed), không riêng cấu hình cuối. Cách chia tập cố định nên seed chỉ đổi phần ngẫu nhiên của mô hình.
- Tinh chỉnh (`tuning_budget` trong `protocol.yaml`):
  - RF, LightGBM, MLP: random search **20 lần thử**, tối ưu macro-F1 trên val, seed 0. Không gian tìm kiếm của MLP: D14.
  - Logistic regression: lưới C ∈ {0,01; 0,1; 1; 10; 100}.
  - Cây quyết định: độ sâu ∈ {1, 2, 3}.

- Công cụ tinh chỉnh: `python -m src.tune <mô hình>` (B04). Lưới nằm trong `tuning_budget`; không gian random search nằm ở trường `search_space` của config mô hình.
- **Không gian random search của RF (B06). Đã chốt (TV1 duyệt):**

  | Tham số | Giá trị | Lý do |
  |---|---|---|
  | `n_estimators` | 100, 200, 300 | Quá 300 cây macro-F1 thường không tăng thêm, chỉ tốn thời gian và RAM |
  | `max_depth` | 16, 24, 32, không giới hạn | Giới hạn độ sâu để kiểm soát RAM và kích thước `model.joblib`; vẫn giữ lựa chọn mặc định của sklearn |
  | `min_samples_leaf` | 1, 2, 5, 10 | Chống học thuộc nhiễu (1,92% dòng trùng đặc trưng nhưng khác nhãn, D15) và thu nhỏ cây |
  | `max_features` | `sqrt`, 0,33, 0,5 | `sqrt` (≈ 6 trên 33 đặc trưng) là mặc định; 0,33 và 0,5 cho cây mạnh hơn, ít ngẫu nhiên hơn |

  Không tinh chỉnh `class_weight` (để mặc định, không trọng số), vì tác dụng của trọng số lớp là câu hỏi riêng của B09. `random_state` (= seed) và `n_jobs = -1` do `RandomForestModel` đặt.

**B11 (train lại với top-k đặc trưng). Đã chốt (TV1):** dùng lại nguyên siêu tham số đã tìm với 33 đặc trưng (B05–B08), **không tinh chỉnh lại**. Câu hỏi của B11 là macro-F1 và thời gian train/infer đổi thế nào khi chỉ bỏ bớt đặc trưng; tinh chỉnh lại sẽ đổi thêm siêu tham số và tốn thêm ngân sách cho riêng bản top-k, nên so sánh không còn công bằng. Config ở `configs/b11/`.

**Không gian random search của LightGBM (B07). Đã chốt (TV2 duyệt):** nằm ở `configs/lgbm.yaml`. B07 đã chạy với không gian này (run tinh chỉnh ghi trong experiment log). Nếu nhóm đổi khoảng hoặc tham số cố định thì phải chạy lại cả lượt tinh chỉnh và lượt 5 seed, rồi thay hai dòng B07 trong experiment log.

Cơ sở là kích thước dữ liệu: train có 622.857 dòng × 33 đặc trưng, 10 lớp, nhưng lớp hiếm rất nhỏ (`backdoor` 73 dòng, `ransomware` 335, `mitm` 2.080, `dos` 4.697). Đo trên máy nhóm: một lần fit với `learning_rate` 0,1 mất khoảng 10–30 giây, nên 20 lần thử, kể cả với `learning_rate` nhỏ, vẫn nằm trong khoảng một giờ. Ngân sách 20 lần thử không bị giới hạn bởi thời gian, mà bởi số chiều: chỉ tinh chỉnh 6 tham số ảnh hưởng mạnh.

Tham số cố định, không tinh chỉnh:

| Tham số | Giá trị | Lý do |
|---|---|---|
| `n_estimators` | 3000 | Chỉ là trần. Dừng sớm chọn số vòng thật; `trials.jsonl` ghi `best_iteration` và `hit_n_estimators` để biết có lần thử nào chạm trần |
| `early_stopping_rounds` | 100 | Dừng sớm theo macro-F1 val (cùng chỉ số chọn mô hình, như MLP ở D14). Macro-F1 dao động theo vài dòng lớp hiếm, nên chờ 100 vòng thay vì 50 để không dừng quá sớm khi `learning_rate` nhỏ |
| `min_child_weight` | 1,0 | **Bằng chứng đo trên val, seed 0, `learning_rate` 0,1, `num_leaves` 31:** với mặc định 0,001, logloss trên chính tập **train** tăng từ 0,4 lên khoảng 8 sau 150 vòng (mô hình phân kỳ, không phải overfit), macro-F1 val tụt từ 0,65 về 0,47. Đặt 1,0 thì hết phân kỳ, macro-F1 val tốt nhất lên 0,785 (không cân bằng) và 0,768 (`balanced`). `reg_lambda` 1 hoặc `max_delta_step` 1 cho kết quả tương đương (0,783–0,786), nên đây là sửa ổn định số học, không phải chọn tham số theo val |
| `subsample_freq` | 1 | Để `subsample` có tác dụng (mặc định 0 là tắt) |

Không gian tìm kiếm:

| Tham số | Khoảng | Lý do |
|---|---|---|
| `learning_rate` | log-uniform 0,02–0,2 | Thang log. Dưới 0,02 cần quá nhiều vòng; trên 0,2 thì kém ổn định với dữ liệu này |
| `num_leaves` | số nguyên 15–255 | Độ phức tạp chính của LightGBM, bao quanh mặc định 31. Với 622.857 dòng, 255 lá vẫn còn trung bình khoảng 2.400 dòng mỗi lá, nên trần 255 không quá lớn. Để `max_depth = -1` để không có hai tham số độ phức tạp chồng nhau |
| `min_child_samples` | {5, 10, 20, 50, 100} | Quyết định việc tách lớp hiếm: 100 nghĩa là một lá không thể chỉ chứa `backdoor` (73 dòng train); 5 thì dễ học thuộc. Dùng danh sách để chắc chắn có thử các mức nhỏ |
| `subsample` | uniform 0,6–1,0 | Lấy mẫu dòng mỗi vòng, chống overfit |
| `colsample_bytree` | uniform 0,5–1,0 | Lấy mẫu cột mỗi cây. Không xuống dưới 0,5 vì chỉ có 33 cột |
| `reg_lambda` | log-uniform 0,01–10 | L2 trên giá trị lá. Không cần 0 vì `min_child_weight` đã giữ ổn định. Bỏ `reg_alpha` để bớt một chiều |

Không tinh chỉnh `max_bin` (mặc định 255 đủ cho 33 cột số) và `min_split_gain` (chồng chức năng với `min_child_samples` và `reg_lambda`).

**Không tinh chỉnh `class_weight`:** mô hình gốc B05–B08 không dùng trọng số lớp; trọng số lớp là câu hỏi riêng của B09, để so có và không có trên cùng một mô hình (giống `configs/rf.yaml` của B06 và D14 của MLP). Bản đầu của đề xuất này có `class_weight` ∈ {không, `balanced`}, nên một nửa trong 20 lần thử dành cho `balanced` và ngân sách không còn ngang với RF; đã bỏ và chạy lại B07. Mười lần thử `balanced` của bản đầu chỉ là tham khảo cho B09 (ghi chú ở B09 trong `backlog.md`), không phải kết quả B07.

**Lưu ý khi đọc kết quả:** val được dùng ba lần, để dừng sớm, để chọn bộ tham số và để báo cáo B07, nên macro-F1 val của B07 hơi lạc quan. Con số cuối cùng lấy từ test ở Cổng 3.

**Lý do:**
- Cùng ngân sách thì so sánh mới công bằng.
- 5 seed là mức tối thiểu để ước lượng độ lệch chuẩn.
- Chi phí sẽ ước lượng lại sau khi đo thời gian run đầu tiên.

---

## D13 — Các câu hỏi giao thức nhỏ còn mở
**Trạng thái:** Đã chốt (TV1 duyệt; mục dòng trùng khác nhãn chốt sau, 2026-12-22: giữ nguyên, xem D15)

| Câu hỏi | Đề xuất |
|---|---|
| Ở Cổng 3, có gộp train + val để train lại trước khi chạy test không? | **Đã chốt: không gộp.** Mô hình cuối vẫn train trên train, chấm trên test (đúng như `--test` đang làm). Lý do: LightGBM và MLP cần val để dừng sớm; val không được lấy mẫu nên gộp vào sẽ thêm khoảng 3 triệu dòng, phá cách lấy mẫu của D09; không phải sửa code. **Cập nhật 2026-12-23 (quyết định không đổi):** lý do "thêm khoảng 3 triệu dòng, phá cách lấy mẫu" đã cũ, vì sau khử trùng lặp val chỉ có 207.619 dòng và nhóm không lấy mẫu (D09). Lý do còn đúng: LightGBM và MLP cần val để dừng sớm; nếu chỉ gộp cho RF và LR thì bốn mô hình học trên lượng dữ liệu khác nhau, so sánh không công bằng |
| Xử lý thế nào với các dòng trùng đặc trưng nhưng khác nhãn? | **Bằng chứng B01 (Q4):** Kịch bản A (bỏ 5 cột cơ bản) có **0 dòng xung đột** (không cần xử lý thêm). Kịch bản B (bỏ thêm `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL`) có **5.291 nhóm / 20.603 dòng sau khử trùng** xung đột (1,97% bảng sau dedup, chủ yếu giữa `Benign`, `dos`, `injection`, `xss`). Nếu Cổng 1 chốt Kịch bản B, đề xuất giữ nguyên như `src/data.py` đang làm (khử trùng lặp theo `(đặc trưng, nhãn)` và ghi nhận tỷ lệ xung đột ~2% trong báo cáo như nhiễu Bayes tự nhiên khi không dùng IP/port/TTL) hoặc bỏ nhóm xung đột; cần nhóm duyệt ở Cổng 1. **Đã chốt (TV1, 2026-12-22): giữ nguyên**; với 33 đặc trưng hiện tại là 19.983 dòng (1,92%), ảnh hưởng theo lớp ở D15 |
| Xử lý thế nào với giá trị cực lớn (tới khoảng 10³⁰⁴) ở `SRC_TO_DST_SECOND_BYTES` và `DST_TO_SRC_SECOND_BYTES`? | **Thay thế bởi D15:** hai cột đã bỏ khỏi dữ liệu. *Nội dung cũ:* **Đã chốt:** chỉ với LR và MLP, trong `fit()`: biến đổi `log1p`, rồi cắt ở phân vị 99,9 tính trên train, sau đó mới chuẩn hóa. Mô hình cây không cần xử lý (cây chỉ dùng thứ tự giá trị). `prepare` không sửa dữ liệu |
| Độ lệch chuẩn qua các seed tính kiểu gì? | Độ lệch chuẩn mẫu (ddof = 1); code đang tính theo cách này |
| Khi chọn top-k đặc trưng bằng TreeSHAP (B10), chọn k thế nào? | **Đã chốt:** không đặt ngưỡng giảm macro-F1 cố định. Vẽ biểu đồ macro-F1 trên val (mean ± std qua các seed) theo số đặc trưng k; nhóm xem biểu đồ rồi chọn k phù hợp và ghi lý do vào một mục mới trong file này. Chỉ dùng train/val, test vẫn khóa |

---

## D14 — Phạm vi MLP: dừng ở MLP cơ bản
**Trạng thái:** Đã chốt

**Bối cảnh:** Cổng 2 hỏi có đầu tư thêm cho MLP không. Lúc quyết định, mọi mục backlog đều chưa làm, và rủi ro R2 (phạm vi deep learning phình ra) đang được theo dõi.

**Lựa chọn:** chỉ làm **MLP cơ bản**, tức MLP làm đúng như B08 mô tả, với cùng ngân sách tinh chỉnh như các mô hình khác (D12):

| Thành phần | Nội dung |
|---|---|
| Tiền xử lý | Chuẩn hóa (`StandardScaler`), chỉ fit trên train. Hai cột `*_SECOND_BYTES` đã bỏ (D15) nên bước xử lý riêng của D13 không còn dùng. Trước `StandardScaler`, áp `log1p` (float64) cho cả 33 cột (TV1 duyệt, xem mục "Còn mở" của D15) |
| Kiến trúc | Mạng truyền thẳng (feed-forward) vài lớp ẩn, ReLU, dropout |
| Loss | Cross-entropy; thêm trọng số lớp chỉ khi B09 cho thấy có lợi, giống các mô hình cây. *(B09: không có lợi trên mô hình cây, giữ không trọng số, D17.)* |
| Tối ưu | Adam, learning rate cố định |
| Dừng sớm | Theo macro-F1 trên val, patience 5 epoch, tối đa 50 epoch |
| Tinh chỉnh | Theo `tuning_budget` (D12), cùng ngân sách với RF và LightGBM |

Không gian tìm kiếm cho 20 lần thử (đã chốt):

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

**Xác nhận ở Cổng 2 (2026-12-20, TV1):** giữ nguyên. MLP cơ bản đạt val macro-F1 0,7406 ± 0,0085, thấp hơn LightGBM (0,7879) và RF (0,7708), nên câu hỏi của D01 đã có câu trả lời mà không cần đầu tư thêm. Chi tiết: mục Cổng 2 trong [`progress.md`](progress.md#nhật-ký-từng-bước).

---

## D15 — Sửa dữ liệu lỗi của nProbe trong `prepare`, bỏ cột rác và cột trùng
**Trạng thái:** Đã chốt (TV1 duyệt; thay thế mục `*_SECOND_BYTES` của D13)

**Bối cảnh:** Kiểm tra chéo các cột trên CSV gốc (TV2, sau B01; kiểm chứng lại bằng DuckDB) cho thấy bộ trích xuất nProbe ghi sai nhiều cột: tràn số `uint32`, ghi rác bộ nhớ, và cột trùng 100% với cột khác. Giữ nguyên thì cây scikit-learn lỗi vì giá trị vượt `float32`, thứ tự giá trị bị đảo, và các dòng chỉ khác nhau ở phần lỗi không được gộp khi khử trùng lặp.

**Nguyên tắc:**
- Chỉ sửa khi biết chắc giá trị đúng, hoặc cận hợp lệ về vật lý. Không biết thì giữ nguyên.
- Chỉ bỏ cột khi không còn cách khác: rác không sửa được, hoặc trùng 100% với một cột đang giữ.
- Không bỏ dòng.
- Sửa **trước** khử trùng lặp. Phép sửa bật bằng khóa `repairs` trong `protocol.yaml`, code ở `src/repair.py`, chạy theo thứ tự cố định.

**Sửa giá trị:**

| Cột | Lỗi (bằng chứng trên 16.940.496 dòng gốc) | Cách sửa | Dòng gốc bị đổi |
|---|---|---|---:|
| `FLOW_DURATION_MILLISECONDS` | Tràn `uint32`, lưu thời lượng âm. Không có giá trị nào trong 1–120.000 ms; mọi giá trị > 0 nằm trong 4.175.393–4.294.966; 90,6% trong số đó khớp `4.294.967 − max(DURATION_IN, DURATION_OUT)` | `4.294.967 − x` khi `x ≥ 4.174.967`. Sau sửa nằm trong 0–119.574 ms và không dòng nào nhỏ hơn `max(DURATION_IN, DURATION_OUT)` | 3.127.422 |
| `ICMP_TYPE` | 262.689 flow TCP có giá trị ≠ 0, trùng 100% với `RETRANSMITTED_IN_PKTS > 0` (rác bộ nhớ). ICMP type chỉ có nghĩa với `PROTOCOL` 1 và 58 | Đưa về 0 ở flow không phải ICMP | 262.689 |
| `SRC_TO_DST_AVG_THROUGHPUT`, `DST_TO_SRC_AVG_THROUGHPUT` | Giá trị gốc luôn là bội của 8000 bps; khi thời lượng = 0 thì bằng `bytes × 8000`. Tràn `uint32` ở 16 dòng SRC và 205 dòng DST có thời lượng = 0 (khớp 100% `bytes × 8000 mod 2³²`) | Ghi lại `bytes × 8000` cho các dòng này. Giữ nguyên số 0 (tốc độ < 8000 bps bị làm tròn xuống: 407.588/407.645 dòng có `bytes ≤ thời lượng ms`) và 16 dòng tràn khi thời lượng > 0 (không biết cách nProbe tính) | 221 |
| `IN_BYTES` | 66.652 dòng nhỏ hơn mức tối thiểu `IN_PKTS × max(SHORTEST_FLOW_PKT, 20)`, ví dụ 4 byte cho một gói (`password` 64.954, `Benign` 1.584, `scanning` 114). Không suy ngược được giá trị thật | Nâng lên đúng cận dưới. Đây là cận dưới, **không phải** giá trị thật | 66.652 |
| `NUM_PKTS_*` (5 cột histogram) | 96.818 dòng có tổng các bin lớn hơn `IN_PKTS + OUT_PKTS` | Co tỷ lệ về đúng tổng số gói: làm tròn xuống từng bin, phần dư dồn vào bin lớn nhất. Tổng nhỏ hơn số gói là hợp lệ (gói > 1514 byte) nên giữ nguyên | 96.818 |

**Bỏ cột (thêm vào `drop_columns`):**

| Cột | Lý do |
|---|---|
| `SRC_TO_DST_SECOND_BYTES`, `DST_TO_SRC_SECOND_BYTES` | 95,5% số dòng bằng đúng `IN_BYTES`/`OUT_BYTES`; phần còn lại là danh sách byte từng giây bị nối thành một số, tới `8,9×10³⁰⁴`. Không khôi phục được; phần dùng được chỉ là bản sao |
| `MAX_IP_PKT_LEN` | Bằng `LONGEST_FLOW_PKT` ở 100% số dòng |
| `ICMP_IPV4_TYPE` | Bằng `ICMP_TYPE // 256` ở 100% số dòng |
| `MIN_IP_PKT_LEN` | Bằng `SHORTEST_FLOW_PKT` ở 100% số dòng khác 0; bằng 0 khi `OUT_PKTS = 0` (lệch 89 dòng) |
| `DNS_QUERY_ID` | D11 |

**Giữ nguyên:** `TCP_FLAGS` (= `CLIENT_TCP_FLAGS | SERVER_TCP_FLAGS` ở 100% dòng, nhưng phép OR phi tuyến với LR; ghi chú điểm SHAP bị chia ở B10). `MIN_TTL`, `MAX_TTL` (D11). `L7_PROTO`: làm tròn 4 chữ số không gộp giá trị nào (213 giá trị trước và sau), nên không sửa. *Hạn chế, ghi thêm 2026-12-23:* cột này là mã giao thức, thứ tự các mã không có ý nghĩa, nhưng LR và MLP nhận nó như một con số. One-hot từng được đề xuất nhưng nhóm chưa làm và chưa có đối chứng, nên chưa kết luận được mô hình cây thắng nhờ cấu trúc cây (báo cáo mục 10.2).

**Phương án đã loại:**
- Thay số 0 ở `*_AVG_THROUGHPUT` bằng `bytes × 8000 / thời lượng`: số 0 là giá trị đúng; công thức này chỉ khớp giá trị gốc ở 0,12% dòng có thời lượng > 0; và tạo khoảng 521 nghìn dòng mang giá trị không phải bội 8000, vốn không bao giờ có trong dữ liệu gốc. Đó là dấu hiệu "dòng đã bị vá" lệch theo lớp (`ddos` 15,7%, `dos` 0%).
- Bỏ `FLOW_DURATION_MILLISECONDS`: sau sửa, cột có thông tin riêng ở 282.214 dòng có `DURATION_IN = DURATION_OUT = 0`. 99,3% trong số này là flow 1 gói đi, 1 gói về, nên thời lượng từng chiều bằng 0 nhưng thời lượng cả flow (từ gói đi tới gói về) thì khác 0.
- Bỏ dòng lỗi: mất mẫu theo cách lệch lớp.
- Giữ `prepare` không sửa dữ liệu (D13 cũ): còn lỗi `float32` ở mô hình cây và thứ tự giá trị bị đảo.

**Kết quả `prepare` (B02 lần 2):** 1.038.096 dòng sau khử trùng lặp, 33 đặc trưng. 19.983 dòng trùng đặc trưng nhưng khác nhãn (1,92%). Lớp hiếm sau khử trùng lặp: `backdoor` 122 (train 73 / val 25 / test 24), `ransomware` 559 (335 / 112 / 112), `mitm` 3.466 (2.080 / 693 / 693), `dos` 7.829 (4.697 / 1.566 / 1.566). Giá trị lớn nhất toàn bảng là 7,96×10¹⁰ (`DST_TO_SRC_AVG_THROUGHPUT`), dưới ngưỡng `float32`. Checksum trong `configs/protocol.yaml`.

**Rủi ro còn lại (kiểm tra ở B10, B13):**
- Khi `DURATION_IN = 0`, throughput gốc phải bằng `IN_BYTES × 8000`. Sau khi sửa `IN_BYTES`, `password` vẫn lệch quy tắc này ở 64.717/686.907 dòng (9,4%), so với `Benign` 0,5%. Mô hình kết hợp nhiều cột vẫn có thể nhận ra các dòng lỗi này.
- `mitm` (lớp hiếm) lệch quy tắc trên ở 1.507/6.926 dòng (21,8%), dù không có lỗi `IN_BYTES`.
- Co tỷ lệ histogram giả định tỷ lệ giữa các bin vẫn đúng; chưa kiểm chứng được. Mức vượt rất khác nhau giữa các lớp (trung vị: `password` ×4, `mitm` ×41, `Benign` ×1.400).
- Kết quả trên dữ liệu đã sửa không so sánh trực tiếp được với các bài báo dùng NF-ToN-IoT-v2 gốc; ghi rõ trong báo cáo.

**Còn mở:**
- LR và MLP có áp `log1p` cho các cột đuôi dài còn lại (bytes, throughput, thời lượng) trước `StandardScaler` không? **Đã chốt (TV1 duyệt, TV4 đồng ý):** áp `log1p` (float64) cho cả 33 cột trước `StandardScaler` (scaler chỉ fit trên train), dùng chung cho B05, B08, B11; không dùng `class_weight` (như B06–B07; trọng số lớp thuộc B09). Bằng chứng trên train: 24/33 cột có skew > 10 (tối đa 473); mọi cột ≥ 0 nên `log1p` an toàn; 9 cột còn lại sau `log1p` có skew trong −2,5..+1,1, tức không bị méo thêm. Nếu đối chứng có/không `log1p` trên val hoặc B08 cho kết quả ngược lại thì báo nhóm để đổi. B08 (MLP, val macro-F1 0,7406) không cho kết quả ngược lại nhưng cũng không chạy đối chứng, nên đối chứng vẫn chưa có.
- ~~1,92% dòng trùng đặc trưng nhưng khác nhãn: giữ (như code hiện tại) hay bỏ (D13)?~~ Đã chốt (TV1 duyệt, 2026-12-22, sau khi mở test): **giữ nguyên**, ghi là hạn chế trong báo cáo.
  - **Lý do:** các dòng này phản ánh độ khó thật của dữ liệu; bỏ đi có thể làm điểm đẹp hơn thực tế và mất hơn nửa số dòng `dos`. Bỏ còn phải chạy lại `prepare`, tinh chỉnh, SHAP và test, trái quy tắc test một lần.
  - **Ảnh hưởng theo lớp** (đếm trên train + val, không dùng test: 15.604 / 830.476 dòng, 1,88%; con số 19.983 là của toàn bộ dữ liệu):

    | Lớp | Số dòng xung đột | Tỷ lệ trong lớp |
    |---|---:|---:|
    | `dos` | 3.534 | **56,4%** |
    | `mitm` | 431 | **15,5%** |
    | `backdoor` | 5 | 5,1% |
    | `scanning` | 656 | 3,4% |
    | `injection` | 3.064 | 2,9% |
    | `xss` | 3.546 | 2,2% |
    | `Benign` | 2.180 | 1,0% |
    | `ddos` | 1.460 | 0,8% |
    | `password` | 728 | 0,5% |
    | `ransomware` | 0 | 0% |

  - **Tổ hợp nhãn hay gặp nhất** (số nhóm đặc trưng giống hệt nhau): `dos`+`injection`+`xss` 542, `Benign`+`dos`+`injection`+`xss` 446, `dos`+`xss` 267, `injection`+`xss` 216, `ddos`+`dos`+`injection`+`xss` 201, `dos`+`injection` 157.
  - **Hệ quả:** với 33 đặc trưng này, không mô hình nào đoán đúng hết được các dòng xung đột, nên điểm của `dos` bị giới hạn bởi chính dữ liệu. Đây nhiều khả năng là một lý do chính khiến `dos` có F1 thấp và hay bị đoán thành `xss`. **B13 xác nhận (trên val):** 61,0% số dòng `dos` bị đoán thành `xss` có dòng train giống hệt mang nhãn `xss`; recall `dos` là 76,0% ở dòng không xung đột và 33,5% ở dòng xung đột ([`progress.md`](progress.md#b13--phân-tích-lỗi-trên-val)).

---

## D16 — Chọn top-k đặc trưng từ TreeSHAP (B10)
**Trạng thái:** Đã chốt (TV1 duyệt, TV2 thực hiện)

**Bối cảnh:** D13 quy định không đặt ngưỡng giảm macro-F1 cố định khi chọn top-k đặc trưng từ TreeSHAP (B10); nhóm vẽ đường cong macro-F1 trên val (mean ± std qua 5 seed) theo số đặc trưng `k` rồi chọn và ghi lý do vào đây. Đồng thời D11/B03 yêu cầu ghi rõ thứ hạng TreeSHAP của bốn cột dấu vân tay (`MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT`) và chạy đối chứng bỏ cả bốn cột nếu chúng đứng đầu; D15 lưu ý nhóm cờ TCP có thể chia điểm SHAP và các dấu vết lỗi nProbe còn lại cần kiểm tra lại ở B10. Run nguồn 33 đặc trưng là `20261220-2251_lgbm_4236f5c` (tái lập B07 `20261219-1047_lgbm_e61463c` đúng 4 chữ số thập phân: val macro-F1 0,7879 ± 0,0021).

**Lựa chọn:**
- Giữ nguyên tập gốc **33 đặc trưng** theo D11/D15 làm hệ quy chiếu cho toàn đồ án (không loại bỏ cột dấu vân tay khỏi `protocol.yaml`).
- Chốt **`k* = 8`** cho B11 (huấn luyện lại LR, RF, LightGBM, MLP trên top-k đặc trưng).
- Tám cột theo **đúng thứ tự hạng TreeSHAP giảm dần** (tổng đóng góp tích lũy `57,1%` `mean |SHAP|`):

```yaml
# Sao chép nguyên thứ tự vào config B11
features:
  - L7_PROTO                    # #1 · 0,5029 ± 0,0378 · 12,7%
  - TCP_WIN_MAX_OUT             # #2 · 0,3776 ± 0,0281 ·  9,5%
  - TCP_WIN_MAX_IN              # #3 · 0,3148 ± 0,0051 ·  7,9%
  - LONGEST_FLOW_PKT            # #4 · 0,2736 ± 0,0306 ·  6,9%
  - IN_BYTES                    # #5 · 0,2438 ± 0,0177 ·  6,2%
  - FLOW_DURATION_MILLISECONDS  # #6 · 0,2384 ± 0,0293 ·  6,0%
  - RETRANSMITTED_OUT_PKTS      # #7 · 0,1584 ± 0,0143 ·  4,0%
  - OUT_BYTES                   # #8 · 0,1554 ± 0,0152 ·  3,9%
```

Phải giữ **đúng thứ tự cột** khi nạp dữ liệu ở B11 vì `load_split(columns=...)` giữ nguyên thứ tự truyền vào và `colsample_bytree` (`0,9745` ở LightGBM) phụ thuộc thứ tự cột.

**Phương án đã loại:**
- **`k = 10`:** điểm val macro-F1 `0,7760 ± 0,0038`, ngang `k = 8` (`0,7762 ± 0,0042`); thêm `SHORTEST_FLOW_PKT` và `CLIENT_TCP_FLAGS` không tăng điểm tổng thể.
- **`k = 18` / `k = 20`:** đạt đỉnh `0,7871 ± 0,0017` và `0,7879 ± 0,0007` (giữ recall `dos` 51,0%–51,4% và `backdoor` 76,8% nhờ thêm `SERVER_TCP_FLAGS`, `DNS_TTL_ANSWER`, `OUT_PKTS`), nhưng chỉ giảm khoảng 45% (15/33 cột) đến 39% (13/33 cột) số đặc trưng nên ít gọn hơn mục tiêu nén mô hình của B10–B11.
- **Bỏ 4 cột dấu vân tay khỏi bài toán rồi chạy lại SHAP 29 cột:** sẽ làm lệch hệ quy chiếu so sánh B05–B08 với B11 (và phải chạy lại toàn bộ baseline), trong khi lượt đối chứng LightGBM 29 cột chỉ giảm `0,0092` (`0,7787 ± 0,0026`), chưa đủ lớn để mở lại Cổng 1.

**Lý do chọn `k* = 8`:**
1. **Điểm khuỷu tay rõ nhất:** từ `k = 3` (`0,5288`) lên `k = 5` (`0,7339`) rồi `k = 8` (`0,7762`); từ `k = 8` thêm 25 cột còn lại chỉ tăng khoảng `0,012` so với bản gốc thứ tự schema (`0,7879`) và `0,009` so với `k = 33` thứ tự SHAP (`0,7853`).
2. **Gọn nhất có hiệu quả cao:** giữ 8/33 cột (giảm 75,8% số đặc trưng), bảo toàn ~98,5% val macro-F1 của mô hình 33 cột (`0,7762 / 0,7879 = 98,52%`), mô hình gọn và dễ giải thích hơn. *(Thời gian chạy đo ở B10 phụ thuộc `best_iteration` và tải máy, không đơn điệu theo `k` — ví dụ `k = 8` có `best_iter = 236` nên infer 27,1 s chậm hơn `k = 33` 19,5 s, và lượt 29 cột train 159,6 ± 69,2 s chậm hơn 33 cột 130,0 s — nên không lấy thời gian làm lý do chọn `k*`; thời gian sẽ được đo lại đồng bộ cho cả 4 mô hình ở B11.)*
3. **`k = 10` không thêm điểm** so với `k = 8`.

*Mốc tham chiếu nhiễu (B07):* độ lệch chuẩn 5 seed của LightGBM 33 cột là `0,0021`; 20 lần thử tinh chỉnh ở B07 chỉ chênh nhau `0,010`; tập val chỉ có 25 dòng `backdoor` (mỗi dòng tương đương 4,0 điểm phần trăm recall).

**Bằng chứng thực nghiệm:**
- TreeSHAP (`runs/shap/20261220-2319_shap_4236f5c`, chế độ path-dependent, không đọc `test`) tính trên mẫu `X_train` cân bằng theo lớp (`max_per_class = 5000`, `sample_seed = 42`): tổng **37.185 dòng** (`Benign`, `scanning`, `xss`, `ddos`, `password`, `injection`: 5.000 mỗi lớp; `dos`: 4.697; `mitm`: 2.080; `ransomware`: 335; `backdoor`: 73).
- Độ tin cậy xếp hạng: sai số cộng tính lớn nhất trên cả 5 seed là `6,87e-10`; tương quan thứ hạng Spearman giữa 5 seed (10 cặp) đạt trung bình **`0,9912`** (nhỏ nhất `0,9763`, lớn nhất `0,9970`).
- Đường cong top-k trên val (5 seed, `n_seeds_hit_cap = 0/5` ở mọi mốc `k`):

| `k` | Val macro-F1 (mean ± std) | `dos` rec | `backdoor` rec | `mitm` rec | `ransomware` rec | `best_iter` | Train (s/seed) | Infer (s/seed) | `\|SHAP\|` tích lũy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0,5288 ± 0,0006 | 18,3% | 32,0% | 4,1% | 67,7% | 146 | 39,4 | 8,0 | 30,2% |
| 5 | 0,7339 ± 0,0014 | 30,2% | 65,6% | 68,3% | 90,2% | 200 | 57,6 | 21,4 | 43,2% |
| **8** | **0,7762 ± 0,0042** | **32,2%** | **67,2%** | **71,0%** | **92,5%** | **236** | **66,4** | **27,1** | **57,1%** |
| 10 | 0,7760 ± 0,0038 | 32,9% | 64,0% | 72,0% | 92,0% | 200 | 64,6 | 23,0 | 64,2% |
| 12 | 0,7803 ± 0,0009 | 33,0% | 68,0% | 72,4% | 90,5% | 206 | 99,0 | 30,9 | 70,6% |
| 15 | 0,7799 ± 0,0011 | 33,2% | 68,8% | 72,8% | 89,6% | 195 | 110,9 | 33,3 | 78,3% |
| 18 | 0,7871 ± 0,0017 | 51,0% | 76,8% | 74,3% | 89,1% | 164 | 82,7 | 16,5 | 84,4% |
| 20 | 0,7879 ± 0,0007 | 51,4% | 76,8% | 74,4% | 89,1% | 170 | 100,1 | 20,4 | 88,1% |
| 25 | 0,7877 ± 0,0005 | 51,1% | 75,2% | 74,4% | 88,6% | 161 | 103,8 | 16,4 | 95,9% |
| 33 | 0,7853 ± 0,0018 | 51,3% | 74,4% | 73,9% | 89,3% | 159 | 120,1 | 19,5 | 100,0% |

*Ghi chú về `k = 33`:* lượt `k = 33` trong đường cong xếp lại cột theo hạng TreeSHAP nên lệch `-0,0026` so với lượt 33 cột thứ tự schema gốc (`0,7879 ± 0,0021`), do nhạy với thứ tự cột khi `colsample_bytree = 0,9745` cộng nhiễu giữa các seed ở B07. Ngoài ra, mốc `k = 18` thêm `SERVER_TCP_FLAGS`, `DNS_TTL_ANSWER`, `OUT_PKTS` làm recall `dos` bật từ `33,2%` lên `51,0%` và `backdoor` từ `68,8%` lên `76,8%`.

**Lưu ý bắt buộc đi kèm `k* = 8` (báo cáo rõ ở B11 và B15):**
1. **Điểm mất dồn vào lớp hiếm và `std` cao hơn (`±0,0042`):** so với LightGBM 33 cột (`20261220-2251_lgbm_4236f5c`), trung bình 5 seed tại `k = 8` có:
   - `dos`: recall `52,1% → 32,2%` (-19,9 pp), nhưng precision tăng nên F1 chỉ giảm nhẹ `0,437 → 0,422`.
   - `backdoor`: recall `75,2% → 67,2%` (-8,0 pp, tương đương khoảng 2/25 dòng val), F1 `0,810 ± 0,018 → 0,767 ± 0,032`. Ở riêng seed 0, `backdoor` F1 giảm từ `0,826` xuống `0,744` (-0,082, tương đương khoảng 3/25 dòng val ở mức recall `64,0%`).
   - `mitm`: recall `74,0% → 71,0%` (F1 `0,796 → 0,789`). `ransomware`: recall `89,5% → 92,5%` (F1 `0,900 → 0,901`).
   - `k = 8` chưa gồm `DNS_TTL_ANSWER` (#17) và cả ba cột cờ TCP — cần theo dõi lại khi so B11 với mô hình 33 cột (nhất là tác động của `k = 8` lên RF, MLP, LR).
2. **Hai trong 8 cột là cột dấu vân tay máy/công cụ (`TCP_WIN_MAX_OUT`, `TCP_WIN_MAX_IN`):** cả bốn cột nghi dấu vân tay (D11/B03) chiếm **`20,14%`** tổng `mean |SHAP|`:
   - `TCP_WIN_MAX_OUT`: hạng #2 (macro rank #2, share `9,5%`).
   - `TCP_WIN_MAX_IN`: hạng #3 (macro rank #3, share `7,9%`).
   - `MIN_TTL`: hạng #21 (macro rank #15, share `1,7%`; nhưng đứng **#2 riêng trên lớp thật `backdoor`** với `mean |SHAP| = 0,5269`).
   - `MAX_TTL`: hạng #27 (macro rank #27, share `1,0%`).
   - Lượt đối chứng LightGBM **29 cột** bỏ cả bốn cột (`configs/b10/lgbm_without_fingerprint.yaml`, run `20261220-2303_lgbm_4236f5c`): val macro-F1 **`0,7787 ± 0,0026`** (giảm **`0,0092`** so với 33 cột `0,7879 ± 0,0021`, vẫn cao hơn RF 33 cột `0,7708` và MLP 33 cột `0,7406`). Các lớp chịu ảnh hưởng mạnh nhất theo trung bình 5 seed: `scanning` recall `53,2%` (-3,8 pp, F1 `0,574`), `ransomware` `86,8%` (-2,7 pp, F1 `0,879`), `dos` `50,9%` (-1,2 pp, F1 `0,431`), `injection` `66,6%` (-1,1 pp, F1 `0,735`), `password` `81,9%` (-1,1 pp, F1 `0,829`), `mitm` `73,2%` (-0,8 pp, F1 `0,790`); `backdoor` giữ nguyên recall `75,2%` (prec `88,1%`, F1 `0,811 ± 0,024`). Như vậy `k* = 8` phụ thuộc một phần vào dấu vân tay cửa sổ TCP, cần nêu rõ khi bàn về khả năng tổng quát hóa ngoài testbed NF-ToN-IoT-v2.

3. **Top-8 chỉ đáng dùng cho mô hình cây; LR và MLP cần nhiều cột hơn (B11, `configs/b11/`):** giữ nguyên siêu tham số của bản 33 cột (D12), val macro-F1 5 seed:
   - LightGBM `0,7879 → 0,7762` (-0,0117) và RF `0,7708 → 0,7585` (-0,0123): chỉ mất khoảng 0,012.
   - MLP `0,7406 → 0,7089` (-0,0317): mất gần gấp 3 mô hình cây.
   - LR `0,5111 → 0,3071` (-0,2040): recall `dos`, `backdoor`, `mitm` về 0%, mô hình chỉ còn đoán các lớp lớn.
   - Nguyên nhân có khả năng: thứ hạng TreeSHAP lấy từ LightGBM nên 8 cột này chọn cho mô hình cây. Đây là giải thích, chưa kiểm chứng bằng lượt chạy nào (ví dụ xếp hạng riêng cho LR hoặc MLP).
   - Khi viết báo cáo (B15): nêu `k* = 8` là điểm cân bằng cho LightGBM và RF; với LR và MLP khuyến nghị dùng nhiều cột hơn (ví dụ 33 cột), và không dùng kết quả top-8 của chúng để kết luận về giá trị của đặc trưng.
   - Thời gian không giảm theo tỉ lệ số cột: LightGBM top-8 infer chậm hơn `+94%` (cần gần gấp đôi số vòng), nên không quảng bá top-8 là nhanh hơn nếu chưa nêu điều này.

**Ghi chú nhóm cờ TCP (D15), kiểm tra R1 và dấu vết nProbe:**
- **Chia điểm ở 3 cột cờ TCP:** `CLIENT_TCP_FLAGS` (#10, `0,1304`), `TCP_FLAGS` (#12, `0,1269`), `SERVER_TCP_FLAGS` (#16, `0,0819`). Tổng đóng góp `0,3392` (`8,56%`) — nếu gộp chung sẽ đứng hạng #3, ngay dưới `TCP_WIN_MAX_OUT` (`0,3776`) và trên `TCP_WIN_MAX_IN` (`0,3148`). Vì vậy thứ hạng đơn lẻ đánh giá thấp vai trò thực của nhóm cờ TCP.
- **R1 (rò rỉ dữ liệu):** sạch — không có cột định danh hay dấu hiệu rò rỉ nhãn nào lọt vào top đặc trưng; các cột dẫn đầu đều là đặc trưng hành vi flow hoặc dấu vân tay TCP/TLS đã nhận diện ở D11.
- **Các cột đã qua sửa lỗi nProbe (D15) trong top 15:** `IN_BYTES` (#5, nâng cận dưới 66.652 dòng, nằm trong top 8), `FLOW_DURATION_MILLISECONDS` (#6, khôi phục tràn `uint32` ở 3.127.422 dòng gốc — nhiều nhất trong các cột D15 sửa, nằm trong top 8), `NUM_PKTS_UP_TO_128_BYTES` (#11), `NUM_PKTS_128_TO_256_BYTES` (#13), `DST_TO_SRC_AVG_THROUGHPUT` (#14), `SRC_TO_DST_AVG_THROUGHPUT` (#15). Phép sửa `FLOW_DURATION_MILLISECONDS` khôi phục giá trị gốc nên ít rủi ro tạo dấu vết vá lệch lớp hơn `IN_BYTES`/histogram, nhưng vì cả hai cột #5 và #6 đều nằm trong `k* = 8`, B13 và B15 cần ghi rõ khi phân tích lỗi và khi so sánh với các bài báo dùng NF-ToN-IoT-v2 chưa sửa.

**Hạn chế phương pháp luận:**
1. Tập `val` được dùng chung cho cả dừng sớm LightGBM và chấm đường cong `k` (tương tự lưu ý ở D12), nên mức chênh quanh khuỷu tay có thể hơi lạc quan; điểm chốt cuối cùng vẫn lấy từ tập `test` ở Cổng 3.
2. TreeSHAP được tính trên mẫu `X_train` của chính mô hình fit trên `X_train`, nên có thể hơi nhấn mạnh những cột mô hình bám sát dữ liệu huấn luyện (như `backdoor` 73 dòng).
3. Độ lệch chuẩn `std` qua 5 seed chỉ phản ánh biến thiên huấn luyện, không phản ánh biến thiên khi lấy mẫu khác cho TreeSHAP (`sample_seed = 42` cố định).

---

## D17 — Trọng số lớp (B09): giữ không trọng số
**Trạng thái:** Đã chốt (TV1 duyệt; TV4 đã đọc lại B09)

**Bối cảnh:** B09 hỏi trọng số lớp có tăng recall `ransomware`, `mitm`, `backdoor` mà không làm giảm macro-F1 không. Mô hình gốc B05–B08 không dùng trọng số lớp (D12, D14); D14 quy định MLP chỉ thêm trọng số lớp nếu B09 cho thấy có lợi trên mô hình cây.

**Cách làm (TV1 duyệt):**
- Mô hình: RF, LightGBM, LR. MLP không chạy, theo D14.
- Hai kiểu trọng số: `balanced` (trọng số lớp c = n / (K · n_c), thư viện tự tính) và `balanced_sqrt` (căn bậc hai của `balanced`, tính từ `y_train` trong `fit()`, `src/models/class_weight.py`). Trên train, `balanced` cho `backdoor` (73 dòng) trọng số khoảng 850; `balanced_sqrt` còn khoảng 29.
- Giữ nguyên siêu tham số đã tinh chỉnh (như B11 ở D12), kể cả `min_child_weight` 1,0 của LightGBM, để thay đổi đo được chỉ do trọng số lớp. Config ở `configs/b09/`.
- Mốc so sánh: các run 33 cột không trọng số của B11 (cùng máy, commit `c683a59`): RF `20261221-1747_rf_c683a59`, LightGBM `20261221-1751_lgbm_c683a59`, LR `20261221-1739_logreg_c683a59`.

**Kết quả** (val, 5 seed; recall / precision tính trên confusion matrix cộng dồn 5 seed):

| Mô hình | Không trọng số | `balanced` | `balanced_sqrt` |
|---|---:|---:|---:|
| LightGBM | 0,7879 ± 0,0021 | 0,7762 ± 0,0014 (-0,0117) | 0,7807 ± 0,0010 (-0,0072) |
| RF | 0,7708 ± 0,0020 | 0,7580 ± 0,0030 (-0,0128) | 0,7711 ± 0,0025 (+0,0003) |
| LR | 0,5111 ± 0,0000 | 0,4132 ± 0,0000 (-0,0979) | 0,5416 ± 0,0000 (+0,0305) |

| Lớp (recall / precision, %) | LightGBM: không → `balanced` → `sqrt` | RF: không → `balanced` → `sqrt` |
|---|---|---|
| `backdoor` | 75,2 / 87,9 → 80,0 / 62,1 → 76,0 / 66,4 | 71,2 / 88,1 → 76,0 / 53,1 → 76,0 / 60,5 |
| `ransomware` | 89,5 / 90,6 → 93,9 / 88,6 → 92,3 / 88,4 | 81,4 / 92,3 → 91,2 / 85,0 → 88,0 / 85,7 |
| `mitm` | 74,0 / 86,2 → 81,2 / 62,7 → 77,2 / 68,4 | 71,0 / 90,9 → 79,8 / 58,0 → 78,4 / 65,6 |
| `dos` | 52,1 / 37,7 → 86,9 / 32,4 → 85,0 / 32,5 | 38,1 / 32,6 → 88,1 / 31,9 → 85,6 / 32,1 |
| `scanning` | 57,0 / 63,6 → 87,9 / 49,4 → 80,0 / 54,7 | 52,7 / 63,2 → 90,1 / 45,2 → 78,1 / 53,4 |
| `Benign` | 94,0 / 95,4 → 89,3 / 98,8 → 91,3 / 97,8 | 94,3 / 94,8 → 87,8 / 99,0 → 91,2 / 97,6 |

- Trọng số lớp tăng recall của cả ba lớp hiếm ở mọi mô hình, và tăng mạnh nhất ở `dos` và `scanning`. Đổi lại precision của chính các lớp đó giảm (`backdoor`, `mitm` mất 18–35 điểm), và recall `Benign` giảm, nên macro-F1 không tăng.
- LightGBM: cả hai kiểu đều thấp hơn mốc; `balanced_sqrt` thấp hơn mốc ở cả 5 seed (0,7796–0,7819 so với 0,7850–0,7902). Số vòng tăng từ khoảng 128 lên 188–310, nên train lâu gấp khoảng 2,6 lần (128–131 s so với 49,5 s) và infer lâu gấp khoảng 4 lần.
- RF `balanced_sqrt` ngang mốc (chênh 0,0003, nhỏ hơn độ lệch chuẩn); `balanced` thấp hơn 0,013.
- LR `balanced_sqrt` tăng 0,031, vì LR không trọng số gần như đoán hết lớp hiếm thành `Benign`; `balanced` thì kéo precision lớp hiếm về 1–13%.
- Val chỉ có 25 dòng `backdoor`, nên 4,8 điểm recall `backdoor` (71,2% → 76,0%) là khoảng 1 dòng.

**Lựa chọn (TV1 duyệt):**
- RF, LightGBM, LR, MLP giữ cấu hình **không trọng số lớp** (`configs/rf.yaml`, `lgbm.yaml`, `logreg.yaml`, `mlp.yaml` không đổi) cho Cổng 3.
- MLP không thêm trọng số lớp (D14), vì trên mô hình cây trọng số lớp không có lợi cho macro-F1.

**Phương án đã loại:**
- RF `balanced_sqrt`: macro-F1 ngang mốc, recall lớp hiếm cao hơn nhưng precision thấp hơn; không đủ lý do đổi cấu hình đã tinh chỉnh.
- LR `balanced_sqrt`: tăng mức sàn tuyến tính, nhưng LR sẽ khác điều kiện với các mô hình còn lại và với B11.
- Tinh chỉnh lại siêu tham số khi bật trọng số lớp: tốn thêm ngân sách cho riêng bản có trọng số, lệch với D12.

**Ghi vào báo cáo (B15):** trọng số lớp là đánh đổi recall ↔ precision của lớp hiếm, không phải cải thiện miễn phí. Nếu ưu tiên phát hiện tấn công hiếm hơn báo động giả, RF `balanced_sqrt` cho cùng macro-F1 với recall lớp hiếm cao hơn. Với LR, `balanced_sqrt` nâng mức sàn tuyến tính lên 0,5416.

---

## D18 — Hoãn B12–B13, làm B14 cùng B15 và danh sách cấu hình cuối cho Cổng 3
**Trạng thái:** Đã chốt (2026-12-22; TV1 đề xuất, cả nhóm đồng ý, TV1 xác nhận)

**Bối cảnh:**
- Bảng mốc trong `progress.md` ghi Cổng 3 cần xong B09–B14. Hiện B09, B10, B11 đã xong; B12, B13, B14 chưa làm. Nhóm cần mở test và viết báo cáo (B15) cho kịp tiến độ.
- `backlog.md` quy định khi thiếu thời gian thì bỏ Could trước, rồi tới Should; Must không được bỏ. B12 và B13 là Could, B14 là Should, B15 là Must.
- Điều kiện vào Cổng 3 (`progress.md`) chỉ yêu cầu mọi cấu hình cuối đã commit, đạt Definition of Done và **được liệt kê trước khi mở test**. Danh sách này chưa có ở file nào.
- B12, B13 không tạo hay đổi cấu hình cuối: B12 so sánh hai cách xếp hạng đặc trưng, B13 phân tích lỗi trên confusion matrix val đã có. B14 là script tổng hợp `runs/`, không ảnh hưởng kết quả.

**Lựa chọn:**

1. **Hoãn B12 và B13 sang sau Cổng 3**, không bỏ hẳn. Nếu làm thì chỉ dùng train/val, không đổi mô hình, và ghi rõ là "sau khi xem test" (theo `progress.md`, mục Sau Cổng 3). Nếu tới hạn nộp vẫn không kịp thì chuyển sang *Won't*. *(Cập nhật 2026-12-22: TV1 đã làm cả hai, đúng các điều kiện này; kết quả ở [`progress.md`](progress.md#b13--phân-tích-lỗi-trên-val), không đổi cấu hình cuối.)*
2. **B14 làm cùng B15** (TV1), trên nhánh này. Script chỉ đọc `runs/`, không ảnh hưởng mô hình. Dùng để lập bảng mean ± std cho cả run val và run test.
3. **Danh sách cấu hình cuối (9 cấu hình)**, mỗi cấu hình chạy test đúng một lần bằng `python -m src.experiment <config> --test`, đủ 5 seed (D12), train trên train, không gộp val (D13), không trọng số lớp (D17):

   | # | Mô hình | Tập đặc trưng | Config | Mốc val (5 seed, run B11 commit `c683a59`) |
   |---|---|---|---|---|
   | 1 | Logistic regression | 33 cột | `configs/logreg.yaml` | 0,5111 ± 0,0000 |
   | 2 | Random Forest | 33 cột | `configs/rf.yaml` | 0,7708 ± 0,0020 |
   | 3 | LightGBM | 33 cột | `configs/lgbm.yaml` | 0,7879 ± 0,0021 |
   | 4 | MLP | 33 cột | `configs/mlp.yaml` | 0,7406 ± 0,0085 |
   | 5 | Logistic regression | top-8 (D16) | `configs/b11/logreg_top8.yaml` | 0,3071 ± 0,0000 |
   | 6 | Random Forest | top-8 (D16) | `configs/b11/rf_top8.yaml` | 0,7585 ± 0,0013 |
   | 7 | LightGBM | top-8 (D16) | `configs/b11/lgbm_top8.yaml` | 0,7762 ± 0,0042 |
   | 8 | MLP | top-8 (D16) | `configs/b11/mlp_top8.yaml` | 0,7089 ± 0,0055 |
   | 9 | LightGBM | 29 cột, bỏ 4 cột dấu vân tay (B10) | `configs/b10/lgbm_without_fingerprint.yaml` | 0,7787 ± 0,0026 (run B10 `20261220-2303_lgbm_4236f5c`) |

   Cấu hình 9 là phép đối chứng: đo trên test xem LightGBM phụ thuộc bao nhiêu vào TTL và cửa sổ TCP (D11, D16), không cạnh tranh vị trí mô hình tốt nhất.

   Không đưa vào: các bản trọng số lớp `configs/b09/` (D17 đã loại; LR `balanced_sqrt` chỉ nêu như một phát hiện trên val), cây quyết định `configs/b03/` (phép thử rò rỉ, không phải mô hình so sánh).

4. **Thứ tự mở test:** commit chốt D18 → một commit riêng đặt `test_set_open: true` trong `configs/protocol.yaml` → chạy lần lượt các cấu hình trong bảng trên, mỗi cái một lần → ghi từng run vào `experiment_log.md`. Sau đó không sửa mô hình, siêu tham số hay tập đặc trưng dựa trên kết quả test. Các bước này nằm trên cùng nhánh `feat/b15-test-eval`; nhóm đã đồng ý danh sách trước khi mở test nên không chờ merge PR riêng cho D18.

   *Ghi chú khi thực hiện (2026-12-22):* chạy đủ 9 cấu hình trên commit `e9da166`, mỗi cấu hình có đúng một kết quả test. Lượt MLP 33 cột đầu tiên bị segfault trước khi chấm test nên được chạy lại (xem [`risks.md`](risks.md)).

**Phương án đã loại:**
- Làm đủ B12–B14 rồi mới mở test: đúng bảng mốc, nhưng không kịp tiến độ.
- Bỏ hẳn B12–B13 (*Won't*) ngay bây giờ: mất phần phân tích lỗi mà D11, D16, D17 đã hẹn cho báo cáo (`dos`↔`xss`, `scanning`↔`Benign`, `mitm` và dấu vết throughput, các cột đã sửa lỗi nProbe trong top-8), trong khi làm sau Cổng 3 trên val vẫn được phép.
- Bỏ B14 và tổng hợp tay từ `metrics.json`: dễ chép sai khi có 9 cấu hình × 5 seed, và B15 cần bảng cho cả val lẫn test.

**Lý do:**
- Đúng thứ tự ưu tiên MoSCoW của `backlog.md`: chỉ hoãn Could (B12, B13), giữ Should (B14) và Must (B15).
- Không đổi giao thức và không vi phạm điều kiện vào Cổng 3: các mục hoãn không tạo cấu hình cuối, và danh sách cấu hình cuối được ghi ở đây trước khi mở test.

**Rủi ro còn lại:**
- Nếu B13 làm sau Cổng 3, cách diễn giải lỗi có thể bị ảnh hưởng vì đã thấy test. Báo cáo phải ghi rõ phân tích nào làm sau khi xem test.
- Mốc val trong bảng lấy từ các run B11 (cùng máy, commit `c683a59`); LR 33 cột ở đó là 0,5111, lệch 0,0017 so với B05 (0,5128). B15 nên dùng các run này làm mốc val để so với test.

---

## D19 — Cross-validation 5 phần cho RF và LightGBM (B16), làm sau khi xem test
**Trạng thái:** Đã chốt (2026-12-22; TV1 tự duyệt)

**Bối cảnh:** 5 seed (D12) chỉ đo độ ngẫu nhiên của mô hình trên **một** cách chia cố định (D10). Chưa biết LightGBM có còn hơn Random Forest khi chia dữ liệu khác đi không.

**Phạm vi:** thí nghiệm làm **sau khi đã xem kết quả test**, chỉ để kiểm tra độ ổn định. **Không đổi cấu hình cuối**, siêu tham số hay tập đặc trưng; kết quả chính thức vẫn là bảng test của B15.

**Lựa chọn:**
- Gộp train và val (830.476 dòng, 33 đặc trưng), không lấy tập test. Chỉ gộp trong thí nghiệm này; D13 (mô hình cuối không gộp val) giữ nguyên.
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, hai mô hình dùng đúng cùng các phần. Seed mô hình cố định bằng 0.
- Siêu tham số giữ nguyên theo `configs/rf.yaml` và `configs/lgbm.yaml`. Riêng LightGBM chạy cố định `n_estimators` = 128 và tắt dừng sớm; 128 là trung bình `best_iteration` của 5 seed B07 (139, 96, 146, 122, 138).
- Code riêng ở `src/cross_validate.py`; `configs/`, cách chia cũ và code hiện có không đổi.

**Phương án đã loại:**
- Dừng sớm trên phần đang chấm: LightGBM được chọn số vòng theo chính phần dùng để tính điểm, còn RF thì không.
- Đặt `early_stopping_rounds` rất lớn với `LightGBMModel` sẵn có: LightGBM vẫn cắt mô hình về vòng tốt nhất trên dữ liệu đánh giá.

**Kết quả** (run `20261222-2005_cv_125d253`): macro-F1 LightGBM **0,7888 ± 0,0129**, RF **0,7682 ± 0,0092** (ddof=1). Hiệu LightGBM − RF trung bình **+0,0206 ± 0,0059**, LightGBM cao hơn ở **5/5 lượt**. Bảng đầy đủ: [`progress.md`](progress.md#b16--cross-validation-rf-và-lightgbm).

**Hạn chế:**
- Siêu tham số của cả hai mô hình và số 128 đều chọn trên val cũ, chiếm 25% dữ liệu gộp. Điểm tuyệt đối vì vậy có thể hơi lạc quan và không thay cho điểm test.
- `backdoor` chỉ có 98 dòng (19–20 dòng mỗi phần), nên F1 lớp này dao động mạnh và làm tăng độ lệch chuẩn của macro-F1.
- Các lượt dùng chung phần lớn dữ liệu train nên không độc lập; vì vậy không làm kiểm định thống kê trên 5 hiệu này.

---

## D20 — Scalability và robustness (B17, B18), làm sau khi xem test
**Trạng thái:** Đã chốt (2026-12-22; TV1 tự duyệt)

**Bối cảnh:** chưa biết ba mô hình RF, LightGBM, MLP còn được lợi từ dữ liệu train tới đâu, và mất bao nhiêu điểm khi dữ liệu lúc dự đoán bị nhiễu hoặc thiếu.

**Phạm vi:** thí nghiệm làm **sau khi đã xem kết quả test**, không dùng để đổi cấu hình cuối, siêu tham số hay tập đặc trưng. Chỉ dùng train và val, không đọc tập test. Kết quả chính thức vẫn là bảng test của B15.

**Lựa chọn chung:** 33 đặc trưng, seed 0–4, siêu tham số giữ nguyên theo `configs/`. Mỗi mô hình chạy trong một tiến trình riêng; tiến trình MLP đặt `OMP_NUM_THREADS=1` (xem [`risks.md`](risks.md)). Code riêng, code và config cũ không đổi.

**B17 — Scalability:**
- Train với 10%, 25%, 50%, 100% tập train, luôn chấm trên cùng tập val đầy đủ và trên chính phần đã học.
- Mẫu phân tầng theo lớp, riêng cho từng seed; trong một seed các cỡ lồng nhau; ba mô hình dùng cùng dòng.
- LightGBM và MLP vẫn dừng sớm theo val như code hiện có.

**B18 — Robustness:**
- Không train lại: dùng 15 mô hình 33 cột đã lưu ở B15 (`20261222-1052_rf_e9da166`, `20261222-1054_lgbm_e9da166`, `20261222-1104_mlp_e9da166`; bỏ run hỏng `20261222-1101_mlp_e9da166`). Script không mở file điểm test của các run này.
- Chỉ làm hỏng bản sao của val trong bộ nhớ. Seed nhiễu = seed mô hình; ba mô hình cùng seed dùng cùng bản hỏng.
- Nhiễu 5%, 10%, 20%: nhân từng ô với `1 + p·u`, `u` đều trong [-1, 1], làm tròn về số nguyên không âm. Ba mức dùng chung `u`.
  - Áp cho 20 cột số đo: 4 cột byte, 9 cột số gói (gồm 5 cột `NUM_PKTS_*`), 3 cột thời lượng, 2 cột kích thước gói, 2 cột throughput.
  - Không áp cho 13 cột: `PROTOCOL`, `L7_PROTO`, 3 cột cờ TCP, `MIN_TTL`, `MAX_TTL`, 2 cột cửa sổ TCP, `ICMP_TYPE`, `DNS_QUERY_TYPE`, `DNS_TTL_ANSWER`, `FTP_COMMAND_RET_CODE`.
- Thiếu 5%, 10%, 20%: chọn đúng p% số ô trên cả 33 cột, thay bằng trung vị của cột trên train. Ô bị thiếu ở mức nhỏ nằm trong mức lớn.
- Mức 0% phải khớp điểm val của chính mô hình đó, không khớp thì dừng. LightGBM và MLP có điểm val ghi lúc dừng sớm. RF không ghi điểm val nào ở B15, nên so với RF train lại ở mốc 100% của B17 (cùng máy, cùng seed).

**Phương án đã loại:**
- Dùng điểm val RF cũ (`20261221-1747_rf_c683a59`, `20261219-1111_rf_451bd6b`) làm mốc 0%: hai run đó chạy trên máy khác và ra điểm khác mô hình B15.
- Rút nhiễu độc lập cho từng mức: chênh lệch giữa các mức sẽ lẫn cả độ ngẫu nhiên của lần rút.

**Kết quả** (run `20261222-2101_scalability_45ca3d6` và `20261222-2138_robustness_45ca3d6`): bảng đầy đủ ở [`progress.md`](progress.md#b17--scalability-và-điểm-train-so-với-val) và [`progress.md`](progress.md#b18--robustness-khi-val-bị-nhiễu-hoặc-thiếu).

**Hạn chế:**
- Điểm val của LightGBM và MLP hơi lạc quan vì số vòng / epoch được chọn trên chính val. Siêu tham số của cả ba mô hình cũng chọn trên val này, với 100% train, nên có thể bất lợi cho các cỡ nhỏ.
- Ở cỡ nhỏ, MLP có ít bước cập nhật hơn trong mỗi epoch (10%: 16 bước, 100%: 153 bước). Điểm thấp có thể do học ít bước hơn, không chỉ do ít dữ liệu; thí nghiệm này không tách được hai nguyên nhân.
- Std ở cỡ nhỏ gồm cả độ ngẫu nhiên của phép lấy mẫu; ở 100% chỉ còn độ ngẫu nhiên của mô hình. Không so trực tiếp hai std này.
- `backdoor` chỉ có 25 dòng val (và 7 dòng train ở cỡ 10%), nên F1 lớp này dao động mạnh.
- Nhiễu độc lập từng ô làm vỡ quan hệ giữa các cột (ví dụ byte và throughput); đây là phép thử nhân tạo, không mô phỏng lỗi đo thật.
- Phần trăm nhiễu và phần trăm thiếu không so được với nhau. Nhiễu 5% đổi giá trị khoảng 24% số ô (tính trên 33 cột), còn thiếu 5% chỉ đổi 2,6% vì nhiều ô vốn đã bằng trung vị.

---

## Tổng hợp bằng chứng EDA (B01 — TV2)

Chạy `python -m src.eda --memory-limit 1GB` trên `data/raw/NF-ToN-IoT-v2.csv` (16.940.496 dòng × 45 cột, SHA-256 khớp `7751fb95...20081`; không có NULL/NaN/Inf/âm/cột hằng hay gần hằng; xác nhận `*_SECOND_BYTES` tối đa `8,912e304` và `1,872e257`).

| Quyết định | Bằng chứng từ EDA (B01) | Đề xuất chốt |
|---|---|---|
| `target`, `class_names` | 43 đặc trưng + 2 nhãn (`Label`, `Attack`); 10 lớp khớp bài báo (+0 chênh lệch); `Label=0 ⇔ Attack='Benign'` (0 dòng lệch) | Giữ nguyên `target: Attack`, `class_names` giảm dần theo số dòng gốc |
| #1 Kích thước mẫu (D09) | Sau bỏ 5 cột cơ bản + dedup còn **2.477.944 dòng** (train 60% ≈ 1,49M dòng, chỉ tốn 181,5 MB downcast / 442,4 MB `float64`; đỉnh `prepare` ≈ 5,05 GB). Nếu bỏ thêm 3 cột nghi ngờ còn 1.048.496 dòng (train ≈ 0,63M) | `train_sampling: null` (dự phòng quay lại 1M nếu RF fit > 15 phút) |
| #2 Chia tập, khử trùng lặp (D10) | Không có cột thời gian; thứ tự dòng gom cụm mạnh (tỷ lệ đổi nhãn 0,0882 vs ngẫu nhiên 0,7772). Bỏ 5 cột cơ bản + dedup loại 85,37%; lớp hiếm còn `backdoor` 137 (val 27 / test 28), `ransomware` 559 (val 112 / test 112), `mitm` 7.646 | Giữ `deduplicate: true`, `stratified_random` (`seed: 42`), chốt tỷ lệ `60/20/20` |
| #3 Cột loại bỏ (D11) | 4 cột IP/port có Theil's U 0,35–0,55 (`L4_DST_PORT` 0,55, `IPV4_DST_ADDR` 0,47, `IPV4_SRC_ADDR` 0,38, `L4_SRC_PORT` 0,35). `MIN_TTL`/`MAX_TTL` có Theil's U 0,21 nhưng giá trị 71 & 234 (102k dòng) là 100% `dos`; `DNS_QUERY_ID` Theil's U 0,11 (mã ngẫu nhiên) | Bỏ chắc chắn 5 cột (`Label`, IP/port); chạy B02/B03 để chốt `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` tại Cổng 1 |
| D13 Dòng trùng khác nhãn | Kịch bản A (bỏ 5 cột): **0 nhóm / 0 dòng** xung đột. Kịch bản B (bỏ thêm 3 cột nghi ngờ): **5.291 nhóm / 20.603 dòng sau dedup** (1,97%, chủ yếu `Benign/dos/injection/xss`) | Kịch bản A không cần xử lý; nếu chốt Kịch bản B thì quyết định giữ (ghi nhận nhiễu Bayes) hay loại ở Cổng 1 |

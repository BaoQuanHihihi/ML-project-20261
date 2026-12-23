# Tiến độ

File này gồm bốn phần:

| Phần | Trả lời câu hỏi | Cập nhật khi nào |
|---|---|---|
| [Các mốc](#các-mốc) | Mỗi mốc cần xong những mục backlog nào? | Khi qua một cổng |
| [Ba cổng quyết định](#ba-cổng-quyết-định) | Điều kiện để qua mỗi cổng là gì? | Hiếm khi đổi |
| [Bảng tiến độ](#bảng-tiến-độ) | Mỗi mục backlog đã làm ở nhánh và PR nào, ai làm, ai đọc lại? | Khi merge một PR |
| [Nhật ký từng bước](#nhật-ký-từng-bước) | Ở mỗi mục backlog, nhóm đã làm gì, ra kết quả gì, còn gì mở? | Khi merge một PR |

Trạng thái của từng mục nằm ở cột *Trạng thái* trong [`backlog.md`](backlog.md), không ghi lại ở đây.

## Các mốc

| Mốc | Mục backlog cần xong | Trạng thái |
|---|---|---|
| Cổng 1 — Khóa giao thức | B01–B03 | Đã qua (trước B05, B06) |
| Cổng 2 — Phạm vi deep learning | B05–B08 | Đã qua (2026-12-20, sau B08; giữ D14) |
| Cổng 3 — Mở tập test | B09–B11 (B14, B15 làm tại cổng; B12, B13 làm sau cổng, D18; B16–B18 làm thêm sau cổng, D19, D20) | Đã qua (2026-12-22; 9 cấu hình đã chấm test; B14, B15 và B12, B13 làm sau cổng đều đã đọc lại; B16–B18 do TV1 tự duyệt) |
| Xong báo cáo | B15 | Đã có bản hoàn chỉnh (2026-12-23); còn slide trình bày |

Báo cáo nên viết dần ở mỗi cổng, không dồn tới cuối (biện pháp của R4 trong [`risks.md`](risks.md)).

## Ba cổng quyết định

### Cổng 1 — Khóa giao thức

**Điều kiện vào:**
- B01 xong: mọi câu hỏi Q1–Q8 trong `src/eda.py` đã có trả lời, số liệu đã chép sang `decisions.md`.
- B02 và B03 xong. Nếu B03 phát hiện rò rỉ thì sửa `drop_columns`, rồi chạy lại B02 và B03.
- Các quyết định #1–#4 đã chốt trong [`decisions.md`](decisions.md).
- `configs/protocol.yaml` không còn `TBD`, checksum đã ghi, các file đã có trên Drive chung.
- `pytest` pass.

**Đầu ra:**
- Khóa giao thức.
- Từ đây, sửa giao thức phải được cả nhóm đồng ý (xem [`evaluation_protocol.md`](evaluation_protocol.md) §1).

### Cổng 2 — Phạm vi deep learning

- **Câu hỏi:** đầu tư thêm cho MLP như tinh chỉnh sâu hơn, kỹ thuật cho lớp hiếm... hay dừng ở MLP cơ bản?
- **Đã quyết trước:** dừng ở **MLP cơ bản**, không đầu tư thêm (xem [`decisions.md`](decisions.md) D14, trong đó có định nghĩa MLP cơ bản).
- **Cổng 2 còn dùng để:** xác nhận B05–B08 đã xong và đạt Definition of Done, trước khi dồn sức cho các mục trước Cổng 3.
- **Đầu vào:** kết quả B05–B08 trên val (mean ± std, recall lớp hiếm, thời gian).
- **Đầu ra:** ghi kết quả kiểm tra vào [nhật ký từng bước](#nhật-ký-từng-bước). Chỉ khi nhóm muốn đổi D14 mới thêm mục mới vào `decisions.md`.
- Ngoài phạm vi: CNN, LSTM (xem `decisions.md` D02).

### Cổng 3 — Mở tập test một lần và đóng băng thí nghiệm

- **Điều kiện vào:** mọi cấu hình cuối (mô hình × tập đặc trưng) đã commit, đạt Definition of Done (xem [`workflow.md`](workflow.md) §4) và được liệt kê trước khi mở test.
- **Cách làm:**
  1. Tạo một commit đặt `test_set_open: true`.
  2. Chạy mỗi cấu hình cuối bằng `python -m src.experiment <tên config> --test`, **mỗi cấu hình đúng một lần**. Mô hình vẫn train trên train, không gộp val (D13).
- **Sau Cổng 3:**
  - Không sửa mô hình, siêu tham số hay tập đặc trưng dựa trên kết quả test.
  - Phân tích làm thêm phải ghi rõ là "sau khi xem test".

## Bảng tiến độ

Mỗi mục backlog một dòng. Cột *Người làm* và *Người đọc lại* ghi theo commit thực tế, có thể khác phân công trong `backlog.md`.

| Mục | Nhánh | PR | Người làm | Người đọc lại | Kết quả chính |
|---|---|---|---|---|---|
| Dựng khung | `chore/project-scaffold` | #1 | TV1 | Không có review trên PR | Code nền, config, docs, D01–D14 |
| B01 | `feat/b01-eda` | #2 | TV2 | TV1 | Trả lời Q1–Q8; chốt D09, D10, D13 và 5 cột của D11 |
| B02 (lần 1) | `feat/b02-prepare` | #3 | TV1 | Không có review trên PR; TV1 tự đóng mục | 2.477.944 dòng, 39 đặc trưng, thêm `dup_count` |
| B02 (lần 2) | `feat/b02-data-repair` | #5 | TV1 | TV2 | Sửa lỗi nProbe (D15), bỏ 11 cột: 1.038.096 dòng, 33 đặc trưng |
| B03 (lần 1) | `feat/b03-leakage-check` | #4 (đóng, không merge) | TV4 | — | Cây sâu 3 đạt 0,2820 trên B02 lần 1; không dùng 3 cột nghi vấn |
| B03 (lần 2) | `feat/b03-leakage-check` | #6 | TV4 | TV2 | Chạy lại trên B02 lần 2: cây sâu 3 đạt 0,2989; không thấy rò rỉ nhãn |
| B04 | `feat/b04-tuning` | — | TV1 | Cả nhóm | Công cụ `python -m src.tune`: lưới hoặc random search trên val, một seed |
| B05 | `feat/b05-logreg` | #13 | TV2 (code), TV1 (chạy) | TV4 (không có review trên PR #13; TV4 xác nhận đã đọc) | LR, C = 10, `log1p` cả 33 cột: val macro-F1 0,5128 ± 0,0000 |
| B06 | `feat/b06-random-forest` | #12 | TV4 | TV1 | RF tinh chỉnh 20 lần thử; 5 seed đạt val macro-F1 0,7708 ± 0,0020 |
| B07 | `feat/b07-lgbm` | #14 | TV3 | TV2 (chưa có review trên PR #14; TV2 xác nhận đã đọc) | LightGBM tinh chỉnh 20 lần thử, không trọng số lớp; 5 seed đạt val macro-F1 0,7879 ± 0,0021 |
| B08 | `feat/b08-mlp` | #15 | TV3 | TV1 (chưa có review trên PR #15; TV1 xác nhận đã đọc) | MLP cơ bản tinh chỉnh 20 lần thử, không trọng số lớp; 5 seed đạt val macro-F1 0,7406 ± 0,0085 |
| B09 | `feat/b09-class-weight` | #20 | TV1 | TV4 (chưa có review trên PR #20; TV4 xác nhận đã đọc) | `balanced` / `balanced_sqrt` trên RF, LightGBM, LR, giữ params: LightGBM 0,7762 / 0,7807 (mốc 0,7879), RF 0,7580 / 0,7711 (mốc 0,7708), LR 0,4132 / 0,5416 (mốc 0,5111); giữ không trọng số (D17) |
| B10 | `feat/b10-shap` | #16 | TV2 | TV3 (chưa có review trên PR #16; TV3 xác nhận đã đọc) | TreeSHAP + đường cong top-k trên LightGBM 33 cột (Spearman 0,9912) và đối chứng 29 cột bỏ dấu vân tay (0,7787 ± 0,0026); TV1 chốt `k* = 8` (0,7762 ± 0,0042, D16) |
| B11 | `feat/b11-topk` | #17 | TV3 | TV1 (chưa có review trên PR #17; TV1 xác nhận đã đọc) | Top-8 (D16), giữ siêu tham số (D12): LightGBM 0,7762 (-0,0117), RF 0,7585 (-0,0123), MLP 0,7089 (-0,0317), LR 0,3071 (-0,2040); train nhanh hơn ở cả 4 mô hình, infer LightGBM chậm gần gấp đôi |
| B14 | `feat/b15-test-eval` | #21 | TV1 | TV4 (chưa có review trên PR #21; TV4 xác nhận đã đọc) | `python -m src.summarize`: bảng mean ± std từ `runs/` |
| B15 | `feat/b15-test-eval` | #21 | TV1 | TV2 (chưa có review trên PR #21; TV2 xác nhận đã đọc) | Test macro-F1: LightGBM 0,7682, RF 0,7503, MLP 0,7243, LR 0,5099 (33 cột); RF 0,7433, LightGBM 0,7482, MLP 0,6876, LR 0,3037 (top-8); LightGBM 29 cột 0,7519 |
| B12 | `feat/b12-b13-analysis` | #23 | TV1 | TV4 (chưa có review trên PR #23; TV4 xác nhận đã đọc) | Sau khi xem test, chỉ train/val: TreeSHAP và gain gần giống nhau (Spearman 0,9218, top-8 chung 7/8 cột), nhưng LightGBM top-8 theo gain chỉ đạt 0,7498 ± 0,0023 (SHAP 0,7762); giữ D16 |
| B13 | `feat/b12-b13-analysis` | #23 | TV1 | TV3 (chưa có review trên PR #23; TV3 xác nhận đã đọc) | Sau khi xem test, chỉ train/val: `scanning`→`Benign` 37,1% (sát ranh giới), `dos`→`xss` 33,0% (dòng trùng khác nhãn); `mitm` gần như không cần dấu vết throughput |
| B16 | `feat/cv-rf-lgbm` | #24 | TV1 | — (TV1 tự duyệt) | Sau khi xem test, chỉ train + val: CV 5 phần, LightGBM 0,7888 ± 0,0129, RF 0,7682 ± 0,0092, LightGBM cao hơn 5/5 lượt; không đổi cấu hình cuối (D19) |
| B17 | `feat/scalability-robustness` | #25 | TV1 | — (TV1 tự duyệt) | Sau khi xem test, chỉ train/val: từ 10% lên 100% train, val macro-F1 LightGBM 0,7062 → 0,7879, RF 0,6782 → 0,7708, MLP 0,6621 → 0,7471; chênh train − val ở 100%: RF 0,1121, LightGBM 0,0679, MLP 0,0197 (D20) |
| B18 | `feat/scalability-robustness` | #25 | TV1 | — (TV1 tự duyệt) | Sau khi xem test, chỉ val, không train lại: nhiễu 20% làm LightGBM / RF / MLP mất 0,1227 / 0,0933 / 0,0514; thiếu 20% làm mất 0,1793 / 0,1893 / 0,3019 (D20) |

## Nhật ký từng bước

Ghi lại **những gì đã làm** ở từng mục backlog, để người không tham gia vẫn nắm được mà không cần họp. Mục mới nhất ở trên cùng.

- Số liệu chi tiết nằm ở [`decisions.md`](decisions.md) và [`experiment_log.md`](experiment_log.md); ở đây chỉ tóm tắt và trỏ tới đó.
- Một mục làm nhiều lần (ví dụ chạy lại sau khi đổi giao thức) thì ghi từng lần, nói rõ vì sao phải làm lại.
- Những gì git không cho biết thì ghi "TBD — cần duyệt", không đoán.

<!-- Mẫu: chép khối dưới đây, bỏ dấu comment
### Bxx — <tên ngắn>

**Nhánh / PR:** `<nhánh>` · #N · commit `abc1234`…
**Người làm:** TVx · **Người đọc lại:** TVy

**Đã làm:**
- …

**Kết quả:** … (chi tiết: Dxx, run trong experiment_log)

**Còn mở / chuyển cho mục sau:**
- …
-->

### B18 — Robustness khi val bị nhiễu hoặc thiếu

**Nhánh / PR:** `feat/scalability-robustness` · #25 · commit `45ca3d6`, `cb66d4c`
**Người làm:** TV1 · **Người đọc lại:** — (TV1 tự duyệt)

**Làm sau khi xem test:** không dùng để đổi cấu hình cuối (D20). Không train lại, không đọc tập test.

**Đã làm:**
- Viết `src/robustness.py` và `src/saved_models.py`: nạp 15 mô hình 33 cột đã lưu ở B15, làm hỏng bản sao của val trong bộ nhớ rồi dự đoán lại. Cách làm hỏng và danh sách cột ở D20.
- Kiểm tra mức 0% trước: khớp mốc val ở **15/15** mô hình. RF so với lượt train lại ở mốc 100% của B17.
- Thêm test: cột mã không bị nhiễu, val gốc không bị sửa, không yêu cầu tập test, không đọc file điểm test, mức 0% lệch thì dừng, run hỏng bị từ chối.

**Kết quả đo được** (run `20261222-2138_robustness_45ca3d6`; macro-F1 val, trung bình ± std qua 5 seed, trong ngoặc là mức giảm so với 0%):

| Mức | RF | LightGBM | MLP |
|---|---:|---:|---:|
| 0% | 0,7708 ± 0,0013 | 0,7879 ± 0,0021 | 0,7471 ± 0,0064 |
| Nhiễu 5% | 0,7303 ± 0,0050 (-0,0406) | 0,7240 ± 0,0022 (-0,0639) | 0,7435 ± 0,0052 (-0,0036) |
| Nhiễu 10% | 0,7109 ± 0,0042 (-0,0599) | 0,6978 ± 0,0021 (-0,0901) | 0,7315 ± 0,0065 (-0,0156) |
| Nhiễu 20% | 0,6776 ± 0,0048 (-0,0933) | 0,6652 ± 0,0054 (-0,1227) | 0,6957 ± 0,0127 (-0,0514) |
| Thiếu 5% | 0,7393 ± 0,0031 (-0,0316) | 0,7481 ± 0,0017 (-0,0398) | 0,6452 ± 0,0054 (-0,1019) |
| Thiếu 10% | 0,6992 ± 0,0079 (-0,0716) | 0,7082 ± 0,0088 (-0,0797) | 0,5659 ± 0,0119 (-0,1812) |
| Thiếu 20% | 0,5816 ± 0,0082 (-0,1893) | 0,6086 ± 0,0016 (-0,1793) | 0,4452 ± 0,0090 (-0,3019) |

- **Khi có nhiễu, thứ hạng đảo lại:** MLP > RF > LightGBM ở cả ba mức, đúng ở 5/5 seed. Riêng RF và LightGBM ở nhiễu 5% cách nhau ít, có seed chỉ hơn 0,00002.
- **Khi thiếu dữ liệu, thứ hạng giữ nguyên:** LightGBM > RF > MLP ở cả ba mức, 5/5 seed. MLP mất nhiều nhất.
- **Phần giảm do nhiễu của hai mô hình cây tập trung ở `mitm`:** F1 lớp này ở nhiễu 20% còn 31,1% (RF, từ 79,9%) và 28,4% (LightGBM, từ 79,6%), chiếm 52% và 42% mức giảm macro-F1. MLP còn 60,9% (từ 75,0%).
- **Khi thiếu 20%,** F1 giảm mạnh ở các lớp ít dòng: `backdoor` giảm 39–53 điểm, `ransomware` 33–47 điểm.
- Không phải lớp nào cũng giảm: ở nhiễu 5%, F1 `dos` của RF tăng 2,1 điểm (35,2% → 37,3%).

**Tỷ lệ ô thật sự đổi giá trị** (tính trên 33 cột): nhiễu 5 / 10 / 20% đổi 24 / 27 / 30% số ô; thiếu 5 / 10 / 20% đổi 2,6 / 5,3 / 10,5%. Nhiễu gần như không đụng tới cột có số đếm nhỏ (nhiễu 5% chỉ đổi 10,5% ô `IN_PKTS`, vì làm tròn) nhưng đổi 97% ô `IN_BYTES`. Vì vậy không so mức nhiễu với mức thiếu cùng phần trăm. Chi tiết: `changed_cells.csv`.

**Giả thuyết, chưa kiểm chứng:**
- Cây chia theo ngưỡng chính xác trên các giá trị lặp lại nhiều lần, nên lệch nhỏ cũng có thể đẩy dòng sang nhánh khác; MLP dùng hàm trơn trên giá trị đã `log1p` nên ít đổi khi lệch vài phần trăm.
- Khi thay một ô bằng trung vị, đầu vào đổi nhiều và tạo tổ hợp cột chưa có trong train. MLP cộng mọi cột vào từng nơ-ron nên có thể bị ảnh hưởng nhiều hơn cây.

**Còn mở / chuyển cho mục sau:**
- Báo cáo: chỉ nói về nhiễu và thiếu nhân tạo như định nghĩa ở D20; không suy ra độ bền trong mạng thật.

### B17 — Scalability và điểm train so với val

**Nhánh / PR:** `feat/scalability-robustness` · #25 · commit `45ca3d6`, `cb66d4c`
**Người làm:** TV1 · **Người đọc lại:** — (TV1 tự duyệt)

**Làm sau khi xem test:** không dùng để đổi cấu hình cuối (D20). Chỉ dùng train và val, không đọc tập test.

**Đã làm:**
- Viết `src/scalability.py` và `src/model_worker.py`: 3 mô hình × 5 seed × 4 cỡ = 60 lượt train, chạy lần lượt trên cùng máy (Apple M4).
- Thêm test: mẫu lồng nhau, phân tầng đúng, cỡ 100% đúng bằng tập train cũ, ba mô hình dùng cùng dòng, không nạp test.

**Số dòng train từng lớp** (giống nhau ở mọi seed):

| Cỡ | Tổng | `Benign` | `scanning` | `xss` | `ddos` | `password` | `dos` | `injection` | `backdoor` | `mitm` | `ransomware` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | 62.287 | 16.597 | 1.431 | 12.344 | 12.964 | 10.226 | 470 | 8.006 | 7 | 208 | 34 |
| 25% | 155.713 | 41.492 | 3.578 | 30.859 | 32.409 | 25.565 | 1.174 | 20.014 | 18 | 520 | 84 |
| 50% | 311.427 | 82.985 | 7.156 | 61.718 | 64.818 | 51.130 | 2.348 | 40.028 | 36 | 1.040 | 168 |
| 100% | 622.857 | 165.970 | 14.312 | 123.437 | 129.637 | 102.259 | 4.697 | 80.057 | 73 | 2.080 | 335 |

**Kết quả đo được** (run `20261222-2101_scalability_45ca3d6`; trung bình ± std qua 5 seed):

| Cỡ | RF | LightGBM | MLP | Train RF (s) | Train LightGBM (s) | Train MLP (s) |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 0,6782 ± 0,0308 | 0,7062 ± 0,0189 | 0,6621 ± 0,0201 | 1,1 | 65,1 | 6,9 |
| 25% | 0,7354 ± 0,0100 | 0,7577 ± 0,0049 | 0,7015 ± 0,0155 | 3,4 | 72,8 | 9,6 |
| 50% | 0,7584 ± 0,0053 | 0,7797 ± 0,0031 | 0,7290 ± 0,0085 | 9,1 | 72,4 | 14,3 |
| 100% | 0,7708 ± 0,0013 | 0,7879 ± 0,0021 | 0,7471 ± 0,0064 | 15,6 | 83,4 | 34,2 |

Macro-F1 train, val và chênh lệch ở mốc 100%:

| Mô hình | Train | Val | Train − val |
|---|---:|---:|---:|
| RF | 0,8829 ± 0,0010 | 0,7708 ± 0,0013 | 0,1121 ± 0,0018 |
| LightGBM | 0,8558 ± 0,0048 | 0,7879 ± 0,0021 | 0,0679 ± 0,0061 |
| MLP | 0,7668 ± 0,0088 | 0,7471 ± 0,0064 | 0,0197 ± 0,0042 |

F1 val của `dos` và `backdoor` (%, trung bình ± std):

| Cỡ | `dos` RF | `dos` LightGBM | `dos` MLP | `backdoor` RF | `backdoor` LightGBM | `backdoor` MLP |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 39,7 ± 0,3 | 40,9 ± 0,6 | 32,8 ± 4,4 | 31,7 ± 25,9 | 49,5 ± 17,1 | 39,6 ± 22,9 |
| 25% | 39,9 ± 0,8 | 42,8 ± 0,6 | 36,9 ± 4,9 | 65,4 ± 7,9 | 74,2 ± 4,9 | 66,6 ± 11,2 |
| 50% | 38,8 ± 0,9 | 43,5 ± 0,8 | 40,6 ± 4,0 | 75,6 ± 4,6 | 82,6 ± 2,7 | 77,6 ± 2,8 |
| 100% | 35,2 ± 0,2 | 43,7 ± 0,1 | 42,1 ± 2,3 | 78,8 ± 1,2 | 81,0 ± 1,8 | 77,5 ± 3,5 |

- Bước 50% → 100% vẫn làm val macro-F1 tăng: MLP +0,0181, RF +0,0124, LightGBM +0,0082. Mức tăng nhỏ dần ở cả ba mô hình.
- LightGBM cao hơn RF ở cả 20 cặp seed × cỡ. RF cao hơn MLP ở 18/20 cặp; hai ngoại lệ đều ở cỡ 10%.
- Từ 10% lên 100%, phần lớn mức tăng macro-F1 đến từ `backdoor` và `ransomware`: 77% ở RF, 65% ở MLP, 64% ở LightGBM.
- **Trái kỳ vọng:** F1 `dos` của RF giảm khi có thêm dữ liệu, từ 39,9% (cỡ 25%) xuống 35,2% (cỡ 100%). F1 `backdoor` của LightGBM và MLP không tăng ở bước 50% → 100%, nhưng lớp này chỉ có 25 dòng val.
- RF chênh train − val nhiều nhất nhưng điểm val vẫn trên MLP; chênh lệch lớn không đồng nghĩa điểm val thấp.
- Thời gian train LightGBM gần như không giảm theo cỡ (65 s ở 10%, 83 s ở 100%). RF seed 4 ở cỡ 50% mất 21,0 s so với khoảng 6 s ở các seed khác, có thể do máy bận, nên thời gian chỉ nên đọc ở mức xấp xỉ.
- Không lượt nào chạm trần `n_estimators` hoặc `max_epochs`.

**Đối chiếu mốc 100%:**

| Mô hình | Mốc val cũ (D18, máy Windows) | Chạy lại trên máy này | Mô hình B15 (cùng máy này) |
|---|---:|---:|---|
| RF | 0,7708 ± 0,0020 | 0,7708 ± 0,0013 | không ghi điểm val; khớp khi chấm lại ở B18, 5/5 seed |
| LightGBM | 0,7879 ± 0,0021 | 0,7879 ± 0,0021, khớp 5/5 seed | khớp 5/5 seed |
| MLP | 0,7406 ± 0,0085 | 0,7471 ± 0,0064 | khớp 5/5 seed |

RF lệch từng seed tối đa 0,0024 và MLP tối đa 0,0171 so với mốc cũ, vì mốc cũ train trên máy khác (MLP: CPU, ở đây là GPU MPS).

**Giả thuyết, chưa kiểm chứng:**
- F1 `dos` của RF giảm có thể vì nhiều dòng `dos` trùng hệt đặc trưng với `xss` (B13): càng nhiều dữ liệu, các lá trộn hai lớp càng nghiêng về `xss` vì lớp này đông hơn.
- LightGBM train lâu ở cỡ nhỏ có thể vì mỗi vòng đều phải chấm trên toàn bộ val để dừng sớm.

**Hạn chế:** xem D20. Quan trọng nhất: điểm val của LightGBM và MLP hơi lạc quan do dừng sớm trên val, và ở cỡ nhỏ MLP còn có ít bước cập nhật hơn.

### B16 — Cross-validation RF và LightGBM

**Nhánh / PR:** `feat/cv-rf-lgbm` · #24 · commit `125d253`, `3838987`
**Người làm:** TV1 · **Người đọc lại:** — (TV1 tự duyệt)

**Làm sau khi xem test:** chỉ để kiểm tra độ ổn định theo cách chia, không đổi cấu hình cuối (D19). Chỉ dùng train và val gộp lại, không lấy tập test.

**Đã làm:**
- Viết `src/cross_validate.py`: 5 phần phân tầng (`random_state` = 42), hai mô hình dùng đúng cùng các phần, seed mô hình 0, siêu tham số giữ nguyên. LightGBM chạy cố định 128 vòng, không dừng sớm.
- Thêm test: các phần không trùng dòng, mỗi dòng được chấm đúng một lần, không nạp test, LightGBM không dừng sớm.

**Kết quả** (run `20261222-2005_cv_125d253`):

| Lượt | RF | LightGBM | LightGBM − RF |
|---|---:|---:|---:|
| 1 | 0,7550 | 0,7684 | +0,0134 |
| 2 | 0,7697 | 0,7964 | +0,0267 |
| 3 | 0,7649 | 0,7899 | +0,0250 |
| 4 | 0,7717 | 0,7870 | +0,0153 |
| 5 | 0,7798 | 0,8025 | +0,0226 |
| **Trung bình ± std** | **0,7682 ± 0,0092** | **0,7888 ± 0,0129** | **+0,0206 ± 0,0059** |

F1 từng lớp (%, trung bình ± std qua 5 lượt; cột cuối là số lượt LightGBM cao hơn):

| Lớp | RF | LightGBM | Hiệu (điểm %) | LightGBM cao hơn |
|---|---:|---:|---:|---:|
| `Benign` | 94,6 ± 0,1 | 94,8 ± 0,1 | +0,2 | 5/5 |
| `scanning` | 58,3 ± 0,9 | 60,7 ± 0,5 | +2,4 | 5/5 |
| `xss` | 83,8 ± 0,2 | 83,8 ± 0,1 | -0,03 | 2/5 |
| `ddos` | 97,0 ± 0,0 | 97,2 ± 0,0 | +0,2 | 5/5 |
| `password` | 83,6 ± 0,1 | 83,3 ± 0,1 | -0,3 | 0/5 |
| `dos` | 34,2 ± 0,8 | 44,7 ± 0,8 | +10,6 | 5/5 |
| `injection` | 74,2 ± 0,3 | 74,3 ± 0,2 | +0,1 | 4/5 |
| `backdoor` | 78,0 ± 6,6 | 81,2 ± 11,9 | +3,2 | 4/5 |
| `mitm` | 80,2 ± 1,9 | 78,4 ± 1,0 | -1,8 | 0/5 |
| `ransomware` | 84,3 ± 4,2 | 90,4 ± 2,9 | +6,1 | 5/5 |

- LightGBM cao hơn RF ở cả 5 lượt, nên việc LightGBM hơn RF ở B07 và B15 không phải chỉ do cách chia cũ. Mới kiểm tra trên 5 cách chia của cùng một bộ dữ liệu.
- Khoảng một nửa hiệu macro-F1 (0,0106 trong 0,0206) đến từ `dos`, tiếp theo là `ransomware` (0,0061). Ở các lớp lớn, hai mô hình gần như ngang nhau.
- RF có F1 cao hơn ở `mitm` và `password` trong cả 5 lượt.
- Độ lệch chuẩn theo cách chia (0,0092 và 0,0129) lớn hơn nhiều so với theo seed (0,0020 và 0,0021 trên val). Báo cáo chỉ ghi std theo seed thì sẽ đánh giá thấp độ bất định.
- Thời gian train mỗi lượt: RF 17,9 ± 0,6 s, LightGBM 48,2 ± 1,4 s.

**Còn mở / chuyển cho mục sau:**
- Báo cáo: nêu các hạn chế ở D19 (siêu tham số và số 128 chọn trên val cũ, `backdoor` 19–20 dòng mỗi phần, các lượt không độc lập).

### B13 — Phân tích lỗi trên val

**Nhánh / PR:** `feat/b12-b13-analysis` (chung với B12) · #23 · commit `66914fe`, `76084b1`, `2a40bd5`
**Người làm:** TV1 (nhận thay TV4) · **Người đọc lại:** TV3 (chưa có review trên PR #23; TV3 xác nhận đã đọc)

**Làm sau khi xem test:** chỉ dùng train/val, không đổi mô hình cuối (D18). Cách diễn giải có thể đã bị ảnh hưởng vì nhóm biết kết quả test; báo cáo cần ghi rõ điều này.

**Đã làm:** thêm `python -m src.error_analysis`: nạp lại 5 booster LightGBM 33 cột (`20261221-1751_lgbm_c683a59`), dự đoán lại val (ra đúng confusion matrix đã lưu), rồi so với confusion matrix của RF, MLP, LR, LightGBM top-8, LightGBM 29 cột và hai bản trọng số lớp B09.

**Kết quả** (LightGBM 33 cột, cộng dồn 5 seed). *Bản trùng* là dòng train giống hệt cả 33 đặc trưng nhưng mang nhãn bị đoán:

| Thật → đoán | Tỷ lệ của lớp thật | Dòng nhầm có bản trùng | Dòng đúng có bản trùng | Nhãn thật đứng thứ hai |
|---|---:|---:|---:|---:|
| `scanning` → `Benign` | 37,1% | 0,4% | 0,0% | 94,9% |
| `dos` → `xss` | 33,0% | 61,0% | 19,6% | 38,1% |
| `injection` → `xss` | 17,4% | 4,9% | 0,0% | 66,8% |
| `password` → `xss` | 11,0% | 1,3% | 0,0% | 55,6% |
| `injection` → `password` | 10,5% | 0,0% | 0,0% | 72,3% |
| `mitm` → `dos` | 10,0% | 51,9% | 0,5% | 9,8% |
| `mitm` → `xss` | 6,5% | 65,5% | 0,5% | 2,2% |

- **DoS ↔ DDoS hầu như không nhầm:** `dos`→`ddos` 1,7%, `ddos`→`dos` 0,3%.
- **`dos` và `mitm`: lỗi chủ yếu do dữ liệu.** 78,1% số lỗi của `dos` và 59,2% của `mitm` nằm ở dòng xung đột nhãn (D15). Ở dòng không xung đột, recall là 76,0% (`dos`) và 87,3% (`mitm`); ở dòng xung đột chỉ còn 33,5% và 7,3%. Với 33 đặc trưng hiện có, đổi mô hình không tách được các dòng này.
- **`scanning` ↔ `Benign`: lỗi sát ranh giới.** Gần như không có bản trùng, và nhãn thật thường đứng thứ hai. Trọng số lớp `balanced` (B09) giảm `scanning`→`Benign` từ 37,1% còn 6,7%, nhưng precision `scanning` giảm từ 63,6% còn 49,4%: hai lớp chồng lấn và trọng số chỉ dời ranh giới.
- **`injection`, `xss`, `password`: nhiều lỗi nhất về số dòng.** Nhầm lẫn giữa ba lớp này chiếm 62% tổng số lỗi trên val; bản trùng rất ít (≤ 4,9%) nên đây là chồng lấn, không phải trùng hệt.
- **Các mô hình khác nhầm giống vậy:** RF gần như trùng với LightGBM (`scanning`→`Benign` 41,7%, `dos`→`xss` 31,2%). LR đẩy hầu hết `dos` về `Benign` (83,5%). LightGBM top-8 tăng `dos`→`xss` lên 49,1%.
- **`mitm` không được nhận ra nhờ dấu vết throughput (câu hỏi từ D11):** 267/693 dòng `mitm` val lệch quy tắc throughput = `IN_BYTES` × 8000 và có recall 99,9%; các dòng còn lại 57,7%, hoặc 76,4% nếu bỏ dòng xung đột nhãn. Nhưng khôi phục quy tắc thì recall vẫn cao: 97,9% khi sửa throughput, 92,1% khi sửa `IN_BYTES`. Đối chứng thay từng cột bằng trung vị của `Benign` cùng dấu vết: `IN_BYTES` làm recall còn 8,2%, `SHORTEST_FLOW_PKT` 57,6%, các cột khác ≥ 99,0%.
- **Cột đã sửa lỗi nProbe (D15):** ở dòng có `IN_BYTES` đúng bằng cận dưới, recall `password` là 59,5% so với 83,4% ở các dòng khác, nhưng phần lớn do xung đột nhãn: bỏ dòng xung đột thì còn 80,6% so với 83,4%. `xss`, lớp mà phép sửa không đụng tới, cũng chênh tương tự (83,7% so với 91,2%). Vì vậy không thấy dấu hiệu phép sửa tự gây ra lỗi.

**Giới hạn:**
- Dữ liệu đã xử lý không ghi dòng nào từng được sửa ở D15, nên chỉ kiểm tra được qua dấu vết. Dòng có `FLOW_DURATION_MILLISECONDS` được khôi phục không để lại dấu vết, nên chưa kiểm tra được.
- Phép thay từng cột giữ nguyên các cột khác nên có thể tạo ra dòng không có thật; nó cho biết mô hình dựa vào cột nào, không cho biết nguyên nhân trong mạng thật.
- `backdoor` chỉ có 25 dòng val, không đủ để kết luận về cặp lớp.

**Còn mở / chuyển cho mục sau:**
- Báo cáo: nêu trần do dữ liệu của `dos` và `mitm`, và nói rõ B12, B13 làm sau khi xem test.
- TV3 đã đọc lại; B13 chuyển sang *Xong*. Cả 15 mục backlog đã xong, việc còn lại là viết báo cáo.

### B12 — TreeSHAP và gain importance

**Nhánh / PR:** `feat/b12-b13-analysis` (chung với B13) · #23 · commit `823adba`, `498f498`
**Người làm:** TV1 (nhận thay TV2) · **Người đọc lại:** TV4 (chưa có review trên PR #23; TV4 xác nhận đã đọc)

**Làm sau khi xem test:** chỉ dùng train/val, không đổi mô hình cuối (D18).

**Đã làm:**
- Thêm `python -m src.gain_ranking`: lấy SHAP từ run B10 và gain từ đúng 5 booster mà run đó đã giải thích, nên hai thứ hạng nói về cùng một mô hình. Gain chuẩn hóa theo từng seed vì mỗi seed dừng ở số vòng khác nhau.
- Chạy đối chứng LightGBM với top-8 theo gain (`configs/b12/lgbm_gain_top8.yaml`, 5 seed, val, giữ siêu tham số).

**Kết quả:** hai cách xếp hạng **khác ít**: Spearman 0,9218, Kendall 0,7576; top-8 chung 7/8 cột.

| Đặc trưng | Hạng SHAP | Hạng gain | Tỷ trọng SHAP | Tỷ trọng gain |
|---|---:|---:|---:|---:|
| `L7_PROTO` | 1 | 6 | 12,7% | 4,7% |
| `TCP_WIN_MAX_OUT` | 2 | 2 | 9,5% | 14,3% |
| `TCP_WIN_MAX_IN` | 3 | 1 | 7,9% | 21,5% |
| `LONGEST_FLOW_PKT` | 4 | 5 | 6,9% | 6,6% |
| `IN_BYTES` | 5 | 4 | 6,2% | 6,6% |
| `FLOW_DURATION_MILLISECONDS` | 6 | 11 | 6,0% | 2,6% |
| `RETRANSMITTED_OUT_PKTS` | 7 | 3 | 4,0% | 10,7% |
| `OUT_BYTES` | 8 | 7 | 3,9% | 4,4% |
| `TCP_FLAGS` | 12 | 8 | 3,2% | 3,0% |

- **Gain dồn vào ít cột hơn:** hai cột cửa sổ TCP chiếm 35,8% gain nhưng chỉ 17,5% SHAP. Nếu chỉ nhìn gain thì dễ đánh giá quá cao mức phụ thuộc vào dấu vân tay (D11, D16).
- **Không phải do mẫu cân bằng của B10:** tính lại SHAP theo tỷ lệ lớp thật của train, Spearman với gain gần như không đổi (0,9251).
- **Một phần do gain dồn vào các vòng đầu:** 10 vòng boosting đầu chiếm 66,3% tổng gain. Bỏ các vòng này, Spearman từng seed tăng từ 0,9240 lên 0,9574. Phần chênh còn lại chưa giải thích được.
- **Chọn theo gain thì sao:** top-8 theo gain đạt val macro-F1 0,7498 ± 0,0023, top-8 theo SHAP 0,7762 ± 0,0042 (-0,0265); cả 5 seed đều thấp hơn seed thấp nhất của top-8 SHAP. Mất nhiều nhất ở `injection` (recall 66,4% → 57,4%), `scanning` (56,6% → 48,4%) và `password` (81,2% → 76,7%). Vậy thứ hạng tổng thể gần giống nhau, nhưng ở k = 8, thay `FLOW_DURATION_MILLISECONDS` bằng `TCP_FLAGS` làm mất đáng kể. Lưu ý: hai lượt chạy trên hai máy và khác cả thứ tự cột, nhưng mốc LightGBM 33 cột từng ra cùng điểm trên nhiều máy (B07, B10, B11).

**Còn mở / chuyển cho mục sau:**
- Giữ nguyên D16: tập top-8 đã chốt trước khi mở test, và kết quả này trên val ủng hộ lựa chọn đó.
- TV4 đã đọc lại; B12 chuyển sang *Xong*.

### B15 — Đánh giá test

**Nhánh / PR:** `feat/b15-test-eval` · #21 · commit `4751716` (D18), `e9da166` (mở test), `8793254`, `92e7c4d`, `e5a1e42` (D15)
**Người làm:** TV1 · **Người đọc lại:** TV2 (chưa có review trên PR #21; TV2 xác nhận đã đọc)

**Đã làm:**
- Chốt D18: 9 cấu hình cuối, liệt kê trước khi mở test; B12, B13 hoãn sang sau Cổng 3.
- Mở test bằng một commit riêng, chạy nối tiếp 9 cấu hình trên cùng máy, cùng commit `e9da166`, 5 seed, train trên train (không gộp val, D13).
- Lượt MLP 33 cột đầu tiên segfault trước khi chấm test (xung đột OpenMP trên macOS); chạy lại cùng commit với `OMP_NUM_THREADS=1`. Lượt MLP top-8 cũng dùng biến này.

**Kết quả** (5 seed; mốc val theo D18):

| Mô hình | Số cột | Val macro-F1 | Test macro-F1 | Test − val | Train (s/seed) | Infer (s/seed) |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 33 | 0,7879 ± 0,0021 | **0,7682 ± 0,0020** | -0,0197 | 86,5 ± 8,7 | 3,89 ± 0,85 |
| RF | 33 | 0,7708 ± 0,0020 | 0,7503 ± 0,0025 | -0,0205 | 14,8 ± 2,3 | 0,27 ± 0,03 |
| MLP | 33 | 0,7406 ± 0,0085 | 0,7243 ± 0,0040 | -0,0163 | 32,1 ± 9,5 | 0,20 ± 0,01 |
| LR | 33 | 0,5111 ± 0,0000 | 0,5099 ± 0,0000 | -0,0012 | 16,4 ± 0,2 | 0,04 ± 0,01 |
| LightGBM, bỏ dấu vân tay | 29 | 0,7787 ± 0,0026 | 0,7519 ± 0,0032 | -0,0268 | 94,8 ± 41,7 | 5,69 ± 5,50 |
| LightGBM | 8 | 0,7762 ± 0,0042 | 0,7482 ± 0,0026 | -0,0281 | 106,8 ± 21,0 | 7,64 ± 3,01 |
| RF | 8 | 0,7585 ± 0,0013 | 0,7433 ± 0,0020 | -0,0151 | 4,6 ± 0,1 | 0,22 ± 0,01 |
| MLP | 8 | 0,7089 ± 0,0055 | 0,6876 ± 0,0118 | -0,0213 | 18,1 ± 3,4 | 0,17 ± 0,01 |
| LR | 8 | 0,3071 ± 0,0000 | 0,3037 ± 0,0000 | -0,0034 | 5,6 ± 0,0 | 0,01 ± 0,00 |

- **Câu hỏi 1 (LightGBM có vượt các mô hình khác không):** có. LightGBM 33 cột hơn RF 0,0179, MLP 0,0439, LR 0,2583; thứ hạng giống trên val.
- **Câu hỏi 2 (top-8 có giữ macro-F1 và giảm thời gian không):** tùy mô hình. So với 33 cột trên test: RF mất 0,0070 và train nhanh hơn 69%; LightGBM mất 0,0200 mà không nhanh hơn (train +23%, infer +96%); MLP mất 0,0367; LR mất 0,2062.
- **Dấu vân tay (TTL, cửa sổ TCP):** bỏ 4 cột làm LightGBM mất 0,0163 trên test (val: 0,0092), chỉ còn ngang RF 33 cột.
- **Vì sao test thấp hơn val:** với LightGBM và RF 33 cột, gần hết mức giảm đến từ F1 của `backdoor` (khoảng -16 điểm) và `ransomware` (-3 đến -4 điểm); các lớp khác lệch không quá 2 điểm. `backdoor` chỉ có 24 dòng test, mỗi dòng ứng với 4,2 điểm recall.

**Lưu ý khi viết báo cáo:**
- Độ lệch chuẩn chỉ phản ánh seed của mô hình, không phản ánh việc test có ít dòng lớp hiếm. Chênh lệch nhỏ (ví dụ LightGBM top-8 và RF top-8, 0,0049) không nên coi là khác biệt chắc chắn.
- Nêu hạn chế về nhãn: 1,92% số dòng có 33 đặc trưng giống hệt nhau nhưng khác nhãn, nhóm giữ lại (D15). Trong train + val, **56,4% số dòng `dos`** và 15,5% số dòng `mitm` thuộc nhóm này, chủ yếu lẫn với `injection` và `xss`, nên điểm của `dos` bị giới hạn bởi chính dữ liệu.
- Val đã dùng để tinh chỉnh, dừng sớm và chọn k nên có thể cao hơn thực tế một chút.
- Mốc val của B11 và B10 chạy trên máy khác. MLP lần này train trên GPU MPS nên không phải cùng mô hình với mốc val; val của chính các mô hình này (epoch tốt nhất) là 0,7471 (33 cột) và 0,7032 (top-8).
- Thời gian chỉ so trong bảng này, không so với B05–B11. Máy chạy bằng pin và có mở ứng dụng khác; MLP chạy trên GPU, các mô hình còn lại trên CPU.

**Còn mở / chuyển cho mục sau:**
- TV2 đã đọc lại B15, TV4 đã đọc lại B14; cả hai chuyển sang *Xong*. Việc còn lại là viết báo cáo.
- B12, B13 làm sau thì chỉ dùng train/val và ghi rõ "sau khi xem test". *(Đã làm, xem mục B12 và B13 ở trên.)*

### B14 — Script tổng hợp `runs/`

**Nhánh / PR:** `feat/b15-test-eval` (chung với B15) · #21 · commit `0a2fe92`
**Người làm:** TV1 · **Người đọc lại:** TV4 (chưa có review trên PR #21; TV4 xác nhận đã đọc)

**Đã làm:** `python -m src.summarize` đọc `meta.json` và `metrics.json`, in hai bảng Markdown mean ± std (điểm và thời gian; recall từng lớp); lọc theo tập, commit hoặc run ID; bỏ qua run chưa hoàn tất; cảnh báo nếu một config có nhiều hơn một run test. Test: `tests/test_summarize.py`.

**Kết quả:** bảng của 8 run val B11 khớp số liệu đã ghi trong `experiment_log.md`; bảng B15 ở trên lấy từ script này.

### B09 — Trọng số lớp

**Nhánh / PR:** `feat/b09-class-weight` · #20 · commit `e027996`, `d704e1e`, `1b72e2f`, `560fcee`
**Người làm:** TV1 (nhận thay TV3) · **Người đọc lại:** TV4 (chưa có review trên PR #20; TV4 xác nhận đã đọc)

**Đã làm:**
- TV1 chốt cách làm: thử trên RF, LightGBM, LR (MLP theo D14, chỉ thêm nếu mô hình cây có lợi); hai kiểu `balanced` và `balanced_sqrt`; giữ nguyên siêu tham số đã tinh chỉnh như B11 (D12).
- Thêm `class_weight: balanced_sqrt` (căn bậc hai của `balanced`, tính từ `y_train` trong `fit()`) ở `src/models/class_weight.py`, nối vào `RandomForestModel`, `LightGBMModel`, `LogisticRegressionModel`; `balanced` vẫn chuyển thẳng cho thư viện. Test: `tests/test_class_weight.py` (`e027996`).
- Thêm 6 config `configs/b09/{rf,lgbm,logreg}_{balanced,balanced_sqrt}.yaml`, `params` chép nguyên từ config gốc (`d704e1e`), chạy 5 seed. Mốc không trọng số là các run 33 cột của B11 (cùng máy).

**Kết quả:** trọng số lớp tăng recall `backdoor`, `ransomware`, `mitm` và nhất là `dos` (38–52% lên khoảng 85%), `scanning`, nhưng precision các lớp đó và recall `Benign` giảm. Macro-F1 val: LightGBM 0,7762 / 0,7807 (mốc 0,7879; `balanced_sqrt` dưới mốc ở cả 5 seed, train chậm gấp 2,6 lần), RF 0,7580 / 0,7711 (mốc 0,7708), LR 0,4132 / 0,5416 (mốc 0,5111). Câu hỏi B09 có câu trả lời là không: với mô hình cây, trọng số lớp không tăng recall lớp hiếm mà giữ nguyên macro-F1, trừ RF `balanced_sqrt` chỉ ngang mốc. TV1 chốt giữ không trọng số cho mọi mô hình; MLP không đổi (D14). Chi tiết: [D17](decisions.md#d17--trọng-số-lớp-b09-giữ-không-trọng-số), 6 run `*_d704e1e` trong [`experiment_log.md`](experiment_log.md).

**Còn mở / chuyển cho mục sau:**
- TV4 đã đọc lại; B09 chuyển sang *Xong*.
- B13: trọng số lớp đổi `dos` từ bị đoán thành `xss`/`Benign` sang được gom rộng (precision khoảng 32%); dùng confusion matrix của các run B09 khi phân tích `dos`.
- B15: ghi trọng số lớp là đánh đổi recall ↔ precision; nêu kết quả LR `balanced_sqrt` (0,5416) như một phát hiện, không phải cấu hình cuối.

### B11 — Train lại 4 mô hình với top-8 đặc trưng TreeSHAP

**Nhánh / PR:** `feat/b11-topk` · #17 · commit `c683a59`, `15ab05f`, `4dd421f`
**Người làm:** TV3 · **Người đọc lại:** TV1 (PR #17 merge không có review trên GitHub; TV1 xác nhận đã đọc)

**Đã làm:**
- TV1 chốt câu hỏi còn mở của D12: dùng lại nguyên siêu tham số của bản 33 cột, không tinh chỉnh lại, vì B11 hỏi macro-F1 và thời gian đổi thế nào khi chỉ bỏ bớt đặc trưng.
- Thêm `configs/b11/{logreg,rf,lgbm,mlp}_top8.yaml`: 8 cột của D16 đúng thứ tự hạng TreeSHAP, `params` chép nguyên từ config 33 cột.
- Chạy 8 lượt 5 seed nối tiếp trên cùng máy và cùng commit `c683a59`: với mỗi mô hình, mốc 33 cột rồi bản top-8, để thời gian train/infer so được với nhau (thời gian ở B05–B08 và B10 đo trên máy và tải khác nhau).

**Kết quả** (val, 5 seed; thời gian là trung bình mỗi seed):

| Mô hình | Macro-F1 33 cột | Macro-F1 top-8 | Chênh | Train 33 → 8 (s) | Infer 33 → 8 (s) |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0,7879 ± 0,0021 | 0,7762 ± 0,0042 | -0,0117 | 49,5 → 43,7 (-12%) | 2,67 → 5,17 (+94%) |
| RF | 0,7708 ± 0,0020 | 0,7585 ± 0,0013 | -0,0123 | 22,2 → 8,9 (-60%) | 0,81 → 0,73 (-10%) |
| MLP | 0,7406 ± 0,0085 | 0,7089 ± 0,0055 | -0,0317 | 134,2 → 102,4 (-24%) | 0,83 → 0,71 (-14%) |
| LR | 0,5111 ± 0,0000 | 0,3071 ± 0,0000 | -0,2040 | 71,7 → 24,0 (-67%) | 0,11 → 0,05 |

- Ba mốc 33 cột LightGBM, RF, MLP khớp đúng B07, B06, B08. LR ra 0,5111 thay vì 0,5128 của B05: cùng code và thư viện, nhưng lbfgs dừng ở 430 vòng trên máy này so với 314 vòng trên máy chạy B05.
- Hai mô hình cây mất khoảng 0,012; MLP mất gần gấp 3; LR gần như hỏng (recall `dos`, `backdoor`, `mitm` về 0%). Thứ hạng TreeSHAP lấy từ LightGBM, nên 8 cột này hợp với mô hình cây hơn.
- Ở cả 3 mô hình còn dùng được, điểm mất dồn vào lớp hiếm, nhất là `backdoor` (-8 đến -13 pp recall). Riêng `dos`: cây mất recall (-8 đến -20 pp), MLP lại tăng (+10 pp).
- Thời gian không giảm theo tỉ lệ số cột: RF nhanh hơn rõ nhất; LightGBM mỗi vòng nhanh hơn nhưng cần gần gấp đôi số vòng (TB 236 so với 128) nên infer chậm hơn; MLP gần như cùng thời gian mỗi epoch, nhanh hơn chủ yếu do dừng sớm hơn.

**Còn mở / chuyển cho mục sau:**
- B15: khi viết báo cáo, nói rõ top-8 chỉ đáng dùng cho mô hình cây; LR và MLP cần nhiều cột hơn.
- TV1 đã đọc lại; B11 chuyển sang *Xong*.

### B10 — TreeSHAP trên LightGBM và chọn top-k đặc trưng

**Nhánh / PR:** `feat/b10-shap` · #16 · commit `fabd7d8`, `b68a22c`, `e73c8b2`
**Người làm:** TV2 · **Người đọc lại:** TV3 (PR #16 merge không có review trên GitHub; TV3 xác nhận đã đọc)

**Đã làm:**
- Thêm cấu hình đối chứng `configs/b10/lgbm_without_fingerprint.yaml` (`fabd7d8`) bỏ 4 cột dấu vân tay `MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT` theo D11/B03.
- Thêm script xếp hạng TreeSHAP path-dependent và quét đường cong top-k (`b68a22c`, gộp từ `4236f5c` khi dọn lịch sử nhánh; code và config giống hệt), chỉ dùng mẫu cân bằng `X_train` (`max_per_class = 5000`, `sample_seed = 42`, 37.185 dòng) và chấm `val`, tuyệt đối không đọc `test`.
- Chạy tái lập LightGBM 33 cột làm nguồn TreeSHAP (`20261220-2251_lgbm_4236f5c`), lượt đối chứng 29 cột (`20261220-2303_lgbm_4236f5c`) và lượt TreeSHAP + đường cong 10 mốc `k` (`20261220-2319_shap_4236f5c`), đều qua 5 seed.
- TV1 duyệt **`k* = 8`** (giữ gốc 33 đặc trưng D11) kèm 2 lưu ý bắt buộc; ghi nhận toàn bộ quyết định và bằng chứng vào [D16](decisions.md#d16--chọn-top-k-đặc-trưng-từ-treeshap-b10) và [`experiment_log.md`](experiment_log.md).

**Kết quả:** nguồn 33 cột đạt val macro-F1 0,7879 ± 0,0021 (khớp B07); đối chứng 29 cột đạt **0,7787 ± 0,0026** (-0,0092, vẫn trên RF 0,7708 và MLP 0,7406). TreeSHAP ổn định cao (sai số cộng tính tối đa `6,87e-10`, Spearman 5 seed TB 0,9912). Top 8 (`57,1%` `|SHAP|`): `L7_PROTO`, `TCP_WIN_MAX_OUT`, `TCP_WIN_MAX_IN`, `LONGEST_FLOW_PKT`, `IN_BYTES`, `FLOW_DURATION_MILLISECONDS`, `RETRANSMITTED_OUT_PKTS`, `OUT_BYTES`. Tại **`k* = 8`**, val macro-F1 đạt **0,7762 ± 0,0042** (~98,5% điểm 33 cột với 8/33 đặc trưng; thời gian đo ở B10 phụ thuộc `best_iteration` và tải máy, không đơn điệu theo `k`, sẽ đo lại ở B11); 4 cột dấu vân tay chiếm 20,14% `|SHAP|` (`MIN_TTL` #21 nhưng #2 riêng trên `backdoor`), 3 cột cờ TCP chia 8,56% (gộp sẽ hạng 3). Chi tiết: [D16](decisions.md#d16--chọn-top-k-đặc-trưng-từ-treeshap-b10) và [`experiment_log.md`](experiment_log.md).

**Còn mở / chuyển cho mục sau:**
- B11: huấn luyện lại LR, RF, LightGBM, MLP với đúng **8 cột theo thứ tự hạng TreeSHAP** trong D16; theo dõi kỹ mức giảm ở `dos`/`backdoor` và sự khác biệt giữa các họ mô hình (nhất là khi thiếu `DNS_TTL_ANSWER` và nhóm cờ TCP). Vẫn còn mở câu hỏi dùng lại hay tinh chỉnh lại siêu tham số ở B11 (D12). *(Đã chốt ở B11: dùng lại, D12.)*
- B12: đối chiếu thứ hạng TreeSHAP với gain importance của LightGBM (từ B07/run nguồn).
- B13 & B15: kiểm tra vai trò của các cột đã qua sửa lỗi nProbe (D15) trong top 15 — đặc biệt hai cột nằm trong `k* = 8` là `IN_BYTES` (#5) và `FLOW_DURATION_MILLISECONDS` (#6, sửa tràn `uint32` ở 3.127.422 dòng gốc), cùng `NUM_PKTS_UP_TO_128_BYTES` (#11), `NUM_PKTS_128_TO_256_BYTES` (#13), `*_AVG_THROUGHPUT` (#14–#15) — và ghi rõ phụ thuộc vào 2 cột cửa sổ TCP khi bàn về tổng quát hóa ngoài testbed.
- TV3 đã đọc lại; B10 chuyển sang *Xong*.

### Cổng 2 — Phạm vi deep learning (đã qua)

**Ngày:** 2026-12-20, sau khi B08 xong (PR #15) · **Người xác nhận:** TV1

**Kiểm tra:**
- B05–B08 đều *Xong* trong [`backlog.md`](backlog.md) và đạt Definition of Done: mọi run của B05–B08 trong [`experiment_log.md`](experiment_log.md) đều có dòng log, diễn giải và người đọc lại (B05: TV4, B06: TV1, B07: TV2, B08: TV1).
- Kết quả trên val (mean ± std, 5 seed): LightGBM 0,7879 ± 0,0021, RF 0,7708 ± 0,0020, MLP 0,7406 ± 0,0085, LR 0,5128 ± 0,0000; lớp đa số 0,0421. Recall lớp hiếm và thời gian: mục B05–B08 bên dưới.
- R1: không mô hình nào có macro-F1 gần 1; không có dấu hiệu rò rỉ.

**Quyết định:** giữ D14, dừng ở **MLP cơ bản**, không đầu tư thêm. MLP thấp hơn LightGBM 0,047 (khoảng 5,5 lần độ lệch chuẩn) và seed tốt nhất (0,7511) vẫn dưới RF, nên giả thuyết của D01 đã được trả lời; tinh chỉnh thêm riêng cho MLP sẽ phá điều kiện cùng ngân sách. Không thêm mục mới vào `decisions.md`.

**Chuyển cho Cổng 3 / báo cáo:**
- Giới hạn của MLP cơ bản: độ lệch giữa các seed lớn hơn LightGBM 4 lần (`patience` 5 cắt sớm khi macro-F1 val dao động), bộ tốt nhất nằm ở biên không gian D14.
- Còn mở từ B05–B08: đối chứng có/không `log1p` (D15); B11 dùng lại hay tinh chỉnh lại siêu tham số (D12; đã chốt ở B11: dùng lại); giữ hay bỏ 1,92% dòng trùng khác nhãn (D13; đã chốt 2026-12-22: giữ, D15).
- Việc tiếp theo: B09–B14, trước Cổng 3.

### B08 — MLP cơ bản (PyTorch) trên toàn bộ đặc trưng

**Nhánh / PR:** `feat/b08-mlp` · #15 · commit `6271329`, `17d800c`, `354fc70`, `adb40b1`, `cfe93cf`
**Người làm:** TV3 · **Người đọc lại:** TV1 (chưa có review trên PR #15; TV1 xác nhận đã đọc)

**Đã làm:**
- Tách phép biến đổi đầu vào của B05 (`log1p` float64, ép float64 hữu hạn) sang `src/models/preprocessing.py` để LR, MLP và B11 dùng đúng một phép biến đổi (D15). `src/models/baseline.py` giữ tên cũ làm bí danh để `model.joblib` đã lưu của B05 vẫn mở được; phép tính không đổi.
- Cài đặt `MLPModel` (`src/models/mlp.py`) đúng phạm vi D14: `log1p` → `StandardScaler` (chỉ fit trên train); [Linear → ReLU → Dropout] × số lớp ẩn → Linear; cross-entropy không trọng số lớp; Adam, learning rate cố định; dừng sớm theo macro-F1 val (`patience` 5, tối đa 50 epoch), giữ trọng số epoch tốt nhất; đặt `epochs_trained` và `trial_info` (`best_epoch`) cho `src.tune`. Tái lập theo seed; thiết bị mps → cuda → cpu. `save()` ghi `model.pt`, `scaler.joblib`, `training_summary.json` (macro-F1 val và loss từng epoch). Thêm test trong `tests/test_models.py`.
- Tinh chỉnh bằng `python -m src.tune mlp` (20 lần thử, seed 0, không gian D14), chép bộ tốt nhất vào `configs/mlp.yaml` (ghi rõ `log1p: true`), chạy `python -m src.experiment mlp` với 5 seed.
- Merge `main` (B07) vào nhánh; bỏ test `test_model_skeletons_are_not_implemented_yet` vì cả 5 mô hình đã cài đặt.

**Kết quả:** val macro-F1 **0,7406 ± 0,0085** với 3 lớp ẩn × 512, dropout 0, `learning_rate` 0,005186, batch 4096, `weight_decay` 0; thấp hơn LightGBM (0,7879) và RF (0,7708), cao hơn nhiều so với LR (0,5128). Khoảng cách với LightGBM (0,047) gấp khoảng 5,5 lần độ lệch chuẩn, và seed tốt nhất (0,7511) vẫn dưới RF, nên giả thuyết của D01 (ưu thế trên dữ liệu bảng đến từ cấu trúc cây) được xác nhận. Recall lớp hiếm: `backdoor` 68,8%, `ransomware` 78,9%, `mitm` 63,0%. Fit 49–239 giây mỗi seed; lượt tinh chỉnh 78 phút, không lần thử nào chạm trần 50 epoch. Chi tiết: run `20261220-0808_mlp_tune_354fc70` và `20261220-0928_mlp_adb40b1` trong [`experiment_log.md`](experiment_log.md), D14.

**Còn mở / chuyển cho mục sau:**
- Cổng 2 (đã qua, giữ D14): độ lệch giữa các seed lớn hơn LightGBM 4 lần (seed 2 và 3 có epoch tốt nhất là 7 và 4) vì macro-F1 val dao động mà `patience` 5 cắt sớm; bộ tốt nhất nằm ở biên không gian D14. Ghi vào báo cáo như giới hạn của MLP cơ bản; không nới vì D14 đã chốt.
- D15: B08 không chạy đối chứng `log1p: false`, nên câu hỏi có/không `log1p` trên val vẫn chưa có bằng chứng; B08 không cho kết quả ngược với việc dùng `log1p`.
- B09: MLP dùng cross-entropy không trọng số lớp; nếu B09 cho thấy trọng số lớp có lợi thì áp cho MLP như các mô hình cây (D14). *(B09: không có lợi, MLP giữ không trọng số, D17.)*
- B11: train lại MLP với top-k đặc trưng dùng cùng `src/models/preprocessing.py`.

### B07 — LightGBM trên toàn bộ đặc trưng

**Nhánh / PR:** `feat/b07-lgbm` · #14 · commit `61e80e9`, `4d64917`, `ba49548`, `e61463c`, `1b79146`
**Người làm:** TV3 · **Người đọc lại:** TV2 (chưa có review trên PR #14; TV2 xác nhận đã đọc)

**Đã làm:**
- Cài đặt `LightGBMModel` (`src/models/lgbm.py`): LightGBM đa lớp, dừng sớm theo macro-F1 trên val (tắt `multi_logloss`); từ chối `random_state`, `objective`, `metric`, `num_class` trong config; sau `fit()` ghi `trial_info` (`best_iteration`, `hit_n_estimators`) để `src.tune` lưu vào `trials.jsonl`; lưu `model.txt` (tới vòng tốt nhất) và `training_summary.json` (importance gain). Thêm test trong `tests/test_models.py`, `tests/test_tune.py`.
- Đề xuất không gian random search của LightGBM; TV2 duyệt, ghi vào D12 (6 tham số; cố định `n_estimators` 3000, `early_stopping_rounds` 100, `min_child_weight` 1,0, `subsample_freq` 1).
- Bản đầu có `class_weight` ∈ {không, `balanced`} trong search space (commit `cf388ed`); đã bỏ vì trọng số lớp là câu hỏi của B09 và một nửa ngân sách bị dành cho `balanced`. Tinh chỉnh và chạy 5 seed lại từ đầu; hai run bản đầu giữ trong experiment log, đánh dấu đã thay thế.

**Kết quả:** val macro-F1 **0,7879 ± 0,0021** với `learning_rate` 0,05324, `num_leaves` 242, `min_child_samples` 50, `subsample` 0,998, `colsample_bytree` 0,9745, `reg_lambda` 0,24; cao hơn RF (0,7708) và LR (0,5128). Recall lớp hiếm: `backdoor` 75,2%, `ransomware` 89,5%, `mitm` 74,0%. Fit 44–59 giây mỗi seed (96–146 vòng). 20 lần thử tinh chỉnh chỉ chênh nhau 0,010, ngang mức nhiễu giữa các seed, nên LightGBM gần như không nhạy với tham số trên dữ liệu này. Chi tiết: run `20261219-1028_lgbm_tune_ba49548` và `20261219-1047_lgbm_e61463c` trong [`experiment_log.md`](experiment_log.md), D12.

**Còn mở / chuyển cho mục sau:**
- B09: giữ `min_child_weight` 1,0 khi bật `class_weight`, để thay đổi đo được là do trọng số lớp. Mười lần thử `balanced` của bản đầu chỉ là tham khảo. *(Đã làm ở B09: `balanced` 0,7762, `balanced_sqrt` 0,7807, đều dưới mốc; giữ không trọng số, D17.)*
- B10: `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT` đứng hạng 1–2 importance gain ở cả 5 seed; cần chạy thêm lượt không có bốn cột TTL/cửa sổ TCP (D11).
- B11: điểm không nhạy với tham số là lý do để dùng lại bộ params này thay vì tinh chỉnh lại (D12, còn mở). *(Đã chốt ở B11: dùng lại, D12.)*
- B13: `dos` recall 52,1%, nhầm sang `xss` / `Benign`; nhầm giữa ba lớp tấn công web (`injection`, `xss`, `password`).

### B06 — Random Forest trên toàn bộ đặc trưng

**Nhánh / PR:** `feat/b06-random-forest` · #12 · commit `6b50303`, `ae178fc`, `52b2ba2`, `cc4f38e`
**Người làm:** TV4 · **Người đọc lại:** TV1

**Đã làm:**
- Cài đặt `RandomForestModel` (`src/models/rf.py`): `RandomForestClassifier(random_state = seed, n_jobs = -1)`, các tham số khác trong config chuyển thẳng cho sklearn; từ chối `random_state`, `n_jobs` trong config; không chuẩn hóa, không dùng `X_val`; lưu `model.joblib` (compress=3). Thêm test trong `tests/test_models.py`.
- Đề xuất không gian random search của RF; TV1 duyệt, ghi vào D12 (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`; không tinh chỉnh `class_weight` để dành cho B09).
- Tinh chỉnh bằng `python -m src.tune rf` (20 lần thử, seed 0), chép bộ tốt nhất vào `configs/rf.yaml`, chạy `python -m src.experiment rf` với 5 seed.
- Hai commit đã đổi message sau khi chạy (code giữ nguyên): `2d7b9cd` → `100b9da` (run tinh chỉnh) và `451bd6b` → `7a6b1dc` (run 5 seed). Sau đó nhánh rebase lên `main` (sau PR #13 của B05), hai commit này thành `ae178fc` và `cc4f38e`; code RF không đổi.

**Kết quả:** val macro-F1 **0,7708 ± 0,0020** với `n_estimators=100, max_depth=24, min_samples_leaf=2, max_features=0.33`; lớp đa số 0,042. Recall lớp hiếm: `backdoor` 71,2%, `mitm` 71,0%, `ransomware` 81,4%. Train 46 giây, infer dưới 1 giây; không cần lấy mẫu train (D09). Chi tiết: run `20261219-0049_rf_tune_2d7b9cd` và `20261219-1111_rf_451bd6b` trong [`experiment_log.md`](experiment_log.md).

**Còn mở / chuyển cho mục sau:**
- B13: `dos` chỉ đạt recall 38,1%, bị nhầm chủ yếu sang `xss` (31,2%) và `injection` (12,4%); `scanning` 52,7%, bị nhầm sang `Benign` (41,7%).
- B09: thử `class_weight` cho RF, xem recall `dos`, `backdoor`, `mitm`, `ransomware` có tăng không. *(Đã làm ở B09: recall cả bốn lớp tăng nhưng precision giảm; macro-F1 `balanced` 0,7580, `balanced_sqrt` 0,7711; giữ không trọng số, D17.)*
- B11: dùng lại bộ params này hay tinh chỉnh lại khi train với top-k đặc trưng (D12, còn mở). *(Đã chốt ở B11: dùng lại, D12.)*

### B05 — Logistic regression (mức sàn tuyến tính)

**Nhánh / PR:** `feat/b05-logreg` · #13 · commit `a49a68b`, `decc12f`, `d3e59c9`, `fa0b2cd`, `9c1a67a`, `bb78c1a`
**Người làm:** TV2 (code), TV1 (chạy) · **Người đọc lại:** TV4 (PR #13 merge không có review trên GitHub; TV4 xác nhận đã đọc, B05 chuyển sang *Xong*)

**Đã làm:**
- Cài đặt `LogisticRegressionModel` (`src/models/baseline.py`): `log1p` (bật/tắt bằng tham số `log1p`) → `StandardScaler` (chỉ fit trên train) → `LogisticRegression`; không dùng `class_weight`. Thêm test trong `tests/test_models.py`.
- Chốt `log1p` (float64) cho cả 33 cột trước `StandardScaler`, dùng chung cho B05, B08, B11 (D15, TV1 duyệt, TV4 đồng ý).
- Tinh chỉnh bằng `python -m src.tune logreg` (lưới C ∈ {0,01; 0,1; 1; 10; 100}, seed 0), chọn C = 10, chạy `python -m src.experiment logreg` với 5 seed.
- **Chạy lại:** bản đầu dùng `max_iter` = 100 nên lbfgs chưa hội tụ (val macro-F1 0,4746). Tăng `max_iter` lên 1000, tinh chỉnh lại (C tốt nhất vẫn là 10) và chạy lại 5 seed. Hai run cũ được đánh dấu "đã thay thế" trong `experiment_log.md`.

**Kết quả:** val macro-F1 **0,5128 ± 0,0000** (lớp đa số 0,0421). Độ lệch chuẩn bằng 0 vì lbfgs tất định, seed không đổi kết quả. Lớp yếu nhất: `dos` 11,6%, `backdoor` 12,0% (3/25), `scanning` 16,6%; phần lớn bị đoán thành `Benign`. Train 16,8 giây, infer 0,04 giây. Chi tiết: run `20261220-0040_logreg_tune_fa0b2cd` và `20261220-0042_logreg_9c1a67a` trong [`experiment_log.md`](experiment_log.md).

**Còn mở / chuyển cho mục sau:**
- D15: chưa có đối chứng có/không `log1p` trên val; nếu B08 cho kết quả ngược lại thì báo nhóm để đổi. *(Sau B08: B08 không chạy đối chứng và không cho kết quả ngược lại; vẫn còn mở.)*

### B04 — Công cụ tinh chỉnh dùng chung

**Nhánh:** `feat/b04-tuning`
**Người làm:** TV1 · **Người đọc lại:** cả nhóm

**Đã làm:**
- Thêm `src/tune.py` (`python -m src.tune <mô hình>`) và `tests/test_tune.py` (52 test).
- Cách tinh chỉnh lấy từ `tuning_budget` (D12): `grid` thử mọi tổ hợp của lưới trong `protocol.yaml` (LR: C, cây quyết định: độ sâu); `random` thử `n_trials` bộ lấy ngẫu nhiên, tái lập được, không trùng nhau, trong trường `search_space` của config mô hình. Kiểu giá trị: danh sách, `uniform`, `log_uniform`, `int_uniform`; số thực làm tròn 4 chữ số có nghĩa.
- Mỗi lần thử train trên train với seed đầu tiên của giao thức (seed 0), chấm trên val; không bao giờ đọc test, không lưu trọng số.
- Ghi `trials.jsonl` (mỗi lần thử một dòng), `best.json`, `meta.json` vào `runs/<mô hình>/<thời gian>_<mô hình>_tune_<commit>/`. Chạy xong in khối `params:` để chép vào config.
- Giữ các quy tắc của `src.experiment`: từ chối chạy khi code hoặc config chưa commit, khi giao thức còn TBD, khi tham số không hợp lệ; kiểm tra hết trước khi tạo thư mục run. Một lần thử lỗi thì dừng cả lượt và ghi `status: failed`.
- Mô hình có `max_epochs` (MLP) phải báo `epochs_trained` sau `fit()`; mỗi lần thử ghi `epochs_trained` và `hit_max_epochs`. Đủ 5 lần thử chạy hết `max_epochs` thì dừng cả lượt, ghi `status: stopped`, không có `best.json`. `configs/mlp.yaml` ghi `max_epochs: 50`, `patience: 5` theo D14.
- `make_run_dir` trong `src/experiment.py` nhận thêm `tag` để tên run tinh chỉnh có chữ `tune`.
- `configs/mlp.yaml`: thêm `search_space` theo D14. `configs/rf.yaml`, `configs/lgbm.yaml`: `search_space: "TBD"`.
- Cập nhật `workflow.md` (mục tinh chỉnh), README, D12, `evaluation_protocol.md` §10.

**Còn mở / chuyển cho mục sau:**
- Không gian random search của RF: đã chốt ở B06 (D12, TV1 duyệt). Của LightGBM: đã chốt ở B07 (D12, TV2 duyệt).
- Tên tham số trong `search_space` của `configs/mlp.yaml` phải khớp `MLPModel` ở B08; B08 đổi tên thì sửa config theo.
- D12: B11 dùng lại hay tinh chỉnh lại siêu tham số: TBD — cần duyệt. *(Đã chốt ở B11: dùng lại, D12.)*

### B03 — Phép thử rò rỉ

**Người làm:** TV4 · **Người đọc lại:** TV2

**Lần 1** (commit `95e662a`, `c4cb84d`; PR #4 đóng, không merge):
- Sửa `DecisionTreeModel` trong `src/models/baseline.py` và thêm các config `configs/b03/`: cây độ sâu 1, 2, 3; bỏ `DNS_QUERY_ID`; bỏ cặp TTL; bỏ cả ba cột nghi vấn.
- Chạy trên B02 lần 1 (39 đặc trưng). Cây sâu 3 đạt macro-F1 val 0,2820 và không dùng `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` ở seed nào; bỏ các cột này không đổi luật cây.
- Đề xuất: bỏ `DNS_QUERY_ID` (mã giao dịch), tạm giữ TTL. TV1 duyệt đề xuất này vào D11.
- PR #4 đóng vì B02 phải chạy lại để sửa lỗi nProbe (PR #5), nên kết quả lần 1 không còn dùng được. Hai commit này vẫn nằm trên nhánh và được merge cùng PR #6.

**Lần 2** (commit `0ab2d31`, `8900869`, `93bab89`, `1f71087`, `8c1ee52`, `700a520`, `8b6ac32`; PR #6):
- **Vì sao làm lại:** B02 đã chạy lại theo D11 và D15, nên kết quả lần 1 không còn so sánh được.
- Merge `main` vào nhánh để lấy dữ liệu B02 lần 2; xử lý conflict ở `backlog.md`, `decisions.md`.
- `DecisionTreeModel`: bỏ bước `log1p` cho `*_SECOND_BYTES` vì hai cột đã bỏ; nhận thêm tham số sklearn như `class_weight`; ghi `tree_rules.txt` kèm số mẫu từng lớp và `tree_summary.json`.
- `configs/b03/`: bỏ lượt "bỏ `DNS_QUERY_ID`", thêm hai lượt `class_weight: balanced` (có và không có TTL).
- Thêm `src/leakage.py` và `tests/test_leakage.py`: đo sức dự đoán từng cột, "dấu vân tay" lớp hiếm, dấu vết lỗi nProbe; chỉ dùng train/val.
- Ghi 7 run vào `experiment_log.md`, ghi bằng chứng dưới D11; bổ sung precision cho hai lượt cân bằng, giải thích chỉ số `in_bytes_at_lower_bound`, khôi phục vế "macro-F1 gần 1" của R1 trong `risks.md`.
- TV2 đọc lại và đóng B03 (`8b6ac32`). `pytest`: 157 passed.

**Kết quả:** không thấy rò rỉ nhãn, không đổi giao thức. Cây sâu 3 đạt macro-F1 val 0,2989, xa trần 0,80 của cây 8 lá; bỏ TTL cho ra cây giống hệt; cột đơn lẻ tốt nhất chỉ đạt 0,29. Chi tiết: D11, mục "Bằng chứng B03 … chạy lại trên B02 mới".

**Chuyển cho mục sau:**
- B10: báo thứ hạng SHAP của `MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT`. Nếu chúng đứng đầu thì chạy thêm một lượt LightGBM không có bốn cột này. Lý do: 17,8% dòng `dos` train có TTL 71/234 và cũng chính là các dòng có `TCP_WIN_MAX_IN` 74/1641.
- B13: xem `mitm` có bị nhận ra qua dấu vết lỗi throughput không (41,0% dòng train lệch quy tắc, các lớp khác ≤ 8,7%).

### B02 — Chạy `prepare`, ghi checksum, đưa dữ liệu lên Drive

**Người làm:** TV1 · **Người đọc lại theo backlog:** TV2

**Lần 1** (commit `dd083a1`, `366c053`, `9c99a21`; PR #3):
- Điền các giá trị đã duyệt vào `configs/protocol.yaml`: D09, D10 và 5 cột chắc chắn của D11. Ghi checksum `dataset.parquet` và `split.parquet`.
- Thêm cột `dup_count` vào đầu ra `prepare` (số dòng gốc mỗi dòng đại diện); `load_split()` không đưa cột này vào đặc trưng.
- Kết quả: 16,9 triệu dòng còn 2.477.944 dòng; train/val/test = 1.486.766 / 495.589 / 495.589; 39 đặc trưng. Dữ liệu đã đưa lên Drive chung (theo mô tả PR #3).
- Ba cột `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` chờ B03.
- Mục được đóng bằng commit của chính TV1 (`9c99a21`); PR #3 không có review trên GitHub.

**Lần 2** (commit `1bb58c7`, `0daad1f`, `1e21356`; PR #5):
- **Vì sao làm lại:** kiểm tra chéo các cột trên CSV gốc (TV2 phát hiện sau B01) cho thấy nProbe ghi sai nhiều cột: tràn số `uint32`, rác bộ nhớ, cột trùng 100% với cột khác. Cây scikit-learn lỗi vì giá trị vượt `float32`.
- Thêm `src/repair.py` và `tests/test_repair.py`: sửa `FLOW_DURATION_MILLISECONDS`, `ICMP_TYPE`, `*_AVG_THROUGHPUT`, `IN_BYTES`, `NUM_PKTS_*`; bật bằng khóa `repairs` trong `protocol.yaml`, chạy trước khử trùng lặp.
- Bỏ thêm 6 cột: 2 cột `*_SECOND_BYTES`, `MAX_IP_PKT_LEN`, `ICMP_IPV4_TYPE`, `MIN_IP_PKT_LEN`, `DNS_QUERY_ID`. Ghi checksum mới.
- Ghi D15, chốt D11 (bỏ `DNS_QUERY_ID`, giữ TTL).
- Kết quả: 1.038.096 dòng, 33 đặc trưng, hết lỗi `float32`; 1,92% dòng trùng đặc trưng nhưng khác nhãn. File mới đã đưa lên Drive chung.

**Còn mở:**
- TV2 đã đọc lại lần 2; B02 chuyển sang *Xong*.
- D15: câu hỏi `log1p` cho LR/MLP đã chốt ở B05 (áp cho cả 33 cột). 1,92% dòng trùng khác nhãn: đã chốt giữ nguyên (2026-12-22).

### B01 — EDA để chốt giao thức

**Người làm:** TV2 · **Người đọc lại:** TV1 · **Commit:** `7b8112d`, `f276193`, `156e17c`, `1518018`; PR #2

**Đã làm:**
- Viết các truy vấn Q1–Q8 trong `src/eda.py` (DuckDB) và test trong `tests/test_eda.py`; chạy trên toàn bộ NF-ToN-IoT-v2 (16.940.496 dòng, SHA-256 khớp).
- Ghi bằng chứng vào `decisions.md` (D09–D11, D13 và mục "Tổng hợp bằng chứng EDA").
- TV1 đọc lại, duyệt D09–D13 và đóng B01. Sửa dòng B10 trong `backlog.md` bị vỡ bảng do ký tự `|`.

**Kết quả:**
- D09: không lấy mẫu train (`train_sampling: null`).
- D10: khử trùng lặp, chia phân tầng, tỷ lệ 60/20/20. Lý do: sau khử trùng lặp `backdoor` chỉ còn 137 dòng.
- D11: bỏ chắc chắn `Label`, 2 cột IP, 2 cột port; ba cột `DNS_QUERY_ID`, `MIN_TTL`, `MAX_TTL` chờ B03.
- Không có cột thời gian; thứ tự dòng gom cụm mạnh theo đợt thu thập, nên không chia theo khối dòng.

**Còn mở:** D12, ở B11 dùng lại hay tinh chỉnh lại siêu tham số: TBD — cần duyệt. *(Đã chốt ở B11: dùng lại, D12.)*

### Dựng khung dự án (trước backlog)

**Người làm:** TV1 · **Commit:** `1c85489` … `9fec3e7`; PR #1

**Đã làm:**
- Cấu hình dự án: Python 3.12, `requirements.txt` ghim phiên bản, `pytest.ini`, `.gitignore` (dữ liệu, `runs/`, trọng số không vào git).
- Code nền: `src/protocol.py`, `src/data.py` (`prepare` đọc CSV theo khối, chặn cột suy ra từ nhãn), `src/evaluate.py`, `src/experiment.py` (chạy theo tên config, nhóm run theo mô hình), khung các mô hình trong `src/models/`; 105 test, độ phủ 97%.
- Config: `configs/protocol.yaml` (giá trị chưa chốt ghi `TBD`) và config cho 5 mô hình.
- Docs: README, giao thức đánh giá, backlog, experiment log, decisions, workflow, risks, progress.
- Thay notebook EDA bằng `src/eda.py`, sau đó chuyển sang DuckDB.
- Chốt trước: `class_names`, khử trùng lặp, cách chia (`stratified_random`, seed 42), 5 seed, ngân sách tinh chỉnh (D12), phạm vi MLP cơ bản (D14), không gộp train+val, cách chọn top-k (D13).

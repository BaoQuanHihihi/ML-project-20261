# Phân loại các dạng tấn công mạng trong IoT

Đồ án môn **Nhập môn Học máy và Khai phá dữ liệu - IT3190, HUST**.

## Thành viên

| Mã | Họ và tên | MSSV | Vai trò | Mô tả vai trò |
|---|---|---|---|---|
| TV1 | Đặng Bảo Quân | 202416319 | Quản lý dự án, dữ liệu và đánh giá | Viết code nền dùng chung; tiền xử lý và sửa dữ liệu lỗi; công cụ tinh chỉnh; chạy logistic regression; thí nghiệm trọng số lớp; đánh giá trên test; phân tích lỗi; so sánh SHAP với gain; cross-validation, lượng dữ liệu và độ bền; xây dựng web demo. |
| TV2 | Nguyễn Hoàng Gia | 202400040 | Phân tích dữ liệu và giải thích mô hình | Khám phá dữ liệu, phát hiện lỗi của nProbe; cài đặt logistic regression; xếp hạng đặc trưng bằng TreeSHAP và chọn top-k. |
| TV3 | Nguyễn Công Vinh | 202400083 | LightGBM và deep learning | Huấn luyện và tinh chỉnh LightGBM; xây MLP bằng PyTorch gồm tiền xử lý, kiến trúc, vòng huấn luyện; huấn luyện lại bốn mô hình với top-8 đặc trưng; làm slide trình bày. |
| TV4 | Phạm Văn Sâm | 202400114 | Random Forest và báo cáo | Phép thử rò rỉ bằng cây nông; cài đặt và tinh chỉnh Random Forest; viết báo cáo. |

## Bài toán

Hệ thống phát hiện xâm nhập mạng - NIDS cần biết không chỉ một flow có phải tấn công hay không, mà còn thuộc loại tấn công nào. Đồ án giải bài toán phân loại đa lớp trên **NF-ToN-IoT-v2**: khoảng 16,9 triệu flow NetFlow từ một testbed IoT, gồm benign và 9 loại tấn công.

Dữ liệu **mất cân bằng nặng**: Benign chiếm 36%, trong khi Ransomware chỉ có 3.425 flow (0,02%). Vì vậy độ chính xác không phản ánh được chất lượng mô hình trên các lớp hiếm.

**Câu hỏi nghiên cứu:**
1. LightGBM có vượt các mô hình đối chứng như tuyến tính, bagging, mạng nơ-ron... trên macro-F1 không?
2. Tập đặc trưng do **TreeSHAP trên LightGBM** chọn có giữ được macro-F1 trong khi giảm thời gian train và infer không, và có dùng tốt cho các mô hình khác không?

## Phương pháp

**Mô hình so sánh**, mỗi mô hình chạy trên toàn bộ đặc trưng và trên tập đặc trưng do SHAP chọn:

| Nhóm | Mô hình | Vai trò trong đồ án |
|---|---|---|
| Baseline | Logistic regression | Mức sàn của mô hình tuyến tính |
| Baseline | Cây quyết định độ sâu ≤ 3 | Phép thử rò rỉ dữ liệu |
| Boosting | LightGBM | Mô hình chính, nguồn TreeSHAP |
| Bagging | Random Forest | Đối chứng trong cùng họ mô hình cây |
| Neural network | MLP (dùng PyTorch) | Đối chứng ngoài họ mô hình cây |
| Dòng tham chiếu | Lớp đa số | Không phải mô hình, chỉ là mức sàn |

**Đánh giá:**
- Thước đo chính là **macro-F1**; kèm recall từng lớp, confusion matrix, thời gian train và infer.
- Kết quả báo cáo dạng trung bình ± độ lệch chuẩn qua nhiều seed.
- Tập test bị khóa trong code và chỉ được mở một lần ở cuối, sau khi đã chốt mọi cấu hình. Mọi việc tinh chỉnh và chọn đặc trưng chỉ dùng train/val.

**Chống rò rỉ dữ liệu:** bỏ cột nhãn nhị phân và các cột định danh (IP, port), khử trùng lặp trước khi chia tập, tiền xử lý chỉ fit trên train. Danh sách cột bị loại được chốt sau EDA và phép thử bằng cây nông.

Chi tiết xem [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md); lý do của từng lựa chọn xem [`docs/decisions.md`](docs/decisions.md).

## Tái lập kết quả

Mọi thí nghiệm đều chạy qua cùng một lệnh. Mỗi lần chạy tự ghi lại:
- commit của code;
- bản sao file config;
- checksum của dữ liệu và của file chia tập;
- phiên bản thư viện, cấu hình máy;
- kết quả của từng seed.

Lệnh từ chối chạy khi code còn thay đổi chưa commit hoặc khi checksum dữ liệu không khớp, nên mọi con số đều truy được về đúng code và dữ liệu đã tạo ra nó.

## Trạng thái

Đã qua cả ba cổng: Cổng 1 (giao thức đánh giá đã khóa, B01–B04 xong), Cổng 2 (giữ MLP cơ bản theo D14) và Cổng 3 (đã đánh giá trên test). Các mô hình trên toàn bộ đặc trưng, đánh giá trên val:

- Logistic regression (B05): xong, val macro-F1 0,5128 ± 0,0000.
- Random Forest (B06): xong, val macro-F1 0,7708 ± 0,0020.
- LightGBM (B07): xong, val macro-F1 0,7879 ± 0,0021.
- MLP (B08): xong, val macro-F1 0,7406 ± 0,0085.

Chọn đặc trưng:

- TreeSHAP trên LightGBM (B10): xong, chốt top-8 đặc trưng (D16), LightGBM top-8 đạt val macro-F1 0,7762 ± 0,0042.
- Train lại 4 mô hình với top-8 (B11): xong, RF 0,7585, LightGBM 0,7762, MLP 0,7089, LR 0,3071 (val); top-8 chỉ hợp mô hình cây.

Trọng số lớp:

- B09: xong. `balanced` và `balanced_sqrt` tăng recall lớp hiếm nhưng không tăng macro-F1 của mô hình cây; giữ không trọng số (D17).

Cổng 3:

- B14, B15: xong. Đã chấm test 9 cấu hình cuối (D18), xem [Kết quả trên tập test](#kết-quả-trên-tập-test).

Phân tích sau Cổng 3 (làm sau khi xem test, chỉ dùng train/val, không đổi mô hình cuối):

- B12: xong. TreeSHAP và gain importance xếp hạng gần giống nhau (Spearman 0,9218, top-8 chung 7/8 cột), nhưng LightGBM với top-8 theo gain chỉ đạt val macro-F1 0,7498, thấp hơn top-8 TreeSHAP (0,7762).
- B13: xong. LightGBM nhầm nhiều nhất ở `scanning`→`Benign` (sát ranh giới) và `dos`→`xss` (nhiều dòng giống hệt nhau nhưng khác nhãn); DoS và DDoS hầu như không nhầm.
- B16: xong. Cross-validation 5 phần trên train + val (D19): LightGBM 0,7888 ± 0,0129, RF 0,7682 ± 0,0092, LightGBM cao hơn ở cả 5 lượt. Chỉ kiểm tra độ ổn định theo cách chia.
- B17: xong. Train với 10–100% dữ liệu (D20): cả ba mô hình còn tăng điểm nhưng chậm dần, LightGBM cao nhất ở mọi cỡ. Chênh train − val ở 100%: RF 0,1121, LightGBM 0,0679, MLP 0,0197.
- B18: xong. Làm hỏng val (D20): nhiễu 20% làm MLP mất ít điểm nhất (0,0514) và LightGBM mất nhiều nhất (0,1227); thiếu 20% thì MLP mất nhiều nhất (0,3019).

Cả 18 mục backlog (B01–B18) đã xong. Báo cáo đã có bản hoàn chỉnh và web demo đã xong (repo riêng `demo-ML-project`). Còn lại: slide trình bày.

Tiến độ chi tiết: [`docs/progress.md`](docs/progress.md). Giá trị nào trong `configs/` còn ghi `TBD` thì script từ chối chạy.

## Kết quả trên tập test

Macro-F1, trung bình ± độ lệch chuẩn qua 5 seed, mỗi cấu hình chạy test một lần:

| Mô hình | 33 đặc trưng | Top-8 TreeSHAP |
|---|---:|---:|
| LightGBM | **0,7682 ± 0,0020** | 0,7482 ± 0,0026 |
| Random Forest | 0,7503 ± 0,0025 | 0,7433 ± 0,0020 |
| MLP | 0,7243 ± 0,0040 | 0,6876 ± 0,0118 |
| Logistic regression | 0,5099 ± 0,0000 | 0,3037 ± 0,0000 |
| Lớp đa số (tham chiếu) | 0,0421 | 0,0421 |

- LightGBM đạt macro-F1 cao nhất, hơn Random Forest 0,0179.
- Top-8 hợp nhất với Random Forest: mất 0,0070 và train nhanh hơn 69%. LightGBM mất 0,0200 mà không nhanh hơn; MLP và logistic regression mất nhiều hơn.
- LightGBM bỏ 4 cột TTL và cửa sổ TCP (29 đặc trưng) đạt 0,7519 ± 0,0032.
- Các lớp hiếm có rất ít dòng test (`backdoor` 24, `ransomware` 112), nên chênh lệch nhỏ cần đọc thận trọng.

Phân tích và lưu ý đầy đủ: [`docs/progress.md`](docs/progress.md#b15--đánh-giá-test).

## Cấu trúc thư mục

```
ML-project-20261/
├── configs/
│   ├── protocol.yaml            Giao thức đánh giá dùng chung
│   └── lgbm··· .yaml            Siêu tham số, mỗi mô hình một file
├── src/
│   ├── protocol.py              Đọc giao thức, chặn giá trị chưa chốt, kiểm tra checksum
│   ├── eda.py                   Phân tích khám phá dữ liệu để chốt giao thức
│   ├── data.py                  Tiền xử lý một lần và đọc dữ liệu đã chia tập
│   ├── repair.py                Sửa giá trị lỗi của nProbe trong prepare (D15)
│   ├── leakage.py               Chẩn đoán rò rỉ bổ sung cho B03 (chỉ train/val)
│   ├── evaluate.py              Thước đo dùng chung cho mọi mô hình
│   ├── experiment.py            Chạy một mô hình với mọi seed và ghi lại kết quả
│   ├── tune.py                  Tinh chỉnh siêu tham số trên val với một seed (B04)
│   ├── shap_select.py           Xếp hạng đặc trưng bằng TreeSHAP và đường cong top-k (B10)
│   ├── summarize.py             Tổng hợp runs/ thành bảng mean ± std (B14)
│   ├── analysis_run.py          Phần dùng chung của B12, B13, B16–B18: kiểm tra run val, ghi hồ sơ run
│   ├── gain_ranking.py          So thứ hạng TreeSHAP với gain importance (B12)
│   ├── error_analysis.py        Phân tích các cặp lớp bị nhầm trên val (B13)
│   ├── cross_validate.py        Cross-validation 5 phần cho RF và LightGBM (B16)
│   ├── scalability.py           Điểm và thời gian train theo cỡ tập train (B17)
│   ├── robustness.py            Điểm val khi dữ liệu bị nhiễu hoặc thiếu (B18)
│   ├── model_worker.py          Phần dùng chung của B17, B18: chạy từng mô hình trong tiến trình riêng
│   ├── saved_models.py          Nạp mô hình đã lưu ở B15 mà không đọc điểm test
│   └── models/                  Mỗi mô hình một file, cùng một giao diện
├── tests/                       Test cho các file trong src/
├── docs/                        Tài liệu dự án, xem mục Tài liệu
├── data/                        Chứa dữ liệu: raw/(CSV gốc), processed/(dữ liệu đã xử lý)
└── runs/                        Kết quả chạy
```

## Cài đặt

Cần **Python 3.12**.

```bash
# Cách 1: dùng uv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Cách 2: venv + pip
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python -m pip ...

# Kiểm tra
.venv/bin/pytest
```

**macOS:** LightGBM cần OpenMP. Nếu `import lightgbm` báo lỗi `libomp.dylib` thì chạy `brew install libomp`. Nếu chạy MLP bị `segmentation fault` (nhiều bản OpenMP xung đột) thì thêm `OMP_NUM_THREADS=1` trước lệnh.

## Dữ liệu

Tải NF-ToN-IoT-v2 từ [trang của University of Queensland](https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets) (link trực tiếp: <https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5>), giải nén và đặt file CSV vào `data/raw/`.

Bước tiền xử lý cần khoảng 16 GB RAM.

## Cách chạy

```bash
# 0. (Tùy chọn) Phân tích khám phá dữ liệu; thêm q1…q8 để chạy riêng từng câu hỏi
.venv/bin/python -m src.eda

# 1. Kiểm tra checksum file gốc, phải khớp với configs/protocol.yaml
.venv/bin/python -m src.data checksum data/raw/NF-ToN-IoT-v2.csv

# 2. Tiền xử lý
.venv/bin/python -m src.data prepare

# 3. Tinh chỉnh siêu tham số trên val (một seed), rồi chép khối params in ra vào config
.venv/bin/python -m src.tune lgbm

# 4. Chạy một mô hình, đánh giá trên val với mọi seed
#    Tham số là tên mô hình: lgbm, rf, mlp, logreg, dtree
.venv/bin/python -m src.experiment lgbm

# 5. Đánh giá trên test
#    Chỉ chạy được khi giao thức đã mở tập test
.venv/bin/python -m src.experiment lgbm --test

# 6. Tổng hợp các run thành bảng Markdown mean ± std
.venv/bin/python -m src.summarize --on test

# 7. Phân tích trên val từ các run đã có, không train lại (B12, B13)
.venv/bin/python -m src.gain_ranking --shap-run runs/shap/<run>
.venv/bin/python -m src.error_analysis --lgbm-run runs/lgbm/<run val> --compare-run runs/rf/<run val>

# 8. Cross-validation 5 phần cho RF và LightGBM trên train + val (B16)
.venv/bin/python -m src.cross_validate

# 9. Scalability rồi robustness (B17, B18); B18 cần run B17 để làm mốc 0% cho RF
.venv/bin/python -m src.scalability
.venv/bin/python -m src.robustness --scalability-run runs/scalability/<run>
```

Kết quả nằm trong `runs/<mô hình>/<thời gian>_<mô hình>_<commit>/`: `metrics.json` (macro-F1, recall từng lớp, trung bình ± độ lệch chuẩn), confusion matrix, và `meta.json` (thông tin tái lập).

## Tài liệu

| File | Nội dung |
|---|---|
| [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) | Giao thức đánh giá: dữ liệu, cột bị loại, cách chia tập, thước đo, quy tắc chống rò rỉ |
| [`docs/decisions.md`](docs/decisions.md) | Các quyết định thiết kế, phương án đã loại và lý do |
| [`docs/experiment_log.md`](docs/experiment_log.md) | Nhật ký thí nghiệm: mỗi lần chạy một dòng, kèm giả thuyết và diễn giải |
| [`docs/workflow.md`](docs/workflow.md)<br>[`docs/backlog.md`](docs/backlog.md)<br>[`docs/progress.md`](docs/progress.md)<br>[`docs/risks.md`](docs/risks.md) | Tài liệu quản lý dự án: quy trình làm việc, danh mục công việc, tiến độ và nhật ký từng bước, quản lý rủi ro |

## Trích dẫn dữ liệu

NF-ToN-IoT-v2 chỉ được dùng cho nghiên cứu học thuật và phải trích dẫn từ bài báo gốc, xem danh sách đầy đủ trên trang UQ:

> M. Sarhan, S. Layeghy, M. Portmann. *Towards a Standard Feature Set for Network Intrusion Detection System Datasets.* arXiv:2101.11315.

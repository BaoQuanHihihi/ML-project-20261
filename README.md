# Phân loại đa lớp tấn công mạng trên NF-ToN-IoT-v2 — LightGBM + TreeSHAP

Đồ án môn **Nhập môn Học máy và Khai phá dữ liệu (IT3190), HUST**.

## Mục tiêu

- Phân loại đa lớp các flow mạng trong **NF-ToN-IoT-v2**, gồm benign và 9 loại tấn công.
- Dùng **TreeSHAP trên LightGBM** để lựa chọn đặc trưng.
- So sánh các mô hình trên toàn bộ đặc trưng và trên tập đặc trưng do SHAP chọn:

| Nhóm | Mô hình |
|---|---|
| Baseline | Logistic regression; cây quyết định độ sâu ≤ 3 (dùng làm phép thử rò rỉ) |
| Bagging cây | Random Forest |
| Boosting cây | LightGBM (mô hình chính) |
| Mạng nơ-ron | MLP (PyTorch) |
| Dòng tham chiếu | Lớp đa số, không phải mô hình, tự động có trong mọi run |

Thước đo chính là **macro-F1**. Kèm theo đó là recall từng lớp, confusion matrix và thời gian train/infer. Kết quả báo cáo dạng trung bình ± độ lệch chuẩn qua nhiều seed. Chi tiết xem [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md).

## Cấu trúc thư mục

```
configs/      protocol.yaml (giá trị giao thức, khóa sau Cổng 1) + một file config cho mỗi mô hình
src/          protocol.py · data.py (prepare, load_split) · evaluate.py · experiment.py (run_experiment) · models/
tests/        test cho code giao thức (pytest)
notebooks/    01_eda.ipynb — chỉ dùng cho EDA
docs/         evaluation_protocol.md · backlog.md · experiment_log.md · decisions.md
data/         raw/ (CSV gốc) · processed/ (parquet dùng chung)  — không vào git
runs/         mỗi lần chạy một thư mục                          — không vào git
```

Git chỉ giữ code, config và docs. Dữ liệu, trọng số và `runs/` không vào git.

## Cài đặt

Cần **Python 3.12**.

```bash
# Cách 1: uv (nhanh)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Cách 2: venv + pip
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python -m pip ...

# Bắt buộc, làm một lần sau khi clone: xóa output notebook khi commit.
# Nếu không, chạy notebook xong git sẽ "bẩn" và run_experiment từ chối chạy.
.venv/bin/nbstripout --install

# Kiểm tra
.venv/bin/pytest
```

**macOS:** LightGBM cần OpenMP. Nếu `import lightgbm` báo lỗi `libomp.dylib`, chạy `brew install libomp`.

## Dữ liệu

| Bạn cần | Làm gì |
|---|---|
| File CSV gốc | Tải NF-ToN-IoT-v2 từ [trang UQ](https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets) (link trực tiếp: <https://rdm.uq.edu.au/files/a4ad7080-ef9c-11ed-a964-b70596e96ad5>), giải nén và đặt vào **`data/raw/`** |
| Dữ liệu đã xử lý (`dataset.parquet`, `split.parquet`) | Tải từ Drive chung (`shared_drive_url` trong `configs/protocol.yaml`, hiện còn TBD) và đặt vào **`data/processed/`** |

Thông thường bạn chỉ cần dữ liệu đã xử lý. File CSV gốc chỉ cần cho EDA và để chạy `prepare` một lần duy nhất.

**RAM khi chạy `prepare`:**
- `prepare` đọc CSV theo khúc và ép kiểu số xuống kiểu nhỏ nhất.
- Đo trên 1 triệu dòng tổng hợp: mỗi bước dùng tối đa khoảng **2,5 lần** kích thước bảng sau khi ép kiểu.
- Chưa đo trên dữ liệu thật (16,9 triệu dòng). Nên chạy trên máy ≥ 16 GB RAM, đóng bớt ứng dụng khác, rồi ghi lại con số thực tế vào backlog B02.

## Cách chạy

```bash
# 0. (Một lần, trước Cổng 1) EDA, rồi chốt giao thức trong configs/protocol.yaml
.venv/bin/jupyter lab notebooks/01_eda.ipynb

# 1. (Một lần) Lấy checksum file gốc để ghi vào giao thức
.venv/bin/python -m src.data checksum data/raw/<file>.csv

# 2. (Một lần) Tạo dữ liệu đã xử lý và file chia tập. Dán checksum được in ra vào protocol.yaml,
#    commit, rồi tải 2 file parquet lên Drive chung.
.venv/bin/python -m src.data prepare

# 3. Chạy một mô hình. Đánh giá trên val với mọi seed của giao thức.
.venv/bin/python -m src.experiment configs/lgbm.yaml

# 4. (Chỉ ở Cổng 3, sau khi đặt test_set_open: true) Đánh giá trên test, mỗi cấu hình cuối đúng một lần
.venv/bin/python -m src.experiment configs/lgbm.yaml --test
```

Trong code, mọi mô hình lấy dữ liệu qua `src.data.load_split()`, tính thước đo qua `src.evaluate.evaluate()`, và **bắt buộc** chạy qua `src.experiment.run_experiment()`.

Khi giao thức hoặc config còn `TBD`, script từ chối chạy và liệt kê những trường cần chốt.

## Quy trình 4 bước

### Bước 1: Kiểm tra code đã commit chưa (tự động)
Khi bạn gõ lệnh chạy, script kiểm tra xem còn thay đổi nào chưa commit không. Nếu còn thì nó dừng và báo “commit trước đã”.
Lý do: commit hash chỉ có ý nghĩa khi code đang chạy đúng là code trong commit đó. Nếu bạn sửa một dòng mà chưa commit rồi chạy, hash ghi lại sẽ sai và không ai chạy lại được kết quả đó.

### Bước 2: Tự ghi thông tin lần chạy (tự động)
Script tự tạo một thư mục cho lần chạy này, rồi lưu vào đó:

- commit hash,
- bản sao file config,
- checksum của file dữ liệu và file chia tập,
- phiên bản các thư viện,
- kết quả (macro-F1, recall từng lớp, thời gian) và trọng số.

Bạn không phải ghi tay thứ gì.

### Bước 3: Ghi một dòng vào experiment log (người làm)
Mở file log chung và ghi run ID, giả thuyết, kết quả, một câu diễn giải. Máy không làm được bước này, vì chỉ người làm mới biết vì sao mình chạy thí nghiệm đó và kết quả nghĩa là gì.

### Bước 4: Dữ liệu dùng chung (làm một lần)
Dataset và file chia tập đặt trên Drive chung, checksum ghi vào giao thức đánh giá. Từ đó về sau bước 2 tự kiểm tra checksum. Nếu lệch, nghĩa là có người đang dùng sai dữ liệu, và script sẽ báo.

---

Cấu trúc một thư mục run (bước 2):

```
runs/20261128-1430_lgbm_a1b2c3d/
├── config.yaml            bản sao file config
├── meta.json              commit, checksum dữ liệu + file chia tập, phiên bản thư viện, máy chạy, seed, trạng thái
├── metrics.json           từng seed + trung bình ± độ lệch chuẩn + dòng tham chiếu lớp đa số
├── confusion_matrix.csv / .png    cộng dồn qua các seed
└── seed_0/ … seed_4/      confusion matrix + trọng số của từng seed
```

Trong `meta.json`, `status` nhận một trong ba giá trị:
- `completed`: run chạy xong.
- `failed`: run gặp lỗi, traceback được ghi kèm.
- `running`: run đang chạy. Nếu run đã dừng hẳn mà `status` vẫn là `running`, nghĩa là tiến trình bị kill (ví dụ hết RAM); kết quả của run đó không dùng được.

## Quy tắc git

- **Không sửa trực tiếp trên `main`.** Mỗi việc làm trên một nhánh riêng (ví dụ `feat/lgbm-model`), xong việc mới merge vào `main`.
- Commit theo dạng `<type>: <mô tả>`, với type là `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf` hoặc `ci`.
- Sửa giao thức (`configs/protocol.yaml`) sau Cổng 1: cả nhóm phải đồng ý, ghi vào `docs/decisions.md`, và làm trong một commit riêng.

## Thư viện

| Thư viện | Phiên bản | Dùng để |
|---|---|---|
| Python | 3.12 | |
| numpy | 2.5.5 | Tính toán mảng |
| pandas | 3.1.1 | Bảng dữ liệu |
| pyarrow | 26.0.1 | Đọc CSV nhanh, ghi/đọc parquet |
| pyyaml | 6.0.3 | Đọc config và giao thức |
| scikit-learn | 1.9.1 | Logistic regression, cây quyết định, Random Forest, chia tập, thước đo |
| lightgbm | 4.7.0 | LightGBM |
| shap | 0.54.1 | TreeSHAP để chọn đặc trưng |
| torch | 2.15.0 | MLP |
| matplotlib | 3.11.2 | Hình confusion matrix và hình cho báo cáo |
| jupyterlab, ipykernel | 4.6.6, 7.4.0 | Notebook EDA |
| nbstripout | 0.9.2 | Xóa output notebook khi commit |
| pytest, pytest-cov | 9.2.0, 7.1.0 | Kiểm thử |

`requirements.txt` chỉ khóa các thư viện dùng trực tiếp. Danh sách đầy đủ của từng lần chạy được ghi trong `runs/<id>/meta.json`.

## Tài liệu

| File | Nội dung |
|---|---|
| [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) | Giao thức đánh giá: dữ liệu, cột bị loại, cách chia tập, thước đo, quy tắc chống rò rỉ. Khóa sau Cổng 1 |
| [`docs/backlog.md`](docs/backlog.md) | Backlog thí nghiệm, 3 cổng quyết định, Definition of Done, sổ rủi ro |
| [`docs/experiment_log.md`](docs/experiment_log.md) | Mỗi run một dòng (bước 3) |
| [`docs/decisions.md`](docs/decisions.md) | Quyết định đã chốt và quyết định đang chờ duyệt |

## Trích dẫn dữ liệu

NF-ToN-IoT-v2 chỉ được dùng cho nghiên cứu học thuật và **phải trích dẫn** bài báo gốc (xem danh sách đầy đủ trên trang UQ):

> M. Sarhan, S. Layeghy, M. Portmann. *Towards a Standard Feature Set for Network Intrusion Detection System Datasets.* arXiv:2101.11315.

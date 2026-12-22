# Quy trình làm việc

File này mô tả **cách làm**: một mục backlog đi từ lúc nhận đến lúc xong như thế nào. Việc gì cần làm nằm ở [`backlog.md`](backlog.md), đang tới đâu nằm ở [`progress.md`](progress.md).

## Chuẩn bị máy

1. Cài môi trường theo mục *Cài đặt* trong [README](../README.md#cài-đặt).
2. **Không tự chạy `prepare`.** Tải `dataset.parquet` và `split.parquet` từ Drive chung (`shared_drive_url` trong `configs/protocol.yaml`) và đặt vào `data/processed/`. `prepare` chỉ chạy một lần (backlog B02), để mọi người dùng đúng một bộ dữ liệu có checksum.

Trong code, mọi mô hình lấy dữ liệu qua `src.data.load_split()`, tính thước đo qua `src.evaluate.evaluate()`, và **bắt buộc** chạy qua `src.experiment` (không chạy mô hình bằng cách khác). Khi giao thức hoặc config còn `TBD`, script từ chối chạy và liệt kê những trường cần chốt.

## 1. Vòng đời một mục backlog

```
Chưa làm ──► Đang làm ──► Chờ đọc lại ──► Xong
```

1. **Nhận việc:** ghi mã thành viên (TV1–TV4, xem bảng thành viên trong [README](../README.md#thành-viên)) vào cột *Người phụ trách* của [`backlog.md`](backlog.md), chuyển trạng thái sang *Đang làm*.
2. **Làm trên nhánh riêng** (mục 2), chạy thí nghiệm qua `src.experiment` (mục 3).
3. **Xong phần mình:** ghi experiment log, chuyển sang *Chờ đọc lại* và báo người ở cột *Người đọc lại*.
4. **Đọc lại** (mục 5). Đạt Definition of Done (mục 4) thì chuyển sang *Xong* và merge nhánh vào `main`.

## 2. Quy tắc git

- **Không sửa trực tiếp trên `main`.** Mỗi việc làm trên một nhánh riêng (ví dụ `feat/lgbm-model`), xong việc mới merge vào `main`.
- Commit theo dạng `<type>: <description>`, với type là `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf` hoặc `ci`.
- Sửa giao thức (`configs/protocol.yaml`) sau Cổng 1: cả nhóm phải đồng ý, ghi vào [`decisions.md`](decisions.md), và làm trong một commit riêng (xem [`evaluation_protocol.md`](evaluation_protocol.md) §1).

## 3. Chạy một thí nghiệm

```bash
.venv/bin/python -m src.experiment lgbm          # đánh giá trên val, đọc configs/lgbm.yaml
.venv/bin/python -m src.experiment lgbm --test   # chỉ ở Cổng 3
```

Tham số là tên config trong `configs/` (`lgbm`, `rf`, `mlp`, `logreg`, `dtree`). Vẫn có thể truyền đường dẫn đầy đủ, ví dụ `configs/lgbm.yaml`.

### Bước 1: Kiểm tra code đã commit chưa
Khi bạn gõ lệnh chạy, script kiểm tra xem còn thay đổi nào chưa commit không. Nếu còn thì nó dừng và báo “commit trước đã”.

Lý do là commit hash chỉ có ý nghĩa khi code đang chạy đúng là code trong commit đó. Nếu bạn sửa một dòng mà chưa commit rồi chạy, hash ghi lại sẽ sai và không ai chạy lại được kết quả đó.

### Bước 2: Tự ghi thông tin lần chạy
Script tự tạo một thư mục cho lần chạy này, rồi lưu vào đó:

- commit hash,
- bản sao file config,
- checksum của file dữ liệu và file chia tập,
- phiên bản các thư viện,
- kết quả (macro-F1, recall từng lớp, thời gian) và trọng số.

Bạn không phải ghi tay thứ gì.

### Bước 3: Ghi một dòng vào experiment log
Mở [`experiment_log.md`](experiment_log.md) và ghi run ID, giả thuyết, kết quả, một câu diễn giải. Máy không làm được bước này, vì chỉ người làm mới biết vì sao mình chạy thí nghiệm đó và kết quả nghĩa là gì.

Để lập bảng so sánh nhiều run, dùng `python -m src.summarize` (B14): lọc theo tập (`--on val`, `--on test`), theo commit (`--commit c683a59`) hoặc nêu thẳng run ID. Lệnh in bảng Markdown mean ± std và cảnh báo nếu một config bị chạy test nhiều hơn một lần.

### Bước 4: Dữ liệu dùng chung
Dataset và file chia tập đặt trên Drive chung, checksum ghi vào giao thức đánh giá. Từ đó về sau bước 2 tự kiểm tra checksum. Nếu lệch, nghĩa là có người đang dùng sai dữ liệu, và script sẽ báo.

### Tinh chỉnh siêu tham số (B04)

Trước khi chạy một mô hình với đủ seed, tìm siêu tham số bằng công cụ chung:

```bash
.venv/bin/python -m src.tune rf
```

- Cách tinh chỉnh lấy từ `tuning_budget` trong `configs/protocol.yaml` (D12). `grid` thử mọi tổ hợp của lưới ghi trong giao thức; `random` thử `n_trials` bộ lấy ngẫu nhiên trong `search_space` của config mô hình. Cách viết `search_space`: docstring của `src/tune.py`.
- Mỗi lần thử train trên train với **một seed** (seed đầu tiên của giao thức, tức seed 0) và chấm macro-F1 trên **val**. Công cụ không bao giờ đọc tập test.
- `params` trong config là tham số cố định, được ghép với tham số của từng lần thử. `params: "TBD"` nghĩa là chưa có tham số cố định nào.
- Giống `src.experiment`, công cụ từ chối chạy nếu code hoặc config chưa commit. Một lần thử lỗi thì dừng cả lượt; các lần thử đã xong vẫn còn trong `trials.jsonl`.
- Với mô hình có `max_epochs` (MLP): nếu 5 lần thử chạy hết `max_epochs` mà dừng sớm chưa kích hoạt, công cụ dừng cả lượt (`status: stopped`) vì mô hình có thể chưa train xong. Xem `epochs_trained` trong `trials.jsonl`, rồi đưa nhóm duyệt việc nới `max_epochs` (D14) trước khi chạy lại.
- Mô hình có thể báo thêm thông tin sau `fit()` qua thuộc tính `trial_info`, ghi vào dòng của lần thử. LightGBM ghi `best_iteration` (số vòng dừng sớm chọn) và `hit_n_estimators`; nếu nhiều lần thử chạm trần `n_estimators` thì nới trần trước khi tin kết quả.

Chạy xong, công cụ in khối `params:` của lần thử tốt nhất. Các bước tiếp theo:
1. Chép khối đó vào config mô hình, thay cho `params` cũ, rồi commit.
2. Chạy `python -m src.experiment <mô hình>` để có kết quả đủ mọi seed.
3. Ghi vào experiment log một dòng cho run tinh chỉnh và một dòng cho run đủ seed.

Run tinh chỉnh nằm trong `runs/<mô hình>/<thời gian>_<mô hình>_tune_<commit>/`, gồm `meta.json`, `config.yaml`, `trials.jsonl` (mỗi lần thử một dòng: params, macro-F1, recall từng lớp, thời gian) và `best.json`. Run tinh chỉnh không lưu trọng số.

### Thư mục run

Mỗi mô hình một thư mục con trong `runs/`, mỗi lần chạy một thư mục bên trong:

```
runs/
├── lgbm/
│   ├── 20261128-1430_lgbm_a1b2c3d/
│   │   ├── config.yaml            bản sao file config
│   │   ├── meta.json              commit, checksum dữ liệu + file chia tập, phiên bản thư viện, máy chạy, seed, trạng thái
│   │   ├── metrics.json           từng seed + trung bình ± độ lệch chuẩn + dòng tham chiếu lớp đa số
│   │   ├── confusion_matrix.csv / .png    cộng dồn qua các seed
│   │   └── seed_0/ … seed_4/      confusion matrix + trọng số của từng seed
│   └── 20261129-0910_lgbm_e4f5a6b/
├── rf/
└── …
```

Tên run vẫn giữ tên mô hình, để run ID ghi trong experiment log tự đủ nghĩa.

Trong `meta.json`, `status` nhận một trong ba giá trị:
- `completed`: run chạy xong.
- `failed`: run gặp lỗi, traceback được ghi kèm.
- `running`: run đang chạy. Nếu run đã dừng hẳn mà `status` vẫn là `running`, nghĩa là tiến trình bị kill (ví dụ hết RAM); kết quả của run đó không dùng được.

## 4. Definition of Done

Một thí nghiệm chỉ xong khi đủ cả 4 điều này:
1. **Chạy lại được:** chạy qua `src.experiment` từ một commit sạch; `meta.json` ghi đủ commit, config, checksum dữ liệu, phiên bản thư viện.
2. **Có dòng log:** có một dòng trong [`experiment_log.md`](experiment_log.md).
3. **Có diễn giải:** ít nhất một câu nói kết quả có ý nghĩa gì so với giả thuyết.
4. **Đã có người khác đọc:** tên người đọc ghi ở cột *Người đọc lại* của experiment log.

## 5. Đọc lại

- Người đọc lại **khác** người phụ trách, được ghi sẵn ở cột *Người đọc lại* của backlog.
- Người đọc lại kiểm tra 4 điều của Definition of Done, và phải tự giải thích được kết quả (giảm rủi ro R5 trong [`risks.md`](risks.md)).
- Đọc xong thì ghi tên vào cột *Người đọc lại* của dòng tương ứng trong experiment log.

## 6. Ghi gì vào đâu

Mỗi loại thông tin chỉ nằm ở một file, để không phải sửa nhiều chỗ:

| Thông tin | File |
|---|---|
| Thành viên, vai trò, và tổng quan dự án | [`README.md`](../README.md#thành-viên) |
| Giá trị giao thức | [`configs/protocol.yaml`](../configs/protocol.yaml) |
| Lý do và quy tắc của giao thức | [`evaluation_protocol.md`](evaluation_protocol.md) |
| Cách làm việc, git, Definition of Done | file này |
| Việc cần làm, người phụ trách, người đọc lại, trạng thái từng việc | [`backlog.md`](backlog.md) |
| Các mốc, cổng quyết định, tiến độ và nhật ký từng mục backlog | [`progress.md`](progress.md) |
| Rủi ro và biện pháp | [`risks.md`](risks.md) |
| Kết quả từng run | [`experiment_log.md`](experiment_log.md) |
| Quyết định đã chốt và đang chờ duyệt | [`decisions.md`](decisions.md) |

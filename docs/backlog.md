# Backlog thí nghiệm · Cổng quyết định · Sổ rủi ro

> Các mục, timebox, MoSCoW, người phụ trách và biện pháp dưới đây là **đề xuất ban đầu**. Ô nào ghi `TBD — cần duyệt` thì nhóm cần chốt.

## Definition of Done — một thí nghiệm chỉ XONG khi đủ cả 4 điều

1. **Chạy lại được:** chạy qua `run_experiment()` từ một commit sạch, có run ID, và `meta.json` ghi commit, config, checksum dữ liệu, phiên bản thư viện.
2. **Có dòng log:** có một dòng trong [`experiment_log.md`](experiment_log.md).
3. **Có diễn giải:** ít nhất một câu nói kết quả có ý nghĩa gì so với giả thuyết.
4. **Đã có người khác đọc:** tên người đọc ghi ở cột *Người đọc lại* của experiment log.

## Ba cổng quyết định

### Cổng 1 — Khóa giao thức (cuối tuần 1 · ngày: TBD — cần duyệt)

**Điều kiện vào:**
- B01 (EDA) xong: mọi câu hỏi trong `notebooks/01_eda.ipynb` đã có câu trả lời.
- B02 và B03 xong. Nếu B03 phát hiện rò rỉ thì sửa `drop_columns`, rồi chạy lại B02 và B03.
- Các quyết định #1–#4 đã chốt trong [`decisions.md`](decisions.md).
- `configs/protocol.yaml` không còn `TBD`, checksum đã ghi, các file đã có trên Drive chung.
- `pytest` pass.

**Đầu ra:**
- Commit "khóa giao thức", merge vào `main`.
- Từ đây, muốn sửa giao thức phải được cả nhóm đồng ý (xem [`evaluation_protocol.md`](evaluation_protocol.md) §1).

### Cổng 2 — Phạm vi deep learning (giữa dự án · ngày: TBD — cần duyệt)

- **Câu hỏi:** đầu tư thêm cho MLP (tinh chỉnh sâu hơn, kỹ thuật cho lớp hiếm) hay dừng ở MLP cơ bản?
- **Đầu vào:**
  - kết quả B05–B07 trên val (mean ± std, recall lớp hiếm, thời gian);
  - thời gian còn lại;
  - khối lượng việc của từng người.
- **Tiêu chí:** TBD — cần duyệt.
- **Đầu ra:** một mục trong `decisions.md`, và MoSCoW của các mục MLP được cập nhật.
- Ngoài phạm vi bất kể kết quả: CNN/LSTM (xem `decisions.md` D02).

### Cổng 3 — Mở tập test một lần và đóng băng thí nghiệm (ngày: TBD — cần duyệt)

- **Điều kiện vào:** mọi cấu hình cuối (mô hình × tập đặc trưng) đã commit, đạt DoD, và đã liệt kê sẵn trước khi mở test.
- **Cách làm:**
  1. Tạo một commit đặt `test_set_open: true`.
  2. Chạy mỗi cấu hình cuối bằng `python -m src.experiment configs/<x>.yaml --test`, **mỗi cấu hình đúng một lần**.
- **Sau Cổng 3:**
  - Không sửa mô hình, siêu tham số hay tập đặc trưng dựa trên kết quả test.
  - Mọi phân tích làm thêm phải ghi rõ là "sau khi xem test".

## Backlog

MoSCoW: **M**ust / **S**hould / **C**ould / **W**on't. Trạng thái: Chưa làm · Đang làm · Chờ đọc lại · Xong.

| ID | Câu hỏi | Người phụ trách | Timebox | MoSCoW | Cổng | Trạng thái |
|---|---|---|---|---|---|---|
| B01 | EDA để có đủ dữ kiện chốt giao thức. Các câu hỏi chi tiết nằm trong `notebooks/01_eda.ipynb`: tên cột nhãn và tên lớp, phân bố lớp, số dòng trùng lặp, dòng trùng nhưng khác nhãn, có cột thời gian không, mức độ "chỉ ra lớp" của các cột nghi rò rỉ | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | trước Cổng 1 | Chưa làm |
| B02 | Chạy `prepare` với giao thức tạm, ghi checksum, đưa `dataset.parquet` và `split.parquet` lên Drive chung | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | trước Cổng 1 | Chưa làm |
| B03 | **Phép thử rò rỉ:** cây quyết định độ sâu ≤ 3 đạt macro-F1 bao nhiêu? Nếu gần 1, luật của cây dựa vào cột nào? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | trước Cổng 1 | Chưa làm |
| B04 | Logistic regression trên toàn bộ đặc trưng đạt macro-F1 bao nhiêu (mức sàn của mô hình tuyến tính)? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | sau Cổng 1 | Chưa làm |
| B05 | Random Forest trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | sau Cổng 1 | Chưa làm |
| B06 | LightGBM trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | sau Cổng 1 | Chưa làm |
| B07 | MLP (PyTorch) trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? Phạm vi theo Cổng 2 | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | trước Cổng 2 | Chưa làm |
| B08 | TreeSHAP trên LightGBM (chỉ dùng train/val): top-k đặc trưng là những cột nào? Chọn k trên val ở mức nào mà macro-F1 không giảm quá ngưỡng (ngưỡng: TBD — cần duyệt)? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | sau Cổng 1 | Chưa làm |
| B09 | Huấn luyện lại LR, RF, LGBM, MLP chỉ với top-k đặc trưng SHAP: macro-F1 và thời gian train/infer thay đổi thế nào so với dùng toàn bộ đặc trưng? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | trước Cổng 3 | Chưa làm |
| B10 | Trọng số lớp (class weight) có tăng recall của Ransomware, MITM, Backdoor mà không làm giảm macro-F1 không? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: S) | sau Cổng 1 | Chưa làm |
| B11 | Viết script tổng hợp `runs/` thành bảng mean ± std cho báo cáo | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: S) | trước Cổng 3 | Chưa làm |
| B12 | Đánh giá test một lần cho mọi cấu hình cuối | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: M) | Cổng 3 | Chưa làm |
| B13 | Xếp hạng đặc trưng theo TreeSHAP có khác xếp hạng theo gain importance của LightGBM không? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: C) | trước Cổng 3 | Chưa làm |
| B14 | Phân tích lỗi: những cặp lớp nào hay bị nhầm (ví dụ DoS ↔ DDoS), và vì sao? | TBD — cần duyệt | TBD — cần duyệt | TBD — cần duyệt (đề xuất: C) | trước Cổng 3 | Chưa làm |
| — | XGBoost, CatBoost, CNN, LSTM | — | — | W | — | Không làm (D02) |

## Sổ rủi ro

| ID | Rủi ro | Dấu hiệu sớm | Biện pháp (đề xuất) | Người theo dõi |
|---|---|---|---|---|
| R1 | Phát hiện rò rỉ dữ liệu muộn | macro-F1 gần 1 bất thường; cây độ sâu ≤ 3 đã rất tốt; các đặc trưng SHAP đứng đầu là định danh (IP, port, mã ngẫu nhiên) | EDA và phép thử bằng cây (B03) làm **trước** Cổng 1; khử trùng lặp; bỏ các cột định danh; test khóa tới Cổng 3; `load_split()` kiểm tra checksum | TBD — cần duyệt |
| R2 | Phạm vi deep learning phình ra | MLP chiếm phần lớn thời gian của nhóm; có đề xuất kiến trúc mới | Cổng 2 có timebox và tiêu chí rõ ràng; chỉ làm MLP; CNN/LSTM thuộc nhóm Won't | TBD — cần duyệt |
| R3 | Dồn việc vào một người | Một người giữ nhiều mục "Đang làm"; người khác phải chờ | Mỗi mục backlog có một người phụ trách và một người đọc lại khác nhau; xem lại phân công mỗi tuần | TBD — cần duyệt |
| R4 | Dồn viết báo cáo vào cuối | Experiment log thiếu diễn giải; `decisions.md` không được cập nhật | Viết diễn giải ngay khi run xong (một tiêu chí của DoD); mỗi cổng đi kèm bản nháp một phần báo cáo | TBD — cần duyệt |
| R5 | Thành viên không trả lời được câu hỏi về phần của người khác | Chỉ người làm hiểu kết quả của mình | DoD bắt buộc có người khác đọc; trong họp nhóm, luân phiên trình bày phần việc của người khác | TBD — cần duyệt |
| R6 | *(đề xuất thêm)* Máy của thành viên thiếu RAM hoặc thời gian chạy | `prepare` hoặc huấn luyện bị tràn RAM; một run mất hàng giờ | `prepare` chỉ chạy một lần rồi chia sẻ file parquet qua Drive; lấy mẫu train (quyết định #1); đo thời gian của run đầu tiên trước khi tinh chỉnh | TBD — cần duyệt |

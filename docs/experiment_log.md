# Experiment log

Bước 3 của quy trình, mỗi run ghi đúng một dòng.

Cách điền từng cột:
- **Run ID:** tên thư mục trong `runs/<model>/`, ví dụ `20261128-1430_lgbm_a1b2c3d` (nằm ở `runs/lgbm/`). Script in ra khi chạy xong.
- **Giả thuyết:** điều bạn mong đợi trước khi chạy, kèm mục backlog liên quan (B0x).
- **Kết quả:** macro-F1 trung bình ± độ lệch chuẩn (ghi rõ *val* hay *test*), kèm điểm đáng chú ý như recall lớp hiếm hoặc thời gian chạy. Lấy từ `runs/<id>/metrics.json`.
- **Diễn giải:** một câu nói kết quả xác nhận hay bác bỏ giả thuyết, và giải thích vì sao.
- **Người đọc lại:** người khác người chạy (theo Definition of Done trong [`workflow.md`](workflow.md) §4).

| Run ID | Ngày | Giả thuyết | Kết quả | Diễn giải | Người chạy | Người đọc lại |
|---|---|---|---|---|---|---|

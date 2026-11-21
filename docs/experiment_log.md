# Experiment log

Đây là **bước 3** của quy trình: mỗi run được ghi đúng **một dòng**. Máy không làm được bước này, vì chỉ người chạy mới biết vì sao mình chạy thí nghiệm và kết quả đó có nghĩa là gì.

Cách điền từng cột:
- **Run ID:** tên thư mục trong `runs/`, ví dụ `20261128-1430_lgbm_a1b2c3d`. Script in ra tên này khi chạy xong.
- **Giả thuyết:** điều bạn mong đợi trước khi chạy, và mục backlog liên quan (B0x).
- **Kết quả:** macro-F1 trung bình ± độ lệch chuẩn (ghi rõ tập *val* hay *test*), kèm điểm đáng chú ý như recall của lớp hiếm hoặc thời gian chạy. Số liệu lấy từ `runs/<id>/metrics.json`.
- **Diễn giải:** một câu nói kết quả xác nhận hay bác bỏ giả thuyết, và vì sao.
- **Người đọc lại:** người khác người chạy (theo DoD trong [`backlog.md`](backlog.md)).

| Run ID | Ngày | Giả thuyết | Kết quả | Diễn giải | Người chạy | Người đọc lại |
|---|---|---|---|---|---|---|

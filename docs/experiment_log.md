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
| `20261204-0804_dtree_95e662a` | 2026-12-04 | B03 · Cây sâu 1 có thể dùng cột nghi vấn ngay ở nút gốc | Val macro-F1 0,1203 ± 0,0000 · recall `dos` 0% | Nút gốc dùng `SRC_TO_DST_SECOND_BYTES` và cây dự đoán hai lớp | Codex | Chờ TV2 |
| `20261204-0804_dtree_95e662a_2` | 2026-12-04 | B03 · Cây sâu 2 có thể tăng số lớp dự đoán được | Val macro-F1 0,1951 ± 0,0000 · recall `dos` 0% | Cây dự đoán thêm `ddos` và không dùng DNS ID hoặc TTL | Codex | Chờ TV2 |
| `20261204-0805_dtree_95e662a` | 2026-12-04 | B03 · Cây sâu 3 với 39 đặc trưng có thể dùng DNS ID hoặc TTL | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Cây dự đoán bốn lớp và không dùng ba cột nghi vấn trong bất kỳ seed nào | Codex | Chờ TV2 |
| `20261204-0805_dtree_95e662a_2` | 2026-12-04 | B03 · Bỏ `DNS_QUERY_ID` có thể làm đổi luật cây hoặc điểm val | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Luật chia và confusion matrix giống lượt 39 đặc trưng ở cả 5 seed | Codex | Chờ TV2 |
| `20261204-0805_dtree_95e662a_3` | 2026-12-04 | B03 · Bỏ cặp TTL có thể làm giảm recall `dos` | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Luật chia và confusion matrix giống lượt 39 đặc trưng ở cả 5 seed | Codex | Chờ TV2 |
| `20261204-0806_dtree_95e662a` | 2026-12-04 | B03 · Bỏ cả ba cột có thể làm giảm macro-F1 | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Cây sâu 3 giữ nguyên luật chia, phân bố nhãn ở các lá và confusion matrix | Codex | Chờ TV2 |

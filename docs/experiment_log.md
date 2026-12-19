# Experiment log

Bước 3 của quy trình, mỗi run ghi đúng một dòng.

Cách điền từng cột:
- **Run ID:** tên thư mục trong `runs/<model>/`, ví dụ `20261128-1430_lgbm_a1b2c3d` (nằm ở `runs/lgbm/`). Script in ra khi chạy xong.
- **Giả thuyết:** điều bạn mong đợi trước khi chạy, kèm mục backlog liên quan (B0x).
- **Kết quả:** macro-F1 trung bình ± độ lệch chuẩn (ghi rõ *val* hay *test*), kèm điểm đáng chú ý như recall lớp hiếm hoặc thời gian chạy. Lấy từ `runs/<id>/metrics.json`.
- **Diễn giải:** một câu nói kết quả xác nhận hay bác bỏ giả thuyết, và giải thích vì sao.
- **Người đọc lại:** người khác người chạy (theo Definition of Done trong [`workflow.md`](workflow.md) §4).

Sáu dòng đầu (commit `95e662a`) chạy trên B02 cũ (39 đặc trưng, chưa sửa lỗi nProbe), **không so sánh được** với các dòng sau (commit `1f71087`, B02 chạy lại theo D11, D15).

| Run ID | Giả thuyết | Kết quả | Diễn giải | Người chạy | Người đọc lại |
|---|---|---|---|---|---|
| `20261204-0804_dtree_95e662a` | B03 · Cây sâu 1 có thể dùng cột nghi vấn ngay ở nút gốc | Val macro-F1 0,1203 ± 0,0000 · recall `dos` 0% | Nút gốc dùng `SRC_TO_DST_SECOND_BYTES` và cây dự đoán hai lớp | TV4 | TV2 |
| `20261204-0804_dtree_95e662a_2` | B03 · Cây sâu 2 có thể tăng số lớp dự đoán được | Val macro-F1 0,1951 ± 0,0000 · recall `dos` 0% | Cây dự đoán thêm `ddos` và không dùng DNS ID hoặc TTL | TV4 | TV2 |
| `20261204-0805_dtree_95e662a` | B03 · Cây sâu 3 với 39 đặc trưng có thể dùng DNS ID hoặc TTL | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Cây dự đoán bốn lớp và không dùng ba cột nghi vấn trong bất kỳ seed nào | TV4 | TV2 |
| `20261204-0805_dtree_95e662a_2` | B03 · Bỏ `DNS_QUERY_ID` có thể làm đổi luật cây hoặc điểm val | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Luật chia và confusion matrix giống lượt 39 đặc trưng ở cả 5 seed | TV4 | TV2 |
| `20261204-0805_dtree_95e662a_3` | B03 · Bỏ cặp TTL có thể làm giảm recall `dos` | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Luật chia và confusion matrix giống lượt 39 đặc trưng ở cả 5 seed | TV4 | TV2 |
| `20261204-0806_dtree_95e662a` | B03 · Bỏ cả ba cột có thể làm giảm macro-F1 | Val macro-F1 0,2820 ± 0,0000 · recall `dos` 57,73% | Cây sâu 3 giữ nguyên luật chia, phân bố nhãn ở các lá và confusion matrix | TV4 | TV2 |
| `20261217-2134_dtree_1f71087` | B03 · Cây sâu 1 trên dữ liệu mới có thể dùng cột nghi vấn ở nút gốc | Val macro-F1 0,1235 ± 0,0000 · dự đoán 2 lớp (`Benign`, `ddos`) | Nút gốc là `TCP_WIN_MAX_IN ≤ 29197`; không dùng TTL. Không có dấu hiệu rò rỉ | TV4 | TV2 |
| `20261217-2134_dtree_1f71087_2` | B03 · Cây sâu 2 tăng số lớp dự đoán được | Val macro-F1 0,2072 ± 0,0000 · thêm `xss` (recall 92,9%) | Dùng `TCP_WIN_MAX_IN` và `NUM_PKTS_128_TO_256_BYTES`; điểm thấp, không có cột nào tự tách gần trọn lớp | TV4 | TV2 |
| `20261217-2134_dtree_1f71087_3` | B03 · Cây sâu 3, đủ 33 đặc trưng: macro-F1 gần 1 thì có rò rỉ | Val macro-F1 0,2989 ± 0,0000 · recall `password` 73,7%, `dos`/lớp hiếm 0% | Bác bỏ rò rỉ mạnh: điểm xa trần 0,80 của cây 8 lá; luật dùng cửa sổ TCP, cờ TCP, kích thước gói, throughput | TV4 | TV2 |
| `20261217-2135_dtree_1f71087` | B03 · Bỏ `MIN_TTL`, `MAX_TTL` có thể đổi luật cây sâu 3 | Val macro-F1 0,2989 ± 0,0000 · giống hệt lượt đủ cột | Cây sâu 3 không dùng TTL nên bỏ TTL không đổi gì (cùng luật, ngưỡng ở cả 5 seed) | TV4 | TV2 |
| `20261217-2135_dtree_1f71087_2` | B03 · Cân bằng trọng số lớp: cây nông có tách gần trọn lớp hiếm không | Val macro-F1 0,2138 ± 0,0000 · recall / precision: `password` 98,9% / 22,5%, `dos` 71,8% / 8,8%, `backdoor` 68,0% / 0,42% (17/4.079 dòng đoán), `mitm` 62,5% / 40,1%, `ransomware` 2,7% / 0,43% | Recall cao nhưng precision thấp: cây gom rộng chứ không tách sạch lớp hiếm; `MIN_TTL > 126` (TTL Windows) gom phần lớn `backdoor` | TV4 | TV2 |
| `20261217-2136_dtree_1f71087` | B03 · Cân bằng trọng số, bỏ TTL: recall lớp hiếm có giảm không | Val macro-F1 0,2137 ± 0,0000 · `backdoor` recall 56,0% (14/25 dòng val, so với 17/25) / precision 0,49% (14/2.855); các lớp khác như lượt có TTL (`password` precision 22,3%) | `L7_PROTO` thay chỗ `MIN_TTL`, các lớp khác gần như không đổi; TTL chỉ đóng góp ít cho `backdoor` | TV4 | TV2 |
| `20261217-2136_leakage_1f71087` | B03 · Chẩn đoán bổ sung (`python -m src.leakage`, train/val): có cột đơn lẻ hay giá trị 'dấu vân tay' nào quá mạnh không | Cột đơn tốt nhất: macro-F1 val 0,29 (`TCP_WIN_MAX_OUT`); 17,8% dòng `dos` train có TTL 71/234, cũng chính là các dòng có `TCP_WIN_MAX_IN` 74/1641; `mitm` lệch quy tắc throughput ở 41,0% dòng train (lớp khác ≤ 8,7%) | Không có cột rò rỉ nhãn; có dấu vân tay công cụ/máy tấn công (TTL, cửa sổ TCP) và dấu vết lỗi nProbe ở `mitm`, cần theo dõi ở B10, B13 | TV4 | TV2 |
| `20261220-0002_logreg_tune_a49a68b` | B05 · Tinh chỉnh LR (lưới C ∈ {0,01; 0,1; 1; 10; 100}, seed 0, val), `log1p` + `StandardScaler`: kỳ vọng C vừa phải cho điểm cao nhất | Tốt nhất C = 10, val macro-F1 0,4746 (seed 0); 5 giá trị dao động 0,4553–0,4746, từ C = 0,1 trở lên gần như không đổi · mỗi lần fit khoảng 5 giây · lbfgs chưa hội tụ ở `max_iter` = 100 trong mọi lần thử | Điểm phẳng theo C, nên mức sàn tuyến tính khoảng 0,47; cảnh báo chưa hội tụ có thể làm điểm thấp hơn một chút | TV1 | TV4 |
| `20261220-0027_logreg_decc12f` | B05 · LR, đủ 33 đặc trưng, C = 10, `log1p` cả 33 cột (D15), không trọng số lớp: mức sàn tuyến tính, kỳ vọng trên cây nông B03 (0,2989) và dưới RF/LightGBM | Val macro-F1 **0,4746 ± 0,0000** (5 seed; lớp đa số 0,0421) · recall `ddos` 92,1%, `xss` 81,2%, `Benign` 80,5%, `password` 71,0%, `injection` 40,1%, `mitm` 24,5%, `ransomware` 20,5%, `scanning` 16,6%, `dos` 11,7%, `backdoor` 0% · train 5,3 s, infer 0,04 s | Xác nhận giả thuyết: cao hơn B03 nhưng thấp xa RF (0,77) và LightGBM (0,79); `dos`, `scanning`, `backdoor` phần lớn bị đoán thành `Benign`, cho thấy ranh giới giữa các lớp không tuyến tính. Độ lệch chuẩn 0 vì solver lbfgs tất định, seed không đổi kết quả | TV1 | TV4 |

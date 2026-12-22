# Quản trị rủi ro

**Cách dùng:**
- Khi xong một mục backlog, người theo dõi xem lại *dấu hiệu sớm* của rủi ro mình phụ trách và ghi rủi ro cần chú ý vào nhật ký từng bước trong [`progress.md`](progress.md#nhật-ký-từng-bước).
- Khi một dấu hiệu sớm xuất hiện, ghi vào bảng *Sự cố đã xảy ra* bên dưới, kèm việc đã làm.
- Rủi ro mới thì thêm dòng với ID tiếp theo; không xóa dòng cũ, rủi ro hết hiệu lực thì đổi *Trạng thái* thành *Đã đóng*.

## Sổ rủi ro

| ID | Rủi ro | Dấu hiệu sớm | Biện pháp | Người theo dõi | Trạng thái |
|---|---|---|---|---|---|
| R1 | Phát hiện rò rỉ dữ liệu muộn | macro-F1 gần 1 bất thường ở các mô hình mạnh (B05–B08); cây nông (B03) dùng cột định danh, hoặc điểm của một lớp giảm mạnh khi loại cột nghi vấn (cây sâu ≤ 3 có tối đa 8 lá nên macro-F1 trên 10 lớp bị trần 0,80, không dùng ngưỡng "gần 1" cho cây nông); đặc trưng SHAP đứng đầu là định danh (IP, port, mã ngẫu nhiên) | EDA và phép thử cây (B03) làm **trước** Cổng 1; khử trùng lặp; bỏ cột định danh; test khóa tới Cổng 3; `load_split()` kiểm tra checksum | TV4 | Đang theo dõi |
| R2 | Phạm vi deep learning phình ra | MLP chiếm phần lớn thời gian; có đề xuất kiến trúc mới | Chỉ làm MLP cơ bản (D14 trong `decisions.md`); CNN/LSTM thuộc nhóm Won't | TV1 | Đang theo dõi |
| R3 | Dồn việc vào một người | Một người giữ nhiều mục "Đang làm"; người khác phải chờ | Mỗi mục có một người phụ trách và một người đọc lại khác nhau; xem lại phân công mỗi tuần | TV1 | Đang theo dõi |
| R4 | Dồn viết báo cáo vào cuối | Experiment log thiếu diễn giải; `decisions.md` không cập nhật | Viết diễn giải ngay khi run xong (Definition of Done); mỗi cổng kèm bản nháp một phần báo cáo | TV1 | Đang theo dõi |
| R5 | Thành viên không trả lời được câu hỏi về phần của người khác | Chỉ người làm hiểu kết quả của mình | Definition of Done bắt buộc có người đọc lại; họp nhóm luân phiên trình bày phần của người khác | TV1 | Đang theo dõi |
| R6 | Máy thiếu RAM hoặc chạy quá lâu | `prepare` hoặc train tràn RAM; một run mất hàng giờ | `prepare` chạy một lần rồi chia sẻ parquet qua Drive; dự phòng lấy mẫu train nếu một lần fit RF quá 15 phút (D09 hiện không lấy mẫu; B06 fit lâu nhất 129 giây); đo thời gian run đầu tiên trước khi tinh chỉnh | TV3 | Đang theo dõi |

## Sự cố đã xảy ra

| Ngày | Rủi ro | Chuyện gì xảy ra | Đã làm gì | Người ghi |
|---|---|---|---|---|
| 2026-12-17 | R1, R4 | Kiểm tra chéo các cột trên CSV gốc cho thấy nProbe ghi sai nhiều cột (tràn số `uint32`, rác bộ nhớ, cột trùng 100%); cây scikit-learn lỗi vì giá trị vượt `float32`. Dữ liệu B02 lần 1 và kết quả B03 lần 1 không dùng được | Thêm `src/repair.py`, bỏ thêm 6 cột (D15), chạy lại B02 (PR #5) rồi B03 (PR #6); ghi chú trong experiment log rằng các run trên B02 cũ không so sánh được | TV1 |
| 2026-12-19 | R4 | Hai commit của B06 (`2d7b9cd`, `451bd6b`) bị đổi message sau khi đã chạy, nên `meta.json` của hai run trỏ tới commit không còn trong lịch sử git; sau đó nhánh còn rebase lên `main` | Ghi rõ commit cũ, commit mới và việc code RF không đổi trong `experiment_log.md` và `progress.md`. Từ nay: đã chạy trên commit nào thì không đổi message hay rebase commit đó trước khi ghi log | TV1 |
| 2026-12-20 | R4 | B05: lbfgs chưa hội tụ ở `max_iter` = 100 trong mọi lần thử, macro-F1 thấp hơn thực tế (0,4746) | Tăng `max_iter` lên 1000, tinh chỉnh và chạy lại 5 seed (0,5128); hai run cũ đánh dấu "đã thay thế" trong experiment log | TV1 |
| 2026-12-22 | R6 | B15: lượt test MLP đầu tiên (`20261222-1101_mlp_e9da166`) segfault trong `libomp.dylib` ngay khi bắt đầu, vì torch, scikit-learn và LightGBM nạp nhiều bản OpenMP trong cùng tiến trình trên macOS. Chưa có kết quả test nào được sinh ra | Tái hiện trên train/val: mặc định lỗi 4/4 lần, đặt `OMP_NUM_THREADS=1` chạy được 4/4 lần. Chạy lại MLP trên cùng commit với biến này; giữ thư mục run hỏng và ghi vào experiment log | TV1 |

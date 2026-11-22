# Backlog thí nghiệm

File này liệt kê những việc cần làm. Cách làm một mục thì xem [`workflow.md`](workflow.md); các cổng quyết định và hạn chót xem [`progress.md`](progress.md); rủi ro xem [`risks.md`](risks.md).

**MoSCoW** là cách xếp mức ưu tiên cho từng mục:

| Mức | Ý nghĩa |
|---|---|
| **Must** | Bắt buộc. Thiếu mục này thì đồ án không trả lời được câu hỏi nghiên cứu |
| **Should** | Nên làm, quan trọng nhưng không làm hỏng kết quả chính nếu bỏ |
| **Could** | Làm nếu còn thời gian. Phân tích thêm, giúp báo cáo sâu hơn |
| **Won't** | Không làm trong đồ án này, nhưng có ghi lại để thống nhất phạm vi |

Khi thiếu thời gian, bỏ Could trước rồi mới tới Should; Must không được bỏ.

**Trạng thái:** Chưa làm · Đang làm · Chờ đọc lại · Xong.

| ID | Câu hỏi | Người phụ trách | Người đọc lại | MoSCoW | Cổng | Trạng thái |
|---|---|---|---|---|---|---|
| B01 | EDA để chốt giao thức. Câu hỏi chi tiết nằm trong `notebooks/01_eda.ipynb`: tên cột nhãn và tên lớp, phân bố lớp, dòng trùng lặp, dòng trùng nhưng khác nhãn, có cột thời gian không, mức độ "chỉ ra lớp" của các cột nghi rò rỉ | TBD | TBD | Must | trước Cổng 1 | Chưa làm |
| B02 | Chạy `prepare` với giao thức tạm, ghi checksum, đưa file parquet lên Drive chung | TBD | TBD | Must | trước Cổng 1 | Chưa làm |
| B03 | **Phép thử rò rỉ:** cây quyết định độ sâu ≤ 3 đạt macro-F1 bao nhiêu? Nếu gần 1 thì luật của cây dựa vào cột nào? Có thể thử thêm các yếu tố khác để đánh giá toàn diện hơn về dữ liệu trước khi đi vào train | TBD | TBD | Must | trước Cổng 1 | Chưa làm |
| B04 | Logistic regression trên toàn bộ đặc trưng đạt macro-F1 bao nhiêu (mức sàn của mô hình tuyến tính)? | TBD | TBD | Must | sau Cổng 1 | Chưa làm |
| B05 | Random Forest trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? | TBD | TBD | Must | sau Cổng 1 | Chưa làm |
| B06 | LightGBM trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? | TBD | TBD | Must | sau Cổng 1 | Chưa làm |
| B07 | MLP (PyTorch) trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? Phạm vi theo Cổng 2 | TBD | TBD | Must | trước Cổng 2 | Chưa làm |
| B08 | TreeSHAP trên LightGBM (chỉ dùng train/val): top-k đặc trưng là cột nào? Chọn k ở mức nào trên val để macro-F1 không giảm quá ngưỡng (ngưỡng: [D13](decisions.md#d13--các-câu-hỏi-giao-thức-nhỏ-còn-mở))? | TBD | TBD | Must | sau Cổng 1 | Chưa làm |
| B09 | Train lại LR, RF, LGBM, MLP chỉ với top-k đặc trưng SHAP: macro-F1 và thời gian train/infer đổi thế nào so với toàn bộ đặc trưng? | TBD | TBD | Must | trước Cổng 3 | Chưa làm |
| B10 | Trọng số lớp có tăng recall của Ransomware, MITM, Backdoor mà không làm giảm macro-F1 không? | TBD | TBD | Should | sau Cổng 1 | Chưa làm |
| B11 | Viết script tổng hợp `runs/` thành bảng mean ± std cho báo cáo | TBD | TBD | Should | trước Cổng 3 | Chưa làm |
| B12 | Đánh giá test một lần cho mọi cấu hình cuối | TBD | TBD | Must | Cổng 3 | Chưa làm |
| B13 | Xếp hạng đặc trưng theo TreeSHAP có khác xếp hạng theo gain importance của LightGBM không? | TBD | TBD | Could | trước Cổng 3 | Chưa làm |
| B14 | Phân tích lỗi: những cặp lớp nào hay bị nhầm (ví dụ DoS ↔ DDoS), và vì sao? | TBD | TBD | Could | trước Cổng 3 | Chưa làm |
| B15 | Công cụ tinh chỉnh dùng chung cho B04–B07: chạy N bộ siêu tham số với một seed, chỉ đánh giá trên val, ghi lại từng lần thử (commit, checksum như `src.experiment`) và in bộ tốt nhất để chép vào config. Ngân sách theo `tuning_budget` (D12) | TBD | TBD | Must | trước Cổng 1 | Chưa làm |
| — | XGBoost, CatBoost, CNN, LSTM | — | — | Won't | — | Không làm (D02) |

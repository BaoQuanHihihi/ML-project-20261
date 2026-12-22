# Backlog thí nghiệm

File này liệt kê những việc cần làm. Cách làm một mục thì xem [`workflow.md`](workflow.md); các cổng quyết định và nhật ký từng bước xem [`progress.md`](progress.md); rủi ro xem [`risks.md`](risks.md).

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
| B01 | EDA để chốt giao thức. Câu hỏi chi tiết nằm trong `src/eda.py` (Q1–Q8): tên cột nhãn và tên lớp, phân bố lớp, dòng trùng lặp, dòng trùng nhưng khác nhãn, có cột thời gian không, mức độ "chỉ ra lớp" của các cột nghi rò rỉ | TV2 | TV1 | Must | trước Cổng 1 | Xong |
| B02 | Chạy `prepare` với giao thức tạm, ghi checksum, đưa file parquet lên Drive chung. Đã chạy lại theo D11 và D15 (bỏ 11 cột, sửa giá trị lỗi của nProbe); file mới đã đưa lên Drive | TV1 | TV2 | Must | trước Cổng 1 | Xong |
| B03 | **Phép thử rò rỉ:** đo macro-F1 và recall từng lớp trên val với cây quyết định độ sâu 1–3 (thường và cân bằng trọng số lớp), đọc luật cây, so sánh khi bỏ cặp TTL; chẩn đoán từng cột, dấu vân tay lớp hiếm và dấu vết sửa dữ liệu (`src/leakage.py`). Đã chạy lại trên B02 mới; kết quả ở D11 | TV4 | TV2 | Must | trước Cổng 1 | Xong |
| B04 | Công cụ tinh chỉnh dùng chung cho B05–B08: chạy N bộ siêu tham số với một seed, chỉ đánh giá trên val, ghi lại từng lần thử và in bộ tốt nhất để chép vào config. Ngân sách theo `tuning_budget` (D12). Đã làm: `python -m src.tune` | TV1 | Cả nhóm | Must | trước Cổng 1 | Xong |
| B05 | Logistic regression trên toàn bộ đặc trưng đạt macro-F1 bao nhiêu (mức sàn của mô hình tuyến tính)? Đã làm: val macro-F1 0,5128 ± 0,0000 | TV2 | TV4 | Must | sau Cổng 1 | Xong |
| B06 | Random Forest trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? Đã làm: val macro-F1 0,7708 ± 0,0020 | TV4 | TV1 | Must | sau Cổng 1 | Xong |
| B07 | LightGBM trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? Đã làm: `LightGBMModel` dừng sớm theo macro-F1 val, không gian tìm kiếm ở D12, run `20261219-1047_lgbm_e61463c` (không trọng số lớp), val macro-F1 0,7879 ± 0,0021 | TV3 | TV2 | Must | sau Cổng 1 | Xong |
| B08 | MLP (PyTorch) trên toàn bộ đặc trưng: macro-F1, recall lớp hiếm, thời gian? Phạm vi: MLP cơ bản ([D14](decisions.md#d14--phạm-vi-mlp-dừng-ở-mlp-cơ-bản)). Đã làm: `MLPModel` (`log1p` → `StandardScaler` dùng chung với B05), run `20261220-0928_mlp_adb40b1`, val macro-F1 0,7406 ± 0,0085 | TV3 | TV1 | Must | trước Cổng 2 | Xong |
| B09 | Trọng số lớp có tăng recall của Ransomware, MITM, Backdoor mà không làm giảm macro-F1 không? Tham khảo trước: lượt tinh chỉnh B07 bản đầu `20261219-0048_lgbm_tune_4d64917` có 10 lần thử LightGBM `balanced` (recall `dos` tăng, precision `dos`/`scanning` giảm, macro-F1 thấp hơn); chỉ là gợi ý, không thay cho thí nghiệm B09. Đã làm: RF, LightGBM, LR với `balanced` và `balanced_sqrt`, giữ params (`configs/b09/`). Recall lớp hiếm tăng nhưng precision giảm; macro-F1 val giảm ở LightGBM (-0,0072 đến -0,0117), ngang ở RF `balanced_sqrt` (+0,0003); giữ không trọng số ([D17](decisions.md#d17--trọng-số-lớp-b09-giữ-không-trọng-số)) | TV1 (nhận thay TV3, cả nhóm đồng ý) | TV4 | Should | sau Cổng 1 | Xong |
| B10 | TreeSHAP trên LightGBM (không đụng test): top-k đặc trưng là cột nào? Cách làm: LightGBM train trên train; TreeSHAP chế độ path-dependent (không cần background); tính SHAP trên mẫu **cân bằng theo lớp** của train (tối đa khoảng 5.000 dòng mỗi lớp, lớp ít hơn thì lấy hết), xếp hạng đặc trưng theo `mean SHAP`; val chỉ dùng để chấm macro-F1 theo k. Vẽ biểu đồ macro-F1 trên val (mean ± std qua các seed) theo số đặc trưng k; nhóm dựa vào biểu đồ để chọn k và ghi lý do vào `decisions.md` ([D13](decisions.md#d13--các-câu-hỏi-giao-thức-nhỏ-còn-mở)). Đã làm: chạy tái lập nguồn 33 cột (`20261220-2251_lgbm_4236f5c`: 0,7879 ± 0,0021), đối chứng 29 cột bỏ 4 cột dấu vân tay (`20261220-2303_lgbm_4236f5c`: 0,7787 ± 0,0026) và TreeSHAP + đường cong top-k (`20261220-2319_shap_4236f5c`: Spearman 0,9912); TV1 duyệt `k* = 8` (0,7762 ± 0,0042, [D16](decisions.md#d16--chọn-top-k-đặc-trưng-từ-treeshap-b10)) | TV2 | TV3 | Must | sau Cổng 1 | Xong |
| B11 | Train lại LR, RF, LGBM, MLP chỉ với top-k đặc trưng SHAP: macro-F1 và thời gian train/infer đổi thế nào so với toàn bộ đặc trưng? Đã làm: top-8 theo D16, giữ nguyên siêu tham số (D12), chạy lại cả mốc 33 cột trên cùng máy, cùng commit `c683a59` để đo thời gian. Macro-F1 val: LR 0,5111 → 0,3071, RF 0,7708 → 0,7585, LightGBM 0,7879 → 0,7762, MLP 0,7406 → 0,7089 ([experiment log](experiment_log.md)) | TV3 và TV4 | TV1 | Must | trước Cổng 3 | Xong |
| B12 | Xếp hạng đặc trưng theo TreeSHAP có khác xếp hạng theo gain importance của LightGBM không? Hoãn sang sau Cổng 3, chỉ dùng train/val ([D18](decisions.md#d18--hoãn-b12b13-làm-b14-cùng-b15-và-danh-sách-cấu-hình-cuối-cho-cổng-3)). Đã làm: `python -m src.gain_ranking`. Khác ít: Spearman 0,9218, top-8 chung 7/8 cột; LightGBM với top-8 theo gain đạt val macro-F1 0,7498 ± 0,0023 (top-8 SHAP 0,7762 ± 0,0042) | TV1 (nhận thay TV2, cả nhóm đồng ý) | TV4 | Could | sau Cổng 3 | Xong |
| B13 | Phân tích lỗi: những cặp lớp nào hay bị nhầm (ví dụ DoS ↔ DDoS), và vì sao? Hoãn sang sau Cổng 3, chỉ dùng train/val (D18). Đã làm: `python -m src.error_analysis`. Nhầm nhiều nhất là `scanning`→`Benign` (37,1%, sát ranh giới) và `dos`→`xss` (33,0%, dòng trùng đặc trưng khác nhãn); DoS ↔ DDoS hầu như không nhầm (1,7% và 0,3%) | TV1 (nhận thay TV4, cả nhóm đồng ý) | TV3 | Could | sau Cổng 3 | Xong |
| B14 | Viết script tổng hợp `runs/` thành bảng mean ± std cho báo cáo. Đã làm: `python -m src.summarize` | TV1 | TV4 | Should | Cổng 3 (cùng B15, D18) | Xong |
| B15 | Đánh giá test một lần cho mọi cấu hình cuối (9 cấu hình, danh sách ở D18). Đã làm: LightGBM 33 cột cao nhất, test macro-F1 0,7682 ± 0,0020; bảng đầy đủ ở [`progress.md`](progress.md#b15--đánh-giá-test) | TV1 | TV2 | Must | Cổng 3 | Xong |
| B16 | LightGBM có còn hơn Random Forest khi chia dữ liệu khác đi không? Làm thêm sau khi xem test, chỉ dùng train và val, không đổi cấu hình cuối ([D19](decisions.md#d19--cross-validation-5-phần-cho-rf-và-lightgbm-b16-làm-sau-khi-xem-test)). Đã làm: `python -m src.cross_validate`. Có: LightGBM cao hơn 5/5 lượt, macro-F1 0,7888 ± 0,0129 so với 0,7682 ± 0,0092 | TV1 | — (TV1 tự duyệt) | Could | sau Cổng 3 | Xong |
| — | XGBoost, CatBoost, CNN, LSTM | — | — | Won't | — | Không làm |

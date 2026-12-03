# Tiến độ

File này gồm bốn phần:

| Phần | Trả lời câu hỏi | Cập nhật khi nào |
|---|---|---|
| [Các mốc](#các-mốc) | Dự án phải xong gì, trước hạn nào? | Khi đổi hạn hoặc qua một cổng |
| [Ba cổng quyết định](#ba-cổng-quyết-định) | Điều kiện để qua mỗi cổng là gì? | Hiếm khi đổi |
| [Bảng tiến độ](#bảng-tiến-độ) | Công việc đang nhanh hay chậm so với kế hoạch? | Cuối mỗi tuần |
| [Biên bản họp](#biên-bản-họp) | Buổi họp đã bàn gì, chốt gì, giao việc gì? | Sau mỗi buổi họp |

Trạng thái của từng mục nằm ở cột *Trạng thái* trong [`backlog.md`](backlog.md), không ghi lại ở đây.

## Các mốc

| Mốc | Hạn | Mục backlog cần xong | Trạng thái |
|---|---|---|---|
| Cổng 1 — Khóa giao thức | 2026-12-06 (CN, cuối tuần 13) | B01–B03 | Chưa tới |
| Cổng 2 — Phạm vi deep learning | 2026-12-11 (T6, cuối tuần 14) | B05–B08 | Chưa tới |
| Cổng 3 — Mở tập test | 2026-12-17 (T5, giữa tuần 15) | B09–B14 (B15 làm tại cổng) | Chưa tới |
| Xong báo cáo | 2026-12-31 (T5, tuần 17) | B15 | Chưa tới |

Hạn nộp là 2026-12-31 (T5, tuần 17). Từ Cổng 3 tới hạn nộp còn 14 ngày, nhưng báo cáo vẫn nên viết dần ở mỗi cổng (biện pháp của R4 trong [`risks.md`](risks.md)).

## Ba cổng quyết định

### Cổng 1 — Khóa giao thức

**Điều kiện vào:**
- B01 xong: mọi câu hỏi Q1–Q8 trong `src/eda.py` đã có trả lời, số liệu đã chép sang `decisions.md`.
- B02 và B03 xong. Nếu B03 phát hiện rò rỉ thì sửa `drop_columns`, rồi chạy lại B02 và B03.
- Các quyết định #1–#4 đã chốt trong [`decisions.md`](decisions.md).
- `configs/protocol.yaml` không còn `TBD`, checksum đã ghi, các file đã có trên Drive chung.
- `pytest` pass.

**Đầu ra:**
- Khóa giao thức.
- Từ đây, sửa giao thức phải được cả nhóm đồng ý (xem [`evaluation_protocol.md`](evaluation_protocol.md) §1).

### Cổng 2 — Phạm vi deep learning

- **Câu hỏi:** đầu tư thêm cho MLP như tinh chỉnh sâu hơn, kỹ thuật cho lớp hiếm... hay dừng ở MLP cơ bản?
- **Đã quyết trước:** dừng ở **MLP cơ bản**, không đầu tư thêm (xem [`decisions.md`](decisions.md) D14, trong đó có định nghĩa MLP cơ bản).
- **Cổng 2 còn dùng để:** xác nhận B05–B08 đã xong và đạt Definition of Done, trước khi dồn sức cho B09–B14.
- **Đầu vào:** kết quả B05–B08 trên val (mean ± std, recall lớp hiếm, thời gian).
- **Đầu ra:** ghi kết quả kiểm tra vào biên bản họp. Chỉ khi nhóm muốn đổi D14 mới thêm mục mới vào `decisions.md`.
- Ngoài phạm vi: CNN, LSTM (xem `decisions.md` D02).

### Cổng 3 — Mở tập test một lần và đóng băng thí nghiệm

- **Điều kiện vào:** mọi cấu hình cuối (mô hình × tập đặc trưng) đã commit, đạt Definition of Done (xem [`workflow.md`](workflow.md) §4) và được liệt kê trước khi mở test.
- **Cách làm:**
  1. Tạo một commit đặt `test_set_open: true`.
  2. Chạy mỗi cấu hình cuối bằng `python -m src.experiment <tên config> --test`, **mỗi cấu hình đúng một lần**. Mô hình vẫn train trên train, không gộp val (D13).
- **Sau Cổng 3:**
  - Không sửa mô hình, siêu tham số hay tập đặc trưng dựa trên kết quả test.
  - Phân tích làm thêm phải ghi rõ là "sau khi xem test".

## Bảng tiến độ

So sánh **kế hoạch với thực tế** theo tuần, để phát hiện sớm việc bị chậm. Mỗi tuần một dòng, ghi vào cuối tuần.

- **Kế hoạch:** các mục backlog dự kiến xong trong tuần, chốt ở đầu tuần.
- **Thực tế:** các mục đã chuyển sang *Xong* trong tuần.

| Tuần | Thời gian | Kế hoạch | Thực tế | Chênh lệch và nguyên nhân | Hướng xử lý |
|---|---|---|---|---|---|

## Biên bản họp

Ghi lại **những gì đã bàn và đã chốt** trong từng buổi họp. Biên bản không đánh giá tiến độ, việc đó thuộc bảng tiến độ ở trên.

- Quyết định ảnh hưởng tới dự án thì ghi thêm một mục vào [`decisions.md`](decisions.md); biên bản chỉ ghi mã quyết định.
- Việc được giao thì cập nhật luôn cột *Người phụ trách* trong [`backlog.md`](backlog.md).
- Buổi họp mới nhất ở trên cùng, chép theo mẫu bên dưới.

<!-- Mẫu biên bản: chép khối dưới đây, bỏ dấu comment
### Họp ngày YYYY-MM-DD

- **Thành phần:** TV1, TV2, TV3, TV4 (vắng: …)
- **Người ghi biên bản:** TVx

**Nội dung thảo luận:**
1. …

**Kết luận:**
- … (quyết định: Dxx)

**Rủi ro cần chú ý:** Rx — … (xem risks.md)

**Việc được giao:**

| Việc | Mục backlog | Người phụ trách | Hạn |
|---|---|---|---|
| … | Bxx | TVx | YYYY-MM-DD |
-->

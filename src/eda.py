"""EDA NF-ToN-IoT-v2 (backlog B01): trả lời các câu hỏi cần thiết để chốt giao thức ở Cổng 1.

    python -m src.eda              # chạy mọi câu hỏi Q1–Q8
    python -m src.eda q3 q6        # chỉ chạy Q3 và Q6
    python -m src.eda --list       # xem danh sách câu hỏi, không nạp dữ liệu
    python -m src.eda --memory-limit 1GB   # máy yếu: giới hạn RAM thấp hơn (mặc định 2GB)

Dùng DuckDB: CSV gốc (17 triệu dòng) được nạp một lần vào bảng `raw` lưu trên đĩa, mỗi câu hỏi
là một truy vấn SQL. RAM bị giới hạn theo --memory-limit; vượt mức thì DuckDB ghi tạm ra đĩa
(cần khoảng 2 GB đĩa trống). Đã đo: toàn bộ thao tác chạy được trong giới hạn 1 GB.

Quy tắc:
- Chỉ dùng cho EDA. Không train hay tinh chỉnh mô hình ở đây; mọi mô hình chạy qua src.experiment.
- Trước Cổng 1: được EDA trên toàn bộ dữ liệu gốc, nhưng chỉ để quyết định giao thức
  (quyết định #1–#3, tên cột nhãn, tên lớp).
- Sau Cổng 1: chỉ phân tích trên train (load_split()), không nhìn val/test.
- Kết quả chỉ in ra màn hình. Số liệu dùng để quyết định phải chép sang docs/decisions.md
  (D09–D11, D13) và configs/protocol.yaml.

Khi xong B01, điền bảng này vào docs/decisions.md:

| Quyết định               | Bằng chứng từ EDA | Đề xuất chốt |
|--------------------------|-------------------|--------------|
| target, class_names      |                   |              |
| #1 Kích thước mẫu        |                   |              |
| #2 Chia tập, khử trùng lặp |                 |              |
| #3 Cột loại bỏ           |                   |              |
| D13 Dòng trùng khác nhãn |                   |              |
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import duckdb

from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, is_tbd, load_protocol, use_utf8_console

DEFAULT_RAW_FILE = "data/raw/NF-ToN-IoT-v2.csv"  # dùng khi dataset.raw_file còn TBD
DEFAULT_MEMORY_LIMIT = "2GB"  # vượt mức này DuckDB ghi tạm ra đĩa thay vì làm treo máy
DEFAULT_THREADS = 4
MEMORY_LIMIT_PATTERN = re.compile(r"\d+(\.\d+)?(KB|MB|GB|TB)", re.IGNORECASE)
RAW_TABLE = "raw"
SUSPECTED_LEAK_COLUMNS = (
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "DNS_QUERY_ID",
    "MIN_TTL",
    "MAX_TTL",
)

Connection = duckdb.DuckDBPyConnection


@dataclass(frozen=True)
class Question:
    title: str
    checklist: tuple[str, ...]
    run: Callable[[Connection], None]


# ---------------------------------------------------------------------------
# Nạp dữ liệu
# ---------------------------------------------------------------------------


def raw_path(protocol: Protocol) -> Path:
    raw_file = protocol.get("dataset.raw_file", default=None)
    return protocol.resolve(DEFAULT_RAW_FILE if raw_file is None or is_tbd(raw_file) else raw_file)


def load_raw(protocol: Protocol, *, work_dir: Path, memory_limit: str = DEFAULT_MEMORY_LIMIT) -> Connection:
    """Nạp CSV gốc một lần vào bảng `raw` của DuckDB và trả về kết nối.

    Bảng lưu trong một file DuckDB ở work_dir (trên đĩa, đã nén), nên RAM chỉ dùng tới memory_limit.
    Thứ tự dòng giữ nguyên như CSV: cột ẩn `rowid` là số thứ tự dòng (bắt đầu từ 0).
    """
    path = raw_path(protocol)
    if not path.exists():
        raise FileNotFoundError(f"File dữ liệu gốc không tồn tại: {path}")
    work_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(work_dir / "eda.duckdb"))
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {DEFAULT_THREADS}")
    con.execute("SET temp_directory = ?", [str(work_dir / "spill")])
    con.execute(f"CREATE TABLE {RAW_TABLE} AS SELECT * FROM read_csv(?)", [str(path)])
    rows, columns = con.execute(
        f"SELECT (SELECT count(*) FROM {RAW_TABLE}), "
        f"(SELECT count(*) FROM information_schema.columns WHERE table_name = '{RAW_TABLE}')"
    ).fetchone()
    print(f"Đã nạp {path.name} vào bảng '{RAW_TABLE}': {rows:,} dòng × {columns} cột (giới hạn RAM {memory_limit})")
    return con


# ---------------------------------------------------------------------------
# Các câu hỏi — phần phân tích là việc của B01
#
# Mỗi hàm nhận kết nối DuckDB có bảng `raw` (toàn bộ CSV gốc). Ví dụ:
#     con.sql("SELECT Attack, count(*) AS n FROM raw GROUP BY Attack ORDER BY n DESC").show()
#     frame = con.sql("SELECT ...").df()      # khi cần pandas, chỉ lấy kết quả đã thu gọn
# ---------------------------------------------------------------------------


def q1_columns(con: Connection) -> None:
    # TODO (B01): gợi ý DESCRIBE raw
    pass


def q2_class_distribution(con: Connection) -> None:
    # TODO (B01)
    pass


def q3_duplicates(con: Connection) -> None:
    # TODO (B01): gợi ý SELECT DISTINCT <các cột còn lại sau khi bỏ cột>
    pass


def q4_conflicting_labels(con: Connection) -> None:
    # TODO (B01): gợi ý GROUP BY <các đặc trưng> HAVING count(DISTINCT Attack) > 1
    pass


def q5_data_quality(con: Connection) -> None:
    # TODO (B01): gợi ý SUMMARIZE raw
    pass


def q6_leak_columns(con: Connection) -> None:
    # TODO (B01): dùng SUSPECTED_LEAK_COLUMNS
    pass


def q7_row_order(con: Connection) -> None:
    # TODO (B01): cột ẩn rowid là thứ tự dòng trong CSV
    pass


def q8_memory(con: Connection) -> None:
    # TODO (B01): RAM khi prepare (pandas) và khi train; có thể đo trên mẫu rồi nhân lên
    pass


QUESTIONS: dict[str, Question] = {
    "q1": Question(
        "Cột và kiểu dữ liệu → target, class_names, quyết định #2",
        (
            "Có đúng 43 đặc trưng NetFlow v2 + 2 cột nhãn không? Tên cột nhãn đa lớp và nhãn nhị phân là gì?",
            "Tên chính xác (kể cả hoa/thường) của các lớp?",
            "Có cột thời gian không? Nếu không có thì không chia theo thời gian được.",
        ),
        q1_columns,
    ),
    "q2": Question(
        "Phân bố lớp → quyết định #1",
        (
            "Số dòng mỗi lớp; so với bài báo (Benign 6.099.469 … Ransomware 3.425).",
            "Với tỷ lệ chia và cách lấy mẫu đề xuất, mỗi lớp hiếm còn bao nhiêu dòng trong train/val/test?",
        ),
        q2_class_distribution,
    ),
    "q3": Question(
        "Trùng lặp → quyết định #2",
        (
            "Số dòng trùng hoàn toàn (mọi cột).",
            "Số dòng trùng sau khi bỏ các cột đề xuất loại (IP, port, nhãn nhị phân): tổng và theo từng lớp.",
            "Sau khử trùng lặp, mỗi lớp còn bao nhiêu dòng?",
        ),
        q3_duplicates,
    ),
    "q4": Question(
        "Trùng đặc trưng nhưng khác nhãn → D13",
        ("Bao nhiêu nhóm dòng trùng đặc trưng (sau khi bỏ cột) nhưng khác nhãn? Giữa những lớp nào?",),
        q4_conflicting_labels,
    ),
    "q5": Question(
        "Chất lượng dữ liệu",
        (
            "Giá trị thiếu, inf, giá trị âm bất thường.",
            "Cột hằng (chỉ một giá trị) hoặc gần hằng.",
        ),
        q5_data_quality,
    ),
    "q6": Question(
        "Cột nghi rò rỉ → quyết định #3",
        (
            f"Với {', '.join(SUSPECTED_LEAK_COLUMNS)}: số giá trị khác nhau.",
            "Mỗi giá trị có gần như chắc chắn chỉ ra một lớp không? (ví dụ pd.crosstab giá trị × lớp).",
            "Đối chiếu với phép thử cây độ sâu ≤ 3 (B03).",
        ),
        q6_leak_columns,
    ),
    "q7": Question(
        "Thứ tự dòng",
        ("Dữ liệu có sắp theo lớp hoặc thời gian thu thập không? (quan trọng nếu lấy mẫu bằng head())",),
        q7_row_order,
    ),
    "q8": Question(
        "RAM và kích thước → quyết định #1",
        (
            "RAM sau khi bỏ cột và ép kiểu số nguyên (như prepare làm).",
            "RAM ước lượng khi train với cỡ mẫu train đề xuất.",
        ),
        q8_memory,
    ),
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_header(key: str, question: Question) -> None:
    print(f"\n=== {key.upper()}. {question.title}")
    for item in question.checklist:
        print(f"  - {item}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(prog="python -m src.eda", description="EDA để chốt giao thức (B01).")
    parser.add_argument(
        "questions",
        nargs="*",
        metavar="qN",
        help=f"câu hỏi cần chạy ({', '.join(QUESTIONS)}); bỏ trống = chạy tất cả",
    )
    parser.add_argument("--list", action="store_true", help="chỉ in danh sách câu hỏi, không nạp dữ liệu")
    parser.add_argument(
        "--memory-limit",
        default=DEFAULT_MEMORY_LIMIT,
        help=f"RAM tối đa cho DuckDB, ví dụ 1GB, 4GB (mặc định {DEFAULT_MEMORY_LIMIT})",
    )
    args = parser.parse_args(argv)
    unknown = [key for key in args.questions if key not in QUESTIONS]
    if unknown:
        parser.error(f"không có câu hỏi: {', '.join(unknown)} (có: {', '.join(QUESTIONS)})")
    if not MEMORY_LIMIT_PATTERN.fullmatch(args.memory_limit):
        parser.error(f"--memory-limit phải có dạng số + KB/MB/GB/TB, ví dụ 1GB (nhận: {args.memory_limit})")

    selected = args.questions or list(QUESTIONS)
    if args.list:
        for key in selected:
            _print_header(key, QUESTIONS[key])
        return 0

    protocol_path = PROJECT_ROOT / "configs" / "protocol.yaml"
    with tempfile.TemporaryDirectory(prefix="eda_") as work_dir:  # tự xóa khi xong
        try:
            con = load_raw(
                load_protocol(protocol_path, root=PROJECT_ROOT),
                work_dir=Path(work_dir),
                memory_limit=args.memory_limit,
            )
        except (FileNotFoundError, ProtocolError, duckdb.Error) as error:
            print(f"LỖI: {error}", file=sys.stderr)
            return 1
        try:
            for key in selected:
                _print_header(key, QUESTIONS[key])
                QUESTIONS[key].run(con)
        finally:
            con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

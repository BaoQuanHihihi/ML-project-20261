"""EDA NF-ToN-IoT-v2 (backlog B01): trả lời các câu hỏi cần thiết để chốt giao thức ở Cổng 1.

    python -m src.eda              # chạy mọi câu hỏi Q1–Q8
    python -m src.eda q3 q6        # chỉ chạy Q3 và Q6
    python -m src.eda --list       # xem danh sách câu hỏi, không nạp dữ liệu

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
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, is_tbd, load_protocol, use_utf8_console

DEFAULT_RAW_FILE = "data/raw/NF-ToN-IoT-v2.csv"  # dùng khi dataset.raw_file còn TBD
SUSPECTED_LEAK_COLUMNS = (
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "DNS_QUERY_ID",
    "MIN_TTL",
    "MAX_TTL",
)


@dataclass(frozen=True)
class Question:
    title: str
    checklist: tuple[str, ...]
    run: Callable[[pd.DataFrame], None]


# ---------------------------------------------------------------------------
# Nạp dữ liệu
# ---------------------------------------------------------------------------


def raw_path(protocol: Protocol) -> Path:
    raw_file = protocol.get("dataset.raw_file", default=None)
    return protocol.resolve(DEFAULT_RAW_FILE if raw_file is None or is_tbd(raw_file) else raw_file)


def load_raw(protocol: Protocol) -> pd.DataFrame:
    """Đọc toàn bộ CSV gốc (engine pyarrow cho nhanh). Cần nhiều RAM với dữ liệu thật."""
    path = raw_path(protocol)
    if not path.exists():
        raise FileNotFoundError(f"File dữ liệu gốc không tồn tại: {path}")
    frame = pd.read_csv(path, engine="pyarrow")
    ram_gb = frame.memory_usage(deep=True).sum() / 1e9
    print(f"Đã nạp {path.name}: {frame.shape[0]:,} dòng × {frame.shape[1]} cột, RAM {ram_gb:.2f} GB")
    return frame


# ---------------------------------------------------------------------------
# Các câu hỏi — phần phân tích là việc của B01
# ---------------------------------------------------------------------------


def q1_columns(df: pd.DataFrame) -> None:
    # TODO (B01)
    pass


def q2_class_distribution(df: pd.DataFrame) -> None:
    # TODO (B01)
    pass


def q3_duplicates(df: pd.DataFrame) -> None:
    # TODO (B01)
    pass


def q4_conflicting_labels(df: pd.DataFrame) -> None:
    # TODO (B01)
    pass


def q5_data_quality(df: pd.DataFrame) -> None:
    # TODO (B01)
    pass


def q6_leak_columns(df: pd.DataFrame) -> None:
    # TODO (B01): dùng SUSPECTED_LEAK_COLUMNS
    pass


def q7_row_order(df: pd.DataFrame) -> None:
    # TODO (B01)
    pass


def q8_memory(df: pd.DataFrame) -> None:
    # TODO (B01)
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
    args = parser.parse_args(argv)
    unknown = [key for key in args.questions if key not in QUESTIONS]
    if unknown:
        parser.error(f"không có câu hỏi: {', '.join(unknown)} (có: {', '.join(QUESTIONS)})")

    selected = args.questions or list(QUESTIONS)
    if args.list:
        for key in selected:
            _print_header(key, QUESTIONS[key])
        return 0

    try:
        df = load_raw(load_protocol(PROJECT_ROOT / "configs" / "protocol.yaml", root=PROJECT_ROOT))
    except (FileNotFoundError, ProtocolError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    for key in selected:
        _print_header(key, QUESTIONS[key])
        QUESTIONS[key].run(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())

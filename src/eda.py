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
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import duckdb
import pandas as pd

from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, is_tbd, load_protocol, use_utf8_console

DEFAULT_RAW_FILE = "data/raw/NF-ToN-IoT-v2.csv"  # dùng khi dataset.raw_file còn TBD
DEFAULT_MEMORY_LIMIT = "2GB"  # vượt mức này DuckDB ghi tạm ra đĩa thay vì làm treo máy
DEFAULT_THREADS = 4
MEMORY_LIMIT_PATTERN = re.compile(r"\d+(\.\d+)?(KB|MB|GB|TB)", re.IGNORECASE)
RAW_TABLE = "raw"
TARGET_COLUMN = "Attack"
BINARY_LABEL_COLUMN = "Label"
SUSPECTED_LEAK_COLUMNS = (
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "DNS_QUERY_ID",
    "MIN_TTL",
    "MAX_TTL",
)
PROPOSED_DROP_BASE = (
    BINARY_LABEL_COLUMN,
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
)
EXTRA_SUSPECTED_COLUMNS = ("DNS_QUERY_ID", "MIN_TTL", "MAX_TTL")
PROPOSED_SPLIT_RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}
PROPOSED_SAMPLING_MAX_ROWS = 1_000_000
PROPOSED_SAMPLING_KEEP_ALL_BELOW = 50_000
PAPER_CLASS_COUNTS: dict[str, int] = {
    "Benign": 6_099_469,
    "scanning": 3_781_419,
    "xss": 2_455_020,
    "ddos": 2_026_234,
    "password": 1_153_323,
    "dos": 712_609,
    "injection": 684_465,
    "backdoor": 16_809,
    "mitm": 7_723,
    "ransomware": 3_425,
}
_TIME_NAME_KEYWORDS = ("time", "timestamp", "date", "epoch")
_TIME_TYPE_KEYWORDS = ("DATE", "TIME", "TIMESTAMP")
_FLOAT_TYPE_KEYWORDS = ("FLOAT", "DOUBLE", "REAL")
_NUMERIC_TYPE_KEYWORDS = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "UHUGEINT",
    "FLOAT",
    "DOUBLE",
    "REAL",
    "DECIMAL",
)
_EXTREME_VALUE_THRESHOLD = 1e15
_NEAR_CONSTANT_THRESHOLD = 0.999
_MEMORY_SAMPLE_TARGET_ROWS = 100_000
_PREPARE_RAM_MULTIPLIER = 2.5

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
# Hàm phụ trợ truy vấn DuckDB
# ---------------------------------------------------------------------------


def _quote(identifier: str) -> str:
    """Bọc tên cột an toàn trong SQL."""
    return '"' + identifier.replace('"', '""') + '"'


def _schema(con: Connection) -> list[tuple[str, str]]:
    """Trả về danh sách (tên_cột, kiểu_dữ_liệu) của bảng raw."""
    return [(row[0], row[1]) for row in con.execute(f"DESCRIBE {RAW_TABLE}").fetchall()]


def _column_names(con: Connection) -> list[str]:
    return [name for name, _ in _schema(con)]


def _total_rows(con: Connection) -> int:
    return int(con.execute(f"SELECT count(*) FROM {RAW_TABLE}").fetchone()[0])


def _is_numeric_type(dtype: str) -> bool:
    upper = dtype.upper()
    return any(upper.startswith(prefix) for prefix in _NUMERIC_TYPE_KEYWORDS)


def _is_float_type(dtype: str) -> bool:
    upper = dtype.upper()
    return any(upper.startswith(prefix) for prefix in _FLOAT_TYPE_KEYWORDS)


def _format_bytes(num_bytes: float) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TB"


def _simulate_train_sampling(
    class_train_counts: Sequence[tuple[str, int]],
    *,
    max_rows: int = PROPOSED_SAMPLING_MAX_ROWS,
    keep_all_below: int = PROPOSED_SAMPLING_KEEP_ALL_BELOW,
) -> dict[str, int]:
    """Mô phỏng cách lấy mẫu train ở D09 (giữ nguyên lớp < keep_all_below)."""
    small_total = sum(count for _, count in class_train_counts if count < keep_all_below)
    large_total = sum(count for _, count in class_train_counts if count >= keep_all_below)
    budget = max(0, max_rows - small_total)
    fraction = 1.0 if large_total == 0 else min(1.0, budget / large_total)
    return {
        name: count if count < keep_all_below else int(round(count * fraction))
        for name, count in class_train_counts
    }


def _dedup_counts_by_class(
    con: Connection, drop_columns: Sequence[str], target: str
) -> tuple[int, list[tuple[str, int]]]:
    """Đếm số dòng còn lại sau khử trùng lặp (trên các cột còn lại + nhãn)."""
    cols = [c for c in _column_names(con) if c not in set(drop_columns)]
    cols_sql = ", ".join(_quote(c) for c in cols)
    q_target = _quote(target)
    rows = con.execute(
        f"SELECT {q_target}, count(*) AS n "
        f"FROM (SELECT DISTINCT {cols_sql} FROM {RAW_TABLE}) "
        f"GROUP BY {q_target} ORDER BY n DESC, {q_target}"
    ).fetchall()
    by_class = [(str(name), int(count)) for name, count in rows]
    return sum(count for _, count in by_class), by_class


def _print_split_simulation(
    class_counts: Sequence[tuple[str, int]],
    *,
    title: str,
) -> None:
    """In ước lượng số dòng train/val/test theo tỷ lệ 60/20/20 và lấy mẫu D09."""
    train_raw = [(name, int(round(count * PROPOSED_SPLIT_RATIOS["train"]))) for name, count in class_counts]
    sampled = _simulate_train_sampling(train_raw)
    print(
        f"\n{title} (tỷ lệ 60/20/20; lấy mẫu D09: max_rows={PROPOSED_SAMPLING_MAX_ROWS:,}, "
        f"keep_all_below={PROPOSED_SAMPLING_KEEP_ALL_BELOW:,}):"
    )
    print(f"  {'Lớp':<14} {'Tổng':>12} {'Train(gốc)':>12} {'Train(D09)':>12} {'Val(20%)':>12} {'Test(20%)':>12}")
    total_all = total_tr = total_s = total_v = total_te = 0
    for name, count in class_counts:
        tr = int(round(count * PROPOSED_SPLIT_RATIOS["train"]))
        va = int(round(count * PROPOSED_SPLIT_RATIOS["val"]))
        te = count - tr - va
        tr_s = sampled[name]
        total_all += count
        total_tr += tr
        total_s += tr_s
        total_v += va
        total_te += te
        print(f"  {name:<14} {count:>12,} {tr:>12,} {tr_s:>12,} {va:>12,} {te:>12,}")
    print(f"  {'TỔNG':<14} {total_all:>12,} {total_tr:>12,} {total_s:>12,} {total_v:>12,} {total_te:>12,}")


# ---------------------------------------------------------------------------
# Các câu hỏi — phần phân tích của B01
# ---------------------------------------------------------------------------


def q1_columns(con: Connection) -> None:
    schema = _schema(con)
    columns = [name for name, _ in schema]
    total = _total_rows(con)
    label_cols = [c for c in (BINARY_LABEL_COLUMN, TARGET_COLUMN) if c in columns]
    feature_cols = [c for c in columns if c not in label_cols]

    print(
        f"Tổng số dòng: {total:,} · Tổng số cột: {len(columns)} "
        f"({len(feature_cols)} đặc trưng + {len(label_cols)} cột nhãn: {', '.join(label_cols) or 'không tìm thấy'})"
    )

    print("\nDanh sách cột và kiểu dữ liệu (DESCRIBE raw):")
    for index, (name, dtype) in enumerate(schema, start=1):
        print(f"  {index:>2}. {name:<34} {dtype}")

    if TARGET_COLUMN in columns:
        classes = con.execute(
            f"SELECT {_quote(TARGET_COLUMN)}, count(*) AS n "
            f"FROM {RAW_TABLE} GROUP BY {_quote(TARGET_COLUMN)} ORDER BY n DESC, {_quote(TARGET_COLUMN)}"
        ).fetchall()
        class_list = [str(row[0]) for row in classes]
        print(f"\nCột nhãn đa lớp: '{TARGET_COLUMN}' ({len(class_list)} lớp, sắp theo số dòng giảm dần):")
        print(f"  class_names = {class_list}")
    else:
        print(f"\nCẢNH BÁO: không tìm thấy cột nhãn đa lớp '{TARGET_COLUMN}'.")

    if BINARY_LABEL_COLUMN in columns and TARGET_COLUMN in columns:
        q_label, q_target = _quote(BINARY_LABEL_COLUMN), _quote(TARGET_COLUMN)
        mismatch = int(
            con.execute(
                f"SELECT count(*) FROM {RAW_TABLE} "
                f"WHERE ({q_target} = 'Benign' AND {q_label} != 0) "
                f"   OR ({q_target} != 'Benign' AND {q_label} != 1)"
            ).fetchone()[0]
        )
        print(
            f"\nKiểm tra rò rỉ nhãn nhị phân '{BINARY_LABEL_COLUMN}': "
            f"{mismatch:,} dòng lệch quy tắc (Label = 0 ⇔ Attack = 'Benign')."
        )
        pairs = con.execute(
            f"SELECT {q_target}, {q_label}, count(*) AS n "
            f"FROM {RAW_TABLE} GROUP BY {q_target}, {q_label} ORDER BY n DESC"
        ).fetchall()
        for attack, label, count in pairs:
            print(f"  Attack={str(attack):<12} Label={label} : {int(count):>12,}")

    time_type_cols = [
        f"{name} ({dtype})"
        for name, dtype in schema
        if any(key in dtype.upper() for key in _TIME_TYPE_KEYWORDS)
    ]
    time_name_cols = [
        name for name in columns if any(key in name.lower() for key in _TIME_NAME_KEYWORDS)
    ]
    print("\nKiểm tra cột thời gian:")
    print(f"  - Cột có kiểu DATE/TIME/TIMESTAMP: {time_type_cols or 'Không có'}")
    print(f"  - Cột có tên chứa từ khóa thời gian ({', '.join(_TIME_NAME_KEYWORDS)}): {time_name_cols or 'Không có'}")
    if not time_type_cols and not time_name_cols:
        print("  → Kết luận: không có cột mốc thời gian, không chia tập theo thời gian được (phù hợp D10).")


def q2_class_distribution(con: Connection) -> None:
    columns = _column_names(con)
    if TARGET_COLUMN not in columns:
        print(f"Không tìm thấy cột nhãn '{TARGET_COLUMN}'.")
        return

    total = _total_rows(con)
    rows = con.execute(
        f"SELECT {_quote(TARGET_COLUMN)}, count(*) AS n "
        f"FROM {RAW_TABLE} GROUP BY {_quote(TARGET_COLUMN)} ORDER BY n DESC, {_quote(TARGET_COLUMN)}"
    ).fetchall()
    class_counts = [(str(name), int(count)) for name, count in rows]

    print(f"Phân bố lớp trên dữ liệu gốc (tổng {total:,} dòng):")
    print(f"  {'Lớp':<14} {'Số dòng':>12} {'Tỷ lệ':>9} {'Bài báo':>12} {'Chênh lệch':>12}")
    for name, count in class_counts:
        ratio = 100.0 * count / total if total else 0.0
        paper = PAPER_CLASS_COUNTS.get(name)
        paper_str = f"{paper:,}" if paper is not None else "—"
        diff_str = f"{count - paper:+,}" if paper is not None else "—"
        print(f"  {name:<14} {count:>12,} {ratio:>8.3f}% {paper_str:>12} {diff_str:>12}")

    _print_split_simulation(class_counts, title="Ước lượng trên dữ liệu GỐC (trước khử trùng lặp)")


def q3_duplicates(con: Connection) -> None:
    columns = _column_names(con)
    total = _total_rows(con)
    exact_unique = int(con.execute(f"SELECT count(*) FROM (SELECT DISTINCT * FROM {RAW_TABLE})").fetchone()[0])
    exact_dup = total - exact_unique
    exact_pct = 100.0 * exact_dup / total if total else 0.0
    print(
        f"Trùng hoàn toàn (mọi cột): {exact_dup:,} / {total:,} dòng ({exact_pct:.2f}%), "
        f"còn {exact_unique:,} dòng duy nhất."
    )

    if TARGET_COLUMN not in columns:
        return

    raw_by_class = {
        str(name): int(count)
        for name, count in con.execute(
            f"SELECT {_quote(TARGET_COLUMN)}, count(*) FROM {RAW_TABLE} GROUP BY {_quote(TARGET_COLUMN)}"
        ).fetchall()
    }

    base_drop = [c for c in PROPOSED_DROP_BASE if c in columns]
    scenarios: list[tuple[str, list[str]]] = [
        (f"Kịch bản A — bỏ đề xuất cơ bản ({', '.join(base_drop)})", base_drop)
    ]
    extra_present = [c for c in EXTRA_SUSPECTED_COLUMNS if c in columns]
    if extra_present:
        scenarios.append(
            (
                f"Kịch bản B — bỏ thêm cột nghi ngờ ({', '.join(base_drop + extra_present)})",
                base_drop + extra_present,
            )
        )

    for label, drop_cols in scenarios:
        after_total, after_by_class = _dedup_counts_by_class(con, drop_cols, TARGET_COLUMN)
        removed = total - after_total
        removed_pct = 100.0 * removed / total if total else 0.0
        print(f"\n{label}:")
        print(f"  Trước khử trùng: {total:,} · Sau khử trùng: {after_total:,} · Đã bỏ: {removed:,} ({removed_pct:.2f}%)")
        print(f"  {'Lớp':<14} {'Gốc':>12} {'Sau dedup':>12} {'Bị bỏ':>12} {'% bị bỏ':>9} {'% còn lại':>10}")
        for name, after_n in after_by_class:
            raw_n = raw_by_class.get(name, 0)
            drop_n = raw_n - after_n
            drop_p = 100.0 * drop_n / raw_n if raw_n else 0.0
            share_p = 100.0 * after_n / after_total if after_total else 0.0
            print(f"  {name:<14} {raw_n:>12,} {after_n:>12,} {drop_n:>12,} {drop_p:>8.2f}% {share_p:>9.3f}%")

        _print_split_simulation(after_by_class, title=f"Ước lượng chia tập sau khử trùng ({label.split(' — ')[0]})")


def _report_conflicting_labels(con: Connection, drop_columns: Sequence[str], title: str) -> None:
    columns = _column_names(con)
    drop_set = set(drop_columns) | {TARGET_COLUMN}
    features = [c for c in columns if c not in drop_set]
    if not features:
        print(f"{title}: không còn cột đặc trưng nào để kiểm tra.")
        return

    features_sql = ", ".join(_quote(c) for c in features)
    q_target = _quote(TARGET_COLUMN)
    summary_sql = (
        f"WITH groups AS ("
        f"  SELECT count(*) AS raw_rows, "
        f"         count(DISTINCT {q_target}) AS dedup_rows, "
        f"         string_agg(DISTINCT CAST({q_target} AS VARCHAR), ' | ' ORDER BY CAST({q_target} AS VARCHAR)) AS label_set "
        f"  FROM {RAW_TABLE} "
        f"  GROUP BY {features_sql} "
        f"  HAVING count(DISTINCT {q_target}) > 1"
        f") "
        f"SELECT count(*) AS n_groups, "
        f"       coalesce(sum(raw_rows), 0) AS total_raw_rows, "
        f"       coalesce(sum(dedup_rows), 0) AS total_dedup_rows "
        f"FROM groups"
    )
    n_groups, total_raw_rows, total_dedup_rows = con.execute(summary_sql).fetchone()
    print(f"\n{title} ({len(features)} đặc trưng):")
    print(
        f"  - Số nhóm đặc trưng trùng nhưng khác nhãn: {int(n_groups):,}\n"
        f"  - Tổng số dòng gốc thuộc các nhóm xung đột: {int(total_raw_rows):,}\n"
        f"  - Tổng số dòng sau khử trùng lặp (tương đương rows_with_conflicting_labels trong prepare): "
        f"{int(total_dedup_rows):,}"
    )
    if int(n_groups) == 0:
        return

    breakdown_sql = (
        f"WITH groups AS ("
        f"  SELECT count(*) AS raw_rows, "
        f"         count(DISTINCT {q_target}) AS dedup_rows, "
        f"         string_agg(DISTINCT CAST({q_target} AS VARCHAR), ' | ' ORDER BY CAST({q_target} AS VARCHAR)) AS label_set "
        f"  FROM {RAW_TABLE} "
        f"  GROUP BY {features_sql} "
        f"  HAVING count(DISTINCT {q_target}) > 1"
        f") "
        f"SELECT label_set, count(*) AS n_groups, sum(raw_rows) AS raw_rows, sum(dedup_rows) AS dedup_rows "
        f"FROM groups "
        f"GROUP BY label_set "
        f"ORDER BY dedup_rows DESC, n_groups DESC "
        f"LIMIT 20"
    )
    pairs = con.execute(breakdown_sql).fetchall()
    print("  - Top tổ hợp lớp bị xung đột:")
    print(f"    {'Tổ hợp lớp':<42} {'Số nhóm':>10} {'Dòng gốc':>12} {'Dòng dedup':>12}")
    for label_set, g_cnt, r_cnt, d_cnt in pairs:
        print(f"    {str(label_set):<42} {int(g_cnt):>10,} {int(r_cnt):>12,} {int(d_cnt):>12,}")


def q4_conflicting_labels(con: Connection) -> None:
    columns = _column_names(con)
    if TARGET_COLUMN not in columns:
        print(f"Không tìm thấy cột nhãn '{TARGET_COLUMN}'.")
        return

    base_drop = [c for c in PROPOSED_DROP_BASE if c in columns]
    _report_conflicting_labels(con, base_drop, f"Kịch bản A — sau khi bỏ ({', '.join(base_drop)})")

    extra_present = [c for c in EXTRA_SUSPECTED_COLUMNS if c in columns]
    if extra_present:
        _report_conflicting_labels(
            con,
            base_drop + extra_present,
            f"Kịch bản B — sau khi bỏ thêm ({', '.join(extra_present)})",
        )


def q5_data_quality(con: Connection) -> None:
    schema = _schema(con)
    total = _total_rows(con)
    if total == 0:
        print("Bảng raw rỗng.")
        return

    summarize_cur = con.execute(f"SUMMARIZE {RAW_TABLE}")
    summarize_cols = [desc[0] for desc in summarize_cur.description]
    approx_idx = summarize_cols.index("approx_unique")
    summarize_rows = summarize_cur.fetchall()
    approx_unique_map = {
        str(row[0]): int(row[approx_idx]) for row in summarize_rows if row[approx_idx] is not None
    }

    null_cols: list[tuple[str, int]] = []
    nan_cols: list[tuple[str, int]] = []
    inf_cols: list[tuple[str, int]] = []
    neg_cols: list[tuple[str, int, float]] = []
    extreme_cols: list[tuple[str, float, float]] = []
    constant_cols: list[tuple[str, object]] = []
    near_constant_cols: list[tuple[str, object, float, int]] = []

    # Quét một lượt cho toàn bộ NULL, NaN, Inf, âm và min/max
    agg_exprs: list[str] = []
    for index, (name, dtype) in enumerate(schema):
        q_col = _quote(name)
        agg_exprs.append(f"count(*) - count({q_col}) AS null_{index}")
        if _is_numeric_type(dtype):
            agg_exprs.append(f"sum(CASE WHEN {q_col} < 0 THEN 1 ELSE 0 END) AS neg_{index}")
            agg_exprs.append(f"min({q_col}) AS min_{index}")
            agg_exprs.append(f"max({q_col}) AS max_{index}")
            if _is_float_type(dtype):
                agg_exprs.append(f"sum(CASE WHEN isnan({q_col}) THEN 1 ELSE 0 END) AS nan_{index}")
                agg_exprs.append(f"sum(CASE WHEN isinf({q_col}) THEN 1 ELSE 0 END) AS inf_{index}")

    row = con.execute(f"SELECT {', '.join(agg_exprs)} FROM {RAW_TABLE}").fetchone()
    cursor = 0
    for name, dtype in schema:
        null_n = int(row[cursor])
        cursor += 1
        if null_n > 0:
            null_cols.append((name, null_n))
        if _is_numeric_type(dtype):
            neg_n = int(row[cursor] or 0)
            min_v = row[cursor + 1]
            max_v = row[cursor + 2]
            cursor += 3
            if neg_n > 0:
                neg_cols.append((name, neg_n, float(min_v)))
            if max_v is not None and abs(float(max_v)) >= _EXTREME_VALUE_THRESHOLD:
                extreme_cols.append((name, float(min_v), float(max_v)))
            if min_v is not None and min_v == max_v and null_n == 0:
                constant_cols.append((name, min_v))
            if _is_float_type(dtype):
                nan_n = int(row[cursor] or 0)
                inf_n = int(row[cursor + 1] or 0)
                cursor += 2
                if nan_n > 0:
                    nan_cols.append((name, nan_n))
                if inf_n > 0:
                    inf_cols.append((name, inf_n))

    # Kiểm tra cột hằng / gần hằng (>= 99,9% dòng mang cùng một giá trị)
    already_constant = {name for name, _ in constant_cols}
    for name, dtype in schema:
        if name in already_constant:
            continue
        q_col = _quote(name)
        approx_u = approx_unique_map.get(name, 0)
        if approx_u <= 1000:
            top_val, top_cnt = con.execute(
                f"SELECT {q_col}, count(*) AS n FROM {RAW_TABLE} GROUP BY {q_col} ORDER BY n DESC LIMIT 1"
            ).fetchone()
            share = int(top_cnt) / total
            if int(top_cnt) == total:
                constant_cols.append((name, top_val))
            elif share >= _NEAR_CONSTANT_THRESHOLD:
                near_constant_cols.append((name, top_val, share, approx_u))
        elif _is_numeric_type(dtype):
            # Trường hợp cột số có nhiều giá trị khác nhau nhưng >= 99,9% là 0
            zero_cnt = int(
                con.execute(f"SELECT sum(CASE WHEN {q_col} = 0 THEN 1 ELSE 0 END) FROM {RAW_TABLE}").fetchone()[0] or 0
            )
            share = zero_cnt / total
            if share >= _NEAR_CONSTANT_THRESHOLD:
                near_constant_cols.append((name, 0, share, approx_u))

    print(f"Kiểm tra chất lượng trên {total:,} dòng × {len(schema)} cột:")
    print(f"  - Cột có NULL: {null_cols or 'Không có'}")
    print(f"  - Cột có NaN:  {nan_cols or 'Không có'}")
    print(f"  - Cột có Inf:  {inf_cols or 'Không có'}")
    if neg_cols:
        print("  - Cột có giá trị âm:")
        for name, count, min_v in neg_cols:
            print(f"      {name:<34} {count:>12,} dòng âm (min = {min_v:g})")
    else:
        print("  - Cột có giá trị âm: Không có")

    if extreme_cols:
        print(f"  - Cột có giá trị cực lớn (|max| ≥ {_EXTREME_VALUE_THRESHOLD:.0e}):")
        for name, min_v, max_v in extreme_cols:
            print(f"      {name:<34} min = {min_v:.3g} · max = {max_v:.3e}")
    else:
        print(f"  - Cột có giá trị cực lớn (|max| ≥ {_EXTREME_VALUE_THRESHOLD:.0e}): Không có")

    print(f"  - Cột hằng (chỉ 1 giá trị): {constant_cols or 'Không có'}")
    if near_constant_cols:
        print(f"  - Cột gần hằng (≥ {_NEAR_CONSTANT_THRESHOLD * 100:.1f}% dòng cùng 1 giá trị):")
        for name, top_val, share, approx_u in near_constant_cols:
            print(
                f"      {name:<34} giá trị phổ biến = {top_val!r} "
                f"({share * 100:.3f}%, ~{approx_u:,} giá trị khác nhau)"
            )
    else:
        print(f"  - Cột gần hằng (≥ {_NEAR_CONSTANT_THRESHOLD * 100:.1f}% dòng cùng 1 giá trị): Không có")


def _class_entropy(con: Connection, target: str) -> float:
    """Tính entropy H(Attack) theo bit."""
    q_target = _quote(target)
    counts = [
        int(row[0])
        for row in con.execute(f"SELECT count(*) FROM {RAW_TABLE} GROUP BY {q_target}").fetchall()
    ]
    total = sum(counts)
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts if c > 0)


def q6_leak_columns(con: Connection) -> None:
    columns = _column_names(con)
    if TARGET_COLUMN not in columns:
        print(f"Không tìm thấy cột nhãn '{TARGET_COLUMN}'.")
        return

    total = _total_rows(con)
    h_target = _class_entropy(con, TARGET_COLUMN)
    q_target = _quote(TARGET_COLUMN)
    print(
        f"Entropy của nhãn '{TARGET_COLUMN}': H(Y) = {h_target:.4f} bit (tổng {total:,} dòng).\n"
        "Chú thích: Purity = độ chính xác nếu chỉ tra bảng 1 cột → lớp phổ biến nhất; "
        "Theil's U = (H(Y) − H(Y|X)) / H(Y) ∈ [0, 1] (gần 1 = cột gần như quyết định nhãn)."
    )

    present = [c for c in SUSPECTED_LEAK_COLUMNS if c in columns]
    missing = [c for c in SUSPECTED_LEAK_COLUMNS if c not in columns]
    if missing:
        print(f"  (Không có trong bảng: {', '.join(missing)})")

    print(
        f"\n  {'Cột':<18} {'Số giá trị':>12} {'Purity':>9} {'% dòng 1 lớp':>13} {'H(Y|X)':>9} {'Theil U':>9}"
    )
    top_details: list[tuple[str, list[tuple[object, int, str, int, int]]]] = []
    for col in present:
        q_col = _quote(col)
        stats_sql = (
            f"WITH vc AS ("
            f"  SELECT {q_col} AS val, {q_target} AS cls, count(*) AS cnt "
            f"  FROM {RAW_TABLE} GROUP BY {q_col}, {q_target}"
            f"), "
            f"v AS ("
            f"  SELECT val, sum(cnt) AS v_total, max(cnt) AS v_max, count(*) AS n_cls "
            f"  FROM vc GROUP BY val"
            f"), "
            f"cond_h AS ("
            f"  SELECT -sum((CAST(vc.cnt AS DOUBLE) / {total}) * "
            f"              log2(CAST(vc.cnt AS DOUBLE) / v.v_total)) AS h_y_given_x "
            f"  FROM vc JOIN v ON vc.val IS NOT DISTINCT FROM v.val"
            f") "
            f"SELECT count(*) AS n_unique, "
            f"       sum(v_max) AS pure_hits, "
            f"       sum(CASE WHEN n_cls = 1 THEN v_total ELSE 0 END) AS single_class_rows, "
            f"       (SELECT h_y_given_x FROM cond_h) AS h_y_given_x "
            f"FROM v"
        )
        n_unique, pure_hits, single_class_rows, h_cond = con.execute(stats_sql).fetchone()
        purity = float(pure_hits) / total if total else 0.0
        single_pct = 100.0 * float(single_class_rows) / total if total else 0.0
        h_cond_val = max(0.0, float(h_cond or 0.0))
        theil_u = (h_target - h_cond_val) / h_target if h_target > 0 else 0.0
        print(
            f"  {col:<18} {int(n_unique):>12,} {purity:>8.2%} {single_pct:>12.2f}% "
            f"{h_cond_val:>9.4f} {theil_u:>9.4f}"
        )

        # Lấy top 5 giá trị phổ biến nhất kèm lớp chiếm ưu thế
        top_sql = (
            f"WITH vc AS ("
            f"  SELECT {q_col} AS val, {q_target} AS cls, count(*) AS cnt "
            f"  FROM {RAW_TABLE} GROUP BY {q_col}, {q_target}"
            f"), "
            f"ranked AS ("
            f"  SELECT val, cls, cnt, "
            f"         sum(cnt) OVER (PARTITION BY val) AS v_total, "
            f"         count(*) OVER (PARTITION BY val) AS n_cls, "
            f"         row_number() OVER (PARTITION BY val ORDER BY cnt DESC, cls) AS rn "
            f"  FROM vc"
            f") "
            f"SELECT val, v_total, cls, cnt, n_cls "
            f"FROM ranked WHERE rn = 1 "
            f"ORDER BY v_total DESC LIMIT 5"
        )
        top_details.append((col, con.execute(top_sql).fetchall()))

    print("\nTop 5 giá trị phổ biến nhất của từng cột nghi rò rỉ (giá trị → lớp chiếm ưu thế):")
    for col, entries in top_details:
        print(f"  [{col}]")
        for val, v_total, dom_cls, dom_cnt, n_cls in entries:
            dom_pct = 100.0 * int(dom_cnt) / int(v_total) if v_total else 0.0
            print(
                f"    {str(val):<20} {int(v_total):>11,} dòng → {str(dom_cls):<12} "
                f"({dom_pct:>6.2f}%, xuất hiện ở {int(n_cls)} lớp)"
            )
    print("\nLưu ý: đối chiếu các chỉ số trên (đặc biệt L4_DST_PORT, MIN_TTL, MAX_TTL, DNS_QUERY_ID) với phép thử B03.")


def q7_row_order(con: Connection) -> None:
    columns = _column_names(con)
    if TARGET_COLUMN not in columns:
        print(f"Không tìm thấy cột nhãn '{TARGET_COLUMN}'.")
        return

    total = _total_rows(con)
    if total <= 1:
        print(f"Chỉ có {total} dòng, không đủ kiểm tra thứ tự.")
        return

    q_target = _quote(TARGET_COLUMN)
    n_bins = 10
    transitions = int(
        con.execute(
            f"WITH ordered AS ("
            f"  SELECT {q_target} AS cls, lag({q_target}) OVER (ORDER BY rowid) AS prev_cls "
            f"  FROM {RAW_TABLE}"
            f") "
            f"SELECT count(*) FROM ordered WHERE prev_cls IS NOT NULL AND cls != prev_cls"
        ).fetchone()[0]
    )
    class_counts = con.execute(
        f"SELECT {q_target}, count(*) AS n FROM {RAW_TABLE} GROUP BY {q_target} ORDER BY n DESC, {q_target}"
    ).fetchall()
    expected_random_rate = 1.0 - sum((int(c) / total) ** 2 for _, c in class_counts)
    actual_rate = transitions / (total - 1)
    print(
        f"Tỷ lệ đổi nhãn giữa hai dòng liên tiếp: {actual_rate:.6f} ({transitions:,} / {total - 1:,} cặp)\n"
        f"Kỳ vọng nếu dữ liệu xáo trộn ngẫu nhiên: {expected_random_rate:.6f}"
    )
    if actual_rate < 0.1 * expected_random_rate:
        print("  → Dữ liệu BỊ SẮP/GOM THEO LỚP hoặc theo đợt thu thập (KHÔNG dùng head() để lấy mẫu).")
    elif actual_rate < 0.8 * expected_random_rate:
        print("  → Dữ liệu có tính gom cụm cục bộ theo thứ tự dòng (KHÔNG dùng head() để lấy mẫu).")
    else:
        print("  → Thứ tự dòng gần với phân bố ngẫu nhiên theo nhãn.")

    bin_rows = con.execute(
        f"SELECT least({n_bins - 1}, CAST(floor(CAST(rowid AS DOUBLE) * {n_bins} / {total}) AS INTEGER)) AS bin, "
        f"       {q_target} AS cls, count(*) AS n "
        f"FROM {RAW_TABLE} GROUP BY bin, cls ORDER BY bin, n DESC"
    ).fetchall()
    bins: dict[int, list[tuple[str, int]]] = {i: [] for i in range(n_bins)}
    for bin_id, cls, cnt in bin_rows:
        bins[int(bin_id)].append((str(cls), int(cnt)))

    print(f"\nPhân bố top-3 lớp theo {n_bins} phần bằng nhau của thứ tự dòng (rowid):")
    for bin_id in range(n_bins):
        entries = bins[bin_id]
        bin_total = sum(cnt for _, cnt in entries)
        top_str = ", ".join(f"{cls}: {100.0 * cnt / bin_total:.1f}%" for cls, cnt in entries[:3])
        print(f"  Phần {bin_id + 1:>2}/10 ({bin_total:>10,} dòng, {len(entries):>2} lớp): {top_str}")


def q8_memory(con: Connection) -> None:
    columns = _column_names(con)
    total = _total_rows(con)
    if total == 0:
        print("Bảng raw rỗng.")
        return

    base_drop = [c for c in PROPOSED_DROP_BASE if c in columns]
    keep_cols = [c for c in columns if c not in set(base_drop)]
    stride = max(1, total // _MEMORY_SAMPLE_TARGET_ROWS)
    keep_sql = ", ".join(_quote(c) for c in keep_cols)
    sample = con.execute(
        f"SELECT {keep_sql} FROM {RAW_TABLE} WHERE (rowid % {stride}) = 0"
    ).df()
    if sample.empty:
        print("Không lấy được mẫu đo RAM.")
        return

    raw_bytes_per_row = sample.memory_usage(deep=True).sum() / len(sample)

    # Ép kiểu giống _read_raw() trong src/data.py
    downcast = sample.copy()
    if TARGET_COLUMN in downcast.columns:
        downcast[TARGET_COLUMN] = downcast[TARGET_COLUMN].astype("category")
    for col in downcast.select_dtypes(include="integer").columns:
        downcast[col] = pd.to_numeric(downcast[col], downcast="integer")
    downcast_bytes_per_row = downcast.memory_usage(deep=True).sum() / len(downcast)

    feature_count = len([c for c in keep_cols if c != TARGET_COLUMN])
    float32_bytes_per_row = feature_count * 4
    float64_bytes_per_row = feature_count * 8

    if TARGET_COLUMN in columns:
        dedup_rows, _ = _dedup_counts_by_class(con, base_drop, TARGET_COLUMN)
    else:
        dedup_rows = total

    train_full_rows = int(round(dedup_rows * PROPOSED_SPLIT_RATIOS["train"]))
    train_sampled_rows = min(train_full_rows, PROPOSED_SAMPLING_MAX_ROWS)

    print(
        f"Đo trên mẫu đều {len(sample):,} dòng (sau khi bỏ {len(base_drop)} cột cơ bản, còn {len(keep_cols)} cột):"
    )
    print(f"  - Trước ép kiểu (pandas mặc định): {raw_bytes_per_row:.1f} B/dòng")
    print(f"  - Sau ép kiểu giống src/data.py:   {downcast_bytes_per_row:.1f} B/dòng")
    print(
        f"  - Ngoại suy toàn bộ CSV gốc ({total:,} dòng): "
        f"bảng = {_format_bytes(downcast_bytes_per_row * total)}, "
        f"đỉnh prepare (~{_PREPARE_RAM_MULTIPLIER}×) ≈ {_format_bytes(downcast_bytes_per_row * total * _PREPARE_RAM_MULTIPLIER)}"
    )
    print(
        f"  - Ngoại suy sau khử trùng lặp ({dedup_rows:,} dòng): "
        f"{_format_bytes(downcast_bytes_per_row * dedup_rows)}"
    )
    print(
        f"  - Tập train KHÔNG lấy mẫu (~{train_full_rows:,} dòng, {feature_count} đặc trưng): "
        f"downcast = {_format_bytes(downcast_bytes_per_row * train_full_rows)} · "
        f"float32 = {_format_bytes(float32_bytes_per_row * train_full_rows)} · "
        f"float64 = {_format_bytes(float64_bytes_per_row * train_full_rows)}"
    )
    print(
        f"  - Tập train LẤY MẪU D09 (~{train_sampled_rows:,} dòng, {feature_count} đặc trưng): "
        f"downcast = {_format_bytes(downcast_bytes_per_row * train_sampled_rows)} · "
        f"float32 = {_format_bytes(float32_bytes_per_row * train_sampled_rows)} · "
        f"float64 = {_format_bytes(float64_bytes_per_row * train_sampled_rows)}"
    )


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

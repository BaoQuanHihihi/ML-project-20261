"""Sửa giá trị lỗi do bộ trích xuất nProbe gây ra (D15). `prepare` gọi trước khi khử trùng lặp.

Nguyên tắc: chỉ đổi giá trị khi biết chắc giá trị đúng, hoặc cận hợp lệ về vật lý. Không biết thì để nguyên.
Bật từng phép sửa bằng khóa `repairs` trong protocol.yaml; chúng luôn chạy theo thứ tự của REPAIR_NAMES.
Các hàm sửa bảng tại chỗ (thay cả cột) để tiết kiệm RAM, giống phần còn lại của `prepare`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.protocol import ProtocolError

UINT32_WRAP = 2**32
# FLOW_DURATION_MILLISECONDS lưu thời lượng âm bị tràn uint32: giá trị = 2³²/1000 − thời lượng (ms).
DURATION_WRAP_MS = 4_294_967
# Timeout 2 phút của nProbe: DURATION_IN/OUT tối đa 119.574 ms, nên giá trị tràn luôn ≥ WRAP − 120.000.
MAX_FLOW_LIFETIME_MS = 120_000
ICMP_PROTOCOLS = (1, 58)  # ICMP, ICMPv6
# nProbe ghi throughput theo bậc 8000 bps (1 byte/ms); khi thời lượng = 0 thì ghi bytes × 8000.
THROUGHPUT_STEP_BPS = 8_000
MIN_IP_PACKET_BYTES = 20  # header IPv4 tối thiểu
HISTOGRAM_COLUMNS = (
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
)
_THROUGHPUT_DIRECTIONS = (
    ("IN_BYTES", "DURATION_IN", "SRC_TO_DST_AVG_THROUGHPUT"),
    ("OUT_BYTES", "DURATION_OUT", "DST_TO_SRC_AVG_THROUGHPUT"),
)


def _int64(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].to_numpy(dtype=np.int64)


def _set_int_column(frame: pd.DataFrame, column: str, values: np.ndarray) -> None:
    """Thay cả cột bằng giá trị mới, ép về kiểu số nguyên nhỏ nhất như `_read_raw`."""
    frame[column] = pd.to_numeric(pd.Series(values, index=frame.index), downcast="integer")


def _flow_duration_wraparound(frame: pd.DataFrame) -> int:
    """Đảo lại thời lượng bị tràn: 4.294.967 − x. Giá trị 0 và giá trị trong miền hợp lệ giữ nguyên."""
    column = "FLOW_DURATION_MILLISECONDS"
    values = _int64(frame, column)
    wrapped = (values >= DURATION_WRAP_MS - MAX_FLOW_LIFETIME_MS) & (values <= DURATION_WRAP_MS)
    _set_int_column(frame, column, np.where(wrapped, DURATION_WRAP_MS - values, values))
    return int(wrapped.sum())


def _icmp_type_non_icmp(frame: pd.DataFrame) -> int:
    """ICMP type chỉ có nghĩa với ICMP/ICMPv6; ở flow khác nProbe ghi rác, đưa về 0 (= không có)."""
    values = _int64(frame, "ICMP_TYPE")
    wrong = ~frame["PROTOCOL"].isin(ICMP_PROTOCOLS).to_numpy() & (values != 0)
    _set_int_column(frame, "ICMP_TYPE", np.where(wrong, 0, values))
    return int(wrong.sum())


def _throughput_uint32_overflow(frame: pd.DataFrame) -> int:
    """Khôi phục throughput bị tràn uint32 khi thời lượng = 0 (giá trị đúng là bytes × 8000).

    Giá trị gốc luôn là bội của 8000, nên dòng tràn là dòng không chia hết cho 8000. Số 0 là tốc độ
    dưới 8000 bps bị làm tròn xuống, không phải lỗi, nên giữ nguyên. Tràn khi thời lượng > 0 thì không
    biết nProbe tính thế nào nên cũng giữ nguyên.
    """
    changed = np.zeros(len(frame), dtype=bool)
    for byte_col, duration_col, throughput_col in _THROUGHPUT_DIRECTIONS:
        throughput = _int64(frame, throughput_col)
        expected = _int64(frame, byte_col) * THROUGHPUT_STEP_BPS
        overflow = (
            (throughput % THROUGHPUT_STEP_BPS != 0)
            & (_int64(frame, duration_col) == 0)
            & (expected % UINT32_WRAP == throughput)  # chỉ sửa khi khớp đúng quy tắc tràn
        )
        _set_int_column(frame, throughput_col, np.where(overflow, expected, throughput))
        changed |= overflow
    return int(changed.sum())


def _in_bytes_lower_bound(frame: pd.DataFrame) -> int:
    """IN_BYTES không thể nhỏ hơn IN_PKTS × max(SHORTEST_FLOW_PKT, 20): nâng lên đúng cận dưới này.

    Đây là cận dưới, không phải giá trị thật (không khôi phục được). Gần như toàn bộ là lớp `password`.
    """
    in_bytes = _int64(frame, "IN_BYTES")
    shortest = np.maximum(_int64(frame, "SHORTEST_FLOW_PKT"), MIN_IP_PACKET_BYTES)
    lower = _int64(frame, "IN_PKTS") * shortest
    too_small = in_bytes < lower
    _set_int_column(frame, "IN_BYTES", np.where(too_small, lower, in_bytes))
    return int(too_small.sum())


def _packet_histogram_rescale(frame: pd.DataFrame) -> int:
    """Histogram NUM_PKTS_* có tổng vượt IN_PKTS + OUT_PKTS: co tỷ lệ về đúng tổng số gói.

    Làm tròn xuống từng bin rồi dồn phần dư vào bin lớn nhất (bin đầu khi hòa). Tổng nhỏ hơn số gói
    là hợp lệ (gói > 1514 byte không rơi vào bin nào) nên giữ nguyên.
    """
    hist = frame[list(HISTOGRAM_COLUMNS)].to_numpy(dtype=np.int64, copy=True)  # bản sao riêng, ghi được
    total = _int64(frame, "IN_PKTS") + _int64(frame, "OUT_PKTS")
    over = hist.sum(axis=1) > total
    if not over.any():
        return 0
    bins, target = hist[over], total[over]
    scaled = bins * target[:, None] // bins.sum(axis=1)[:, None]
    scaled[np.arange(len(scaled)), bins.argmax(axis=1)] += target - scaled.sum(axis=1)
    hist[over] = scaled
    for index, column in enumerate(HISTOGRAM_COLUMNS):
        _set_int_column(frame, column, hist[:, index])
    return int(over.sum())


@dataclass(frozen=True)
class _Repair:
    name: str
    columns: tuple[str, ...]
    apply: Callable[[pd.DataFrame], int]


# Thứ tự chạy cố định. Throughput đứng trước IN_BYTES vì phải tính lại từ IN_BYTES gốc.
_REPAIRS = (
    _Repair("flow_duration_wraparound", ("FLOW_DURATION_MILLISECONDS",), _flow_duration_wraparound),
    _Repair("icmp_type_non_icmp", ("PROTOCOL", "ICMP_TYPE"), _icmp_type_non_icmp),
    _Repair(
        "throughput_uint32_overflow",
        tuple(c for direction in _THROUGHPUT_DIRECTIONS for c in direction),
        _throughput_uint32_overflow,
    ),
    _Repair("in_bytes_lower_bound", ("IN_BYTES", "IN_PKTS", "SHORTEST_FLOW_PKT"), _in_bytes_lower_bound),
    _Repair("packet_histogram_rescale", (*HISTOGRAM_COLUMNS, "IN_PKTS", "OUT_PKTS"), _packet_histogram_rescale),
)
REPAIR_NAMES = tuple(repair.name for repair in _REPAIRS)


def validate_repairs(names: Any) -> tuple[str, ...]:
    """Kiểm tra khóa `repairs` của giao thức: danh sách tên phép sửa đã biết, không trùng."""
    if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
        raise ProtocolError(f"repairs phải là danh sách tên phép sửa (hỗ trợ: {', '.join(REPAIR_NAMES)}).")
    unknown = [name for name in names if name not in REPAIR_NAMES]
    if unknown:
        raise ProtocolError(
            f"repairs có phép sửa không tồn tại: {', '.join(unknown)} (hỗ trợ: {', '.join(REPAIR_NAMES)})."
        )
    if len(set(names)) != len(names):
        raise ProtocolError("repairs có tên bị trùng.")
    return tuple(names)


def apply_repairs(frame: pd.DataFrame, names: Sequence[str]) -> dict[str, int]:
    """Chạy các phép sửa được bật (theo thứ tự REPAIR_NAMES); trả về {tên: số dòng đã đổi}."""
    enabled = set(validate_repairs(list(names)))
    changed: dict[str, int] = {}
    for repair in _REPAIRS:
        if repair.name not in enabled:
            continue
        missing = [c for c in repair.columns if c not in frame.columns]
        if missing:
            raise ProtocolError(
                f"Phép sửa {repair.name} cần cột {', '.join(missing)} — cột này đang nằm trong drop_columns?"
            )
        changed[repair.name] = repair.apply(frame)
    return changed

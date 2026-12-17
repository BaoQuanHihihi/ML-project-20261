import numpy as np
import pandas as pd
import pytest

from src.protocol import ProtocolError
from src.repair import HISTOGRAM_COLUMNS, REPAIR_NAMES, apply_repairs, validate_repairs


def _histogram_frame(bins: list[list[int]], in_pkts: list[int], out_pkts: list[int]) -> pd.DataFrame:
    frame = pd.DataFrame(bins, columns=list(HISTOGRAM_COLUMNS))
    frame["IN_PKTS"] = in_pkts
    frame["OUT_PKTS"] = out_pkts
    return frame


# ---------- validate_repairs ----------


def test_validate_repairs_accepts_known_names():
    assert validate_repairs(["icmp_type_non_icmp"]) == ("icmp_type_non_icmp",)
    assert validate_repairs([]) == ()


@pytest.mark.parametrize("value", ["TBD", None, [1], ["unknown_repair"], ["icmp_type_non_icmp"] * 2])
def test_validate_repairs_rejects_invalid_values(value):
    with pytest.raises(ProtocolError):
        validate_repairs(value)


def test_apply_repairs_raises_when_required_column_was_dropped():
    frame = pd.DataFrame({"ICMP_TYPE": [768]})  # thiếu PROTOCOL

    with pytest.raises(ProtocolError, match="PROTOCOL"):
        apply_repairs(frame, ("icmp_type_non_icmp",))


def test_apply_repairs_runs_in_fixed_order_whatever_the_config_order():
    # Throughput phải tính lại từ IN_BYTES gốc (nProbe tính throughput trước khi IN_BYTES bị cắt),
    # nên chạy trước phép sửa IN_BYTES, dù config liệt kê theo thứ tự nào.
    frame = pd.DataFrame(
        {
            "IN_BYTES": [4],
            "IN_PKTS": [1],
            "SHORTEST_FLOW_PKT": [52],
            "DURATION_IN": [0],
            "SRC_TO_DST_AVG_THROUGHPUT": [32_000],
            "OUT_BYTES": [0],
            "DURATION_OUT": [0],
            "DST_TO_SRC_AVG_THROUGHPUT": [0],
        }
    )

    changed = apply_repairs(frame, ("in_bytes_lower_bound", "throughput_uint32_overflow"))

    assert list(changed) == ["throughput_uint32_overflow", "in_bytes_lower_bound"]
    assert REPAIR_NAMES.index("throughput_uint32_overflow") < REPAIR_NAMES.index("in_bytes_lower_bound")


# ---------- flow_duration_wraparound ----------


def test_flow_duration_unwraps_overflowed_values_and_keeps_zero():
    frame = pd.DataFrame({"FLOW_DURATION_MILLISECONDS": [0, 4_294_967 - 31, 4_294_967 - 119_574, 50_000]})

    changed = apply_repairs(frame, ("flow_duration_wraparound",))

    assert frame["FLOW_DURATION_MILLISECONDS"].tolist() == [0, 31, 119_574, 50_000]
    assert changed == {"flow_duration_wraparound": 2}


# ---------- icmp_type_non_icmp ----------


def test_icmp_type_cleared_only_on_non_icmp_flows():
    frame = pd.DataFrame({"PROTOCOL": [6, 17, 1, 58, 6], "ICMP_TYPE": [768, 0, 771, 33024, 0]})

    changed = apply_repairs(frame, ("icmp_type_non_icmp",))

    assert frame["ICMP_TYPE"].tolist() == [0, 0, 771, 33024, 0]
    assert changed == {"icmp_type_non_icmp": 1}


# ---------- throughput_uint32_overflow ----------


def test_throughput_restores_wrapped_value_when_duration_is_zero():
    big_bytes = 600_000  # 600.000 × 8000 = 4,8e9 > 2³²
    frame = pd.DataFrame(
        {
            "IN_BYTES": [big_bytes, 100, 40, big_bytes],
            "DURATION_IN": [0, 0, 500, 7],
            "SRC_TO_DST_AVG_THROUGHPUT": [(big_bytes * 8000) % 2**32, 800_000, 0, 123_456],
            "OUT_BYTES": [10, 10, 10, 10],
            "DURATION_OUT": [0, 0, 0, 0],
            "DST_TO_SRC_AVG_THROUGHPUT": [80_000, 80_000, 80_000, 80_000],
        }
    )

    changed = apply_repairs(frame, ("throughput_uint32_overflow",))

    # Dòng 0 khôi phục; dòng 1 hợp lệ; dòng 2 (= 0 vì < 8000 bps) giữ nguyên;
    # dòng 3 có thời lượng > 0 nên không biết giá trị đúng, giữ nguyên.
    assert frame["SRC_TO_DST_AVG_THROUGHPUT"].tolist() == [big_bytes * 8000, 800_000, 0, 123_456]
    assert frame["DST_TO_SRC_AVG_THROUGHPUT"].tolist() == [80_000] * 4
    assert changed == {"throughput_uint32_overflow": 1}


def test_throughput_repairs_destination_direction_too():
    frame = pd.DataFrame(
        {
            "IN_BYTES": [10],
            "DURATION_IN": [0],
            "SRC_TO_DST_AVG_THROUGHPUT": [80_000],
            "OUT_BYTES": [1_000_000],
            "DURATION_OUT": [0],
            "DST_TO_SRC_AVG_THROUGHPUT": [(1_000_000 * 8000) % 2**32],
        }
    )

    apply_repairs(frame, ("throughput_uint32_overflow",))

    assert frame["DST_TO_SRC_AVG_THROUGHPUT"].tolist() == [8_000_000_000]


# ---------- in_bytes_lower_bound ----------


def test_in_bytes_raised_to_physical_lower_bound():
    frame = pd.DataFrame(
        {
            "IN_BYTES": [4, 121, 500, 30],
            "IN_PKTS": [1, 3, 2, 1],
            "SHORTEST_FLOW_PKT": [52, 52, 40, 10],
        }
    )

    changed = apply_repairs(frame, ("in_bytes_lower_bound",))

    # Cận dưới = IN_PKTS × max(SHORTEST_FLOW_PKT, 20 byte header IP)
    assert frame["IN_BYTES"].tolist() == [52, 156, 500, 30]
    assert changed == {"in_bytes_lower_bound": 2}


# ---------- packet_histogram_rescale ----------


def test_histogram_rescaled_to_total_packets_keeping_proportions():
    frame = _histogram_frame(
        bins=[[8, 4, 0, 0, 0], [2, 1, 0, 0, 0], [1, 1, 1, 0, 0]],
        in_pkts=[2, 2, 1],
        out_pkts=[1, 1, 1],
    )

    changed = apply_repairs(frame, ("packet_histogram_rescale",))

    hist = frame[list(HISTOGRAM_COLUMNS)].to_numpy()
    # Dòng 0: 12 gói → 3 gói, giữ tỷ lệ 2:1. Dòng 1 hợp lệ, giữ nguyên.
    # Dòng 2: 3 → 2; làm tròn xuống thành 0 cả ba bin, phần dư 2 dồn vào bin lớn nhất (bin đầu khi hòa).
    assert hist.tolist() == [[2, 1, 0, 0, 0], [2, 1, 0, 0, 0], [2, 0, 0, 0, 0]]
    assert changed == {"packet_histogram_rescale": 2}


def test_histogram_with_fewer_packets_than_total_is_left_alone():
    # Gói > 1514 byte không rơi vào bin nào: tổng bin nhỏ hơn tổng gói là hợp lệ.
    frame = _histogram_frame(bins=[[1, 0, 0, 0, 0]], in_pkts=[2], out_pkts=[1])

    changed = apply_repairs(frame, ("packet_histogram_rescale",))

    assert frame[list(HISTOGRAM_COLUMNS)].to_numpy().tolist() == [[1, 0, 0, 0, 0]]
    assert changed == {"packet_histogram_rescale": 0}


def test_repairs_keep_integer_dtypes():
    frame = pd.DataFrame({"PROTOCOL": np.array([6], dtype=np.int8), "ICMP_TYPE": np.array([768], dtype=np.int32)})

    apply_repairs(frame, ("icmp_type_non_icmp",))

    assert pd.api.types.is_integer_dtype(frame["ICMP_TYPE"])

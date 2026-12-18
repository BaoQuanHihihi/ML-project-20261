import numpy as np
import pandas as pd
import pytest

from src.leakage import fingerprints, repair_markers, theils_u

CLASSES = ("Benign", "dos")


def test_theils_u_is_one_for_perfect_predictor_and_zero_for_constant():
    y = np.array([0, 0, 1, 1])
    assert theils_u(pd.Series([5, 5, 7, 7]), y, 2) == pytest.approx(1.0)
    assert theils_u(pd.Series([1, 1, 1, 1]), y, 2) == pytest.approx(0.0)


def test_fingerprints_report_pure_values_and_coverage():
    ttl = [71] * 25 + [64] * 25 + [64] * 25
    y = np.array([1] * 25 + [1] * 25 + [0] * 25)
    X = pd.DataFrame({"MIN_TTL": ttl, "NOISE": np.arange(75)})
    found = fingerprints(X, y, CLASSES, classes=("dos",), min_rows=20)
    assert [f["feature"] for f in found["dos"]] == ["MIN_TTL"]
    assert found["dos"][0]["coverage"] == pytest.approx(0.5)
    assert found["dos"][0]["top_values"][0] == {"value": 71.0, "rows": 25, "purity": 1.0}


def test_repair_markers_share_per_class():
    X = pd.DataFrame(
        {
            "IN_BYTES": [40, 100, 8, 60],
            "IN_PKTS": [2, 1, 1, 1],
            "SHORTEST_FLOW_PKT": [0, 60, 4, 60],
            "DURATION_IN": [0, 0, 5, 0],
            "DURATION_OUT": [0, 0, 5, 0],
            "SRC_TO_DST_AVG_THROUGHPUT": [320_000, 0, 0, 480_000],
            "FLOW_DURATION_MILLISECONDS": [0, 3, 0, 1],
        }
    )
    y = np.array([0, 0, 1, 1])
    markers = repair_markers(X, y, CLASSES)
    assert markers["in_bytes_at_lower_bound"] == {"Benign": 0.5, "dos": 0.5}
    assert markers["throughput_rule_broken"] == {"Benign": 0.5, "dos": 0.0}
    assert markers["flow_duration_zero_but_dir_positive"] == {"Benign": 0.0, "dos": 0.5}

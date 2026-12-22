"""Kiểm thử cho src/error_analysis.py (B13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import src.error_analysis as error_analysis
from src.analysis_run import SourceRunError
from src.data import prepare_data
from src.error_analysis import (
    class_scores,
    class_table,
    label_presence,
    marker_table,
    pair_table,
    run_error_analysis,
    printed_pairs,
    swap_recalls,
    throughput_trace,
    top_two,
)
from src.experiment import run_experiment
from src.protocol import load_protocol
from tests.conftest import git, make_raw_frame, refresh_processed_checksums, replace_raw, write_yaml

CLASSES = ("Benign", "dos", "xss")
FAST_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 20,
    "early_stopping_rounds": 5,
    "num_leaves": 7,
    "min_child_samples": 5,
    "learning_rate": 0.1,
    "n_jobs": 1,
}


# ---------- Hàm tính ----------


def test_top_two_returns_best_and_second_class():
    first, second = top_two(np.array([[0.2, 0.7, 0.1], [0.5, 0.1, 0.4]]))
    assert list(first) == [1, 0]
    assert list(second) == [0, 2]


def test_label_presence_uses_train_for_twins_and_train_plus_val_for_conflicts():
    X_train = pd.DataFrame({"A": [1, 1, 2], "B": [1, 1, 2]})
    X_val = pd.DataFrame({"A": [1, 3, 3, 4], "B": [1, 3, 3, 4]})
    y_train, y_val = np.array([0, 2, 1]), np.array([1, 0, 1, 2])

    twins, conflict = label_presence(X_train, y_train, X_val, y_val, 3)

    assert twins.tolist() == [[True, False, True], [False] * 3, [False] * 3, [False] * 3]
    assert conflict.tolist() == [True, True, True, False]  # dòng 2–3 xung đột ngay trong val


def test_class_table_pools_seeds_and_splits_recall_by_conflict():
    y = np.array([0, 0, 1, 1])
    conflict = np.array([False, False, True, False])
    seeds = [
        (np.array([0, 0, 2, 1]), np.array([1, 1, 1, 0])),
        (np.array([0, 1, 2, 1]), np.array([1, 0, 0, 0])),
    ]

    table = class_table(y, seeds, conflict, CLASSES).set_index("class")

    assert table.loc["Benign", "recall"] == pytest.approx(0.75)
    assert table.loc["dos", "precision"] == pytest.approx(2 / 3)
    assert table.loc["dos", "conflict_share"] == pytest.approx(0.5)
    assert table.loc["dos", "recall_conflict"] == 0.0
    assert table.loc["dos", "recall_clean"] == 1.0
    assert table.loc["dos", "errors_in_conflict"] == 1.0
    assert table.loc["dos", "errors_true_second"] == pytest.approx(0.5)
    assert np.isnan(table.loc["xss", "recall"])  # lớp không có dòng nào thì để trống, không ghi 0


def test_pair_table_ranks_by_share_and_compares_twins_with_correct_rows():
    y = np.array([1, 1, 1, 1, 0, 0, 0])
    twins = np.zeros((7, 3), dtype=bool)
    twins[[0, 2], 2] = True  # dòng 0 (sẽ bị đoán nhầm) và dòng 2 (đoán đúng) có bản trùng nhãn xss
    seeds = [(np.array([2, 2, 1, 1, 0, 0, 1]), np.array([1, 0, 0, 0, 1, 1, 0]))]

    table = pair_table(y, seeds, twins, CLASSES)

    assert list(zip(table["true"], table["pred"])) == [("dos", "xss"), ("Benign", "dos")]
    row = table.iloc[0]
    assert row["errors_per_seed"] == 2
    assert row["share_of_true"] == pytest.approx(0.5)
    assert row["twin_in_pred_errors"] == pytest.approx(0.5)
    assert row["twin_in_pred_correct"] == pytest.approx(0.5)
    assert row["true_second"] == pytest.approx(0.5)


def test_marker_table_compares_recall_with_and_without_marker():
    y = np.array([1, 1, 1, 1, 0])
    seeds = [(np.array([1, 1, 0, 0, 0]), np.zeros(5, dtype=int))]
    marked = np.array([True, False, False, False, False])
    conflict = np.array([False, False, True, True, False])

    table = marker_table(y, seeds, {"m": marked}, conflict, CLASSES)

    row = table[(table["marker"] == "m") & (table["class"] == "dos")].iloc[0]
    assert (row["rows"], row["recall_marked"]) == (1, 1.0)
    assert row["recall_unmarked"] == pytest.approx(1 / 3)
    # Bỏ dòng xung đột nhãn thì dấu vết không còn tạo ra khác biệt
    assert (row["recall_marked_clean"], row["recall_unmarked_clean"]) == (1.0, 1.0)


def test_class_scores_reads_recall_and_precision_from_matrix():
    scores = class_scores(np.array([[8, 2, 0], [2, 2, 0], [0, 0, 0]]))
    assert scores["recall"][:2] == pytest.approx([0.8, 0.5])
    assert scores["precision"][:2] == pytest.approx([0.8, 0.5])
    assert np.isnan(scores["recall"][2])


def test_swap_recalls_only_drop_for_the_feature_the_model_uses():
    class UsesA:
        def predict(self, X):
            is_dos = (X["A"].to_numpy() > 5).astype(float)
            return np.column_stack([1 - is_dos, is_dos])

    rows = pd.DataFrame({"A": [9, 8], "B": [1, 1]})
    original = rows.copy()

    recalls = swap_recalls(UsesA(), rows, 1, {"A": 0, "B": 7})

    assert recalls == {"A": 0.0, "B": 1.0}
    pd.testing.assert_frame_equal(rows, original)


def test_throughput_trace_restores_the_rule_from_either_side():
    class UsesInBytes:
        """Đoán mitm khi IN_BYTES đúng bằng 140, bất kể throughput."""

        def predict(self, X):
            is_mitm = (X["IN_BYTES"].to_numpy() == 140).astype(float)
            return np.column_stack([1 - is_mitm, is_mitm])

    X = pd.DataFrame(
        {
            "IN_BYTES": [140, 140, 134, 140],
            "IN_PKTS": 1,
            "SHORTEST_FLOW_PKT": 70,
            "DURATION_IN": 0,
            "DURATION_OUT": 0,
            "FLOW_DURATION_MILLISECONDS": 0,
            "SRC_TO_DST_AVG_THROUGHPUT": [422 * 8000, 422 * 8000, 300 * 8000, 140 * 8000],
        }
    )
    y = np.array([1, 1, 0, 1])  # dòng cuối là mitm nhưng đúng quy tắc nên không được tính

    trace = throughput_trace([UsesInBytes()], X, y, ("Benign", "mitm"))

    assert (trace["rows"], trace["reference_rows"], trace["recall_original"]) == (2, 1, 1.0)
    assert trace["recall_throughput_from_in_bytes"] == 1.0
    assert trace["recall_in_bytes_from_throughput"] == 0.0
    assert trace["recall_when_swapped"]["IN_BYTES"] == 0.0
    assert trace["recall_when_swapped"]["SRC_TO_DST_AVG_THROUGHPUT"] == 1.0


def test_throughput_trace_without_marked_rows_reports_only_counts():
    X = pd.DataFrame(
        {name: [0, 0] for name in ("IN_BYTES", "IN_PKTS", "SHORTEST_FLOW_PKT", "DURATION_IN", "DURATION_OUT",
                                   "FLOW_DURATION_MILLISECONDS", "SRC_TO_DST_AVG_THROUGHPUT")}
    )
    trace = throughput_trace([], X, np.array([0, 1]), ("Benign", "mitm"))
    assert trace == {"class": "mitm", "rows": 0, "reference_rows": 0}


def test_printed_pairs_keeps_runs_with_the_same_config_apart():
    rows = [("r1", "a.yaml", 0.2), ("r2", "a.yaml", 0.4), ("r3", "b.yaml", 0.6)]
    table = pd.DataFrame(
        [{"run": r, "config": c, "true": "dos", "pred": "xss", "share_of_true": v} for r, c, v in rows]
    )
    wide = printed_pairs(table, [("dos", "xss")])
    assert wide.iloc[0].to_dict() == {"a.yaml (r1)": 0.2, "a.yaml (r2)": 0.4, "b.yaml": 0.6}


# ---------- Đầu-cuối ----------


@pytest.fixture
def error_project(git_project: Path) -> tuple[Path, Path]:
    """Dự án giả có đủ cột cho dấu vết nProbe và một run LightGBM trên val."""
    rng = np.random.default_rng(1)
    raw = make_raw_frame()
    n = len(raw)
    raw = raw.assign(
        IN_PKTS=rng.integers(1, 5, n),
        SHORTEST_FLOW_PKT=rng.integers(20, 60, n),
        DURATION_IN=rng.integers(0, 2, n),
        DURATION_OUT=rng.integers(0, 2, n),
        SRC_TO_DST_AVG_THROUGHPUT=rng.integers(0, 50, n) * 8000,
    )
    replace_raw(git_project, raw)
    protocol = load_protocol(git_project / "configs" / "protocol.yaml", root=git_project)
    prepare_data(protocol, overwrite=True)
    refresh_processed_checksums(git_project)
    config = write_yaml(
        git_project / "configs" / "lgbm.yaml",
        {"model": "lgbm", "features": "all", "params": dict(FAST_LGBM_PARAMS)},
    )
    git(git_project, "add", "-A")
    git(git_project, "commit", "-q", "-m", "add columns and lgbm config")
    return git_project, run_experiment(config, project_root=git_project)


def test_run_error_analysis_end_to_end(error_project, monkeypatch, capsys):
    root, lgbm_run = error_project
    monkeypatch.setattr(error_analysis, "TRACE_CLASS", "ransomware")

    run_dir = run_error_analysis(lgbm_run, compare_run_dirs=[lgbm_run], project_root=root)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert (meta["status"], meta["evaluated_on"], meta["lgbm_run"]) == ("completed", "val", lgbm_run.name)
    classes = pd.read_csv(run_dir / "classes.csv").set_index("class")
    metrics = json.loads((lgbm_run / "metrics.json").read_text(encoding="utf-8"))
    for name, stat in metrics["summary"]["recall"].items():
        assert classes.loc[name, "recall"] == pytest.approx(stat["mean"])
    assert set(pd.read_csv(run_dir / "markers.csv")["class"]) == {"Benign", "ddos", "ransomware"}
    assert list(pd.read_csv(run_dir / "runs_classes.csv")["run"].unique()) == [lgbm_run.name]
    trace = json.loads((run_dir / "throughput_trace.json").read_text(encoding="utf-8"))
    assert trace["class"] == "ransomware"
    assert "Cặp lớp" in capsys.readouterr().out


def test_run_error_analysis_rejects_models_that_do_not_reproduce_the_saved_matrix(error_project):
    root, lgbm_run = error_project
    matrix_path = lgbm_run / "confusion_matrix.csv"
    matrix = pd.read_csv(matrix_path, index_col=0)
    matrix.iloc[0, 0] += 1
    matrix.to_csv(matrix_path)

    with pytest.raises(SourceRunError, match="confusion matrix"):
        run_error_analysis(lgbm_run, project_root=root)
    assert not (root / "runs" / "errors").exists()  # lỗi đầu vào không để lại thư mục rác


def test_run_error_analysis_rejects_test_runs_for_comparison(error_project):
    root, lgbm_run = error_project
    test_run = root / "runs" / "rf" / "fake_test_run"
    test_run.mkdir(parents=True)
    meta = json.loads((lgbm_run / "meta.json").read_text(encoding="utf-8"))
    (test_run / "meta.json").write_text(json.dumps({**meta, "evaluated_on": "test"}), encoding="utf-8")

    with pytest.raises(SourceRunError, match="test"):
        run_error_analysis(lgbm_run, compare_run_dirs=[test_run], project_root=root)


def test_cli_reports_errors_without_traceback(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise SourceRunError("không có run")

    monkeypatch.setattr(error_analysis, "run_error_analysis", fail)
    assert error_analysis.main(["--lgbm-run", "runs/lgbm/x"]) == 1
    assert "không có run" in capsys.readouterr().err

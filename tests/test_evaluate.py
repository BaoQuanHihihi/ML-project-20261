import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    aggregate_seeds,
    evaluate,
    majority_reference,
    save_confusion_matrix,
    sum_confusion_matrices,
)

NAMES = ("a", "b", "c")


def test_evaluate_known_values():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])

    result = evaluate(y_true, y_pred, NAMES, train_seconds=1.5, infer_seconds=0.25)

    # F1: a = 0.5, b = 0.8, c = 2/3
    assert result["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert result["recall"] == pytest.approx({"a": 0.5, "b": 1.0, "c": 0.5})
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert result["train_seconds"] == 1.5
    assert result["infer_seconds"] == 0.25
    assert result["n_eval"] == 6


def test_evaluate_keeps_classes_that_are_never_predicted():
    y_true = np.array([0, 1, 2])
    y_pred = np.array([0, 0, 0])

    result = evaluate(y_true, y_pred, NAMES, train_seconds=0.0, infer_seconds=0.0)

    assert result["recall"] == {"a": 1.0, "b": 0.0, "c": 0.0}
    assert np.array(result["confusion_matrix"]).shape == (3, 3)


@pytest.mark.parametrize(
    ("y_true", "y_pred", "pattern"),
    [
        ([0, 1], [0], "độ dài"),
        ([], [], "rỗng"),
        ([0, 3], [0, 1], "ngoài"),
        ([0, 1], [0, -1], "ngoài"),
        ([0, 1], [0.0, 1.0], "số nguyên"),
        ([0, 1], [True, False], "số nguyên"),
    ],
)
def test_evaluate_rejects_bad_input(y_true, y_pred, pattern):
    with pytest.raises(ValueError, match=pattern):
        evaluate(np.array(y_true), np.array(y_pred), NAMES, train_seconds=0.0, infer_seconds=0.0)


def test_majority_reference_predicts_most_frequent_train_class():
    y_train = np.array([1, 1, 1, 0, 2])
    y_eval = np.array([0, 1, 2, 1])

    result = majority_reference(y_train, y_eval, NAMES)

    assert result["majority_class"] == "b"
    assert result["recall"] == {"a": 0.0, "b": 1.0, "c": 0.0}
    assert result["macro_f1"] == pytest.approx((0 + 2 / 3 + 0) / 3)
    assert "train_seconds" not in result


def test_aggregate_seeds_mean_and_sample_std():
    per_seed = [
        {"macro_f1": 0.8, "recall": {"a": 1.0}, "train_seconds": 2.0, "infer_seconds": 1.0},
        {"macro_f1": 0.6, "recall": {"a": 0.5}, "train_seconds": 4.0, "infer_seconds": 3.0},
    ]

    summary = aggregate_seeds(per_seed)

    assert summary["n_seeds"] == 2
    assert summary["macro_f1"]["mean"] == pytest.approx(0.7)
    assert summary["macro_f1"]["std"] == pytest.approx(np.std([0.8, 0.6], ddof=1))
    assert summary["recall"]["a"]["mean"] == pytest.approx(0.75)
    assert summary["train_seconds"]["mean"] == pytest.approx(3.0)
    assert summary["infer_seconds"]["std"] == pytest.approx(np.std([1.0, 3.0], ddof=1))


def test_aggregate_single_seed_has_no_std():
    summary = aggregate_seeds(
        [{"macro_f1": 0.8, "recall": {"a": 1.0}, "train_seconds": 2.0, "infer_seconds": 1.0}]
    )

    assert summary["macro_f1"] == {"mean": 0.8, "std": None}


def test_aggregate_empty_raises():
    with pytest.raises(ValueError):
        aggregate_seeds([])


def test_sum_confusion_matrices():
    per_seed = [{"confusion_matrix": [[1, 0], [0, 1]]}, {"confusion_matrix": [[2, 1], [0, 3]]}]

    assert sum_confusion_matrices(per_seed) == [[3, 1], [0, 4]]


def test_save_confusion_matrix_writes_csv_and_png(tmp_path):
    cm = [[5, 1, 0], [0, 3, 2], [0, 0, 0]]

    save_confusion_matrix(cm, NAMES, tmp_path, title="thử")

    table = pd.read_csv(tmp_path / "confusion_matrix.csv", index_col=0)
    assert list(table.columns) == list(NAMES)
    assert table.loc["b", "c"] == 2
    assert (tmp_path / "confusion_matrix.png").stat().st_size > 0

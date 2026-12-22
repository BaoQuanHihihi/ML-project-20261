"""Test cho src/cross_validate.py: cách chia, không đụng test, LightGBM không dừng sớm, tổng hợp kết quả."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src import cross_validate as cv
from src.data import load_split
from src.experiment import DirtyWorktreeError, ExperimentConfigError, load_experiment_config
from src.protocol import PROJECT_ROOT, load_protocol
from src.summarize import load_runs
from tests.conftest import CLASS_NAMES, git, update_protocol, write_yaml

RF_PARAMS = {"n_estimators": 5, "max_depth": 4}
LGBM_PARAMS = {
    "n_estimators": 3000,
    "early_stopping_rounds": 100,
    "learning_rate": 0.05,
    "num_leaves": 4,
    "n_jobs": 1,
}


def _noisy_data(n_rows: int = 300) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    y = np.arange(n_rows) % 3
    X = pd.DataFrame({"a": y + rng.normal(0, 1.5, n_rows), "b": rng.normal(size=n_rows)})
    return X, y.astype(np.int64)


@pytest.fixture
def cv_project(git_project: Path) -> Path:
    """Dự án tạm có configs/rf.yaml và configs/lgbm.yaml đã commit."""
    for name, params in (("rf", RF_PARAMS), ("lgbm", LGBM_PARAMS)):
        write_yaml(
            git_project / "configs" / f"{name}.yaml", {"model": name, "features": "all", "params": params}
        )
    git(git_project, "add", "-A")
    git(git_project, "commit", "-q", "-m", "configs")
    return git_project


# --- Cách chia ---------------------------------------------------------------


def test_folds_are_disjoint_and_score_every_row_exactly_once():
    y = np.repeat([0, 1, 2], [300, 120, 13])

    folds = cv.make_folds(y)

    assert len(folds) == 5
    for train_rows, scored_rows in folds:
        assert set(train_rows).isdisjoint(scored_rows)
        assert len(train_rows) + len(scored_rows) == len(y)
    np.testing.assert_array_equal(np.sort(np.concatenate([scored for _, scored in folds])), np.arange(len(y)))


def test_folds_are_stratified_and_reproducible():
    y = np.repeat([0, 1, 2], [300, 120, 13])

    first, second = cv.make_folds(y), cv.make_folds(y)
    counts = cv.fold_class_counts(y, first, CLASS_NAMES)

    for (_, a), (_, b) in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert list(counts["fold"]) == [1, 2, 3, 4, 5]
    assert set(counts["Benign"]) == {60} and set(counts["ddos"]) == {24}
    assert set(counts["ransomware"]) == {2, 3} and counts["ransomware"].sum() == 13
    assert counts["total"].sum() == len(y)


# --- Dữ liệu: chỉ train + val --------------------------------------------------


def test_pool_is_train_plus_val_even_when_test_set_is_open(ready_project: Path):
    update_protocol(ready_project, test_set_open=True)
    protocol = load_protocol(ready_project / "configs" / "protocol.yaml")
    full = load_split(protocol, include_test=True)

    pool = cv.load_pool(protocol)

    assert len(pool.X) == len(full.X_train) + len(full.X_val) == len(pool.y)
    np.testing.assert_array_equal(pool.y, np.concatenate([full.y_train, full.y_val]))
    pooled_rows = set(pool.X.itertuples(index=False, name=None))
    assert pooled_rows.isdisjoint(full.X_test.itertuples(index=False, name=None))
    assert list(pool.X.index) == list(range(len(pool.X)))


def test_pool_never_requests_test_and_refuses_it_if_returned(ready_project: Path, monkeypatch):
    update_protocol(ready_project, test_set_open=True)
    protocol = load_protocol(ready_project / "configs" / "protocol.yaml")
    requested: list[bool] = []

    def leaky_load_split(protocol: Any, *, include_test: bool = False, **kwargs: Any):
        requested.append(include_test)
        return load_split(protocol, include_test=True, **kwargs)

    monkeypatch.setattr(cv, "load_split", leaky_load_split)

    with pytest.raises(RuntimeError, match="test"):
        cv.load_pool(protocol)
    assert requested == [False]


# --- LightGBM không dừng sớm ---------------------------------------------------


def test_lgbm_grows_exactly_128_rounds_and_predicts_with_all_of_them():
    X, y = _noisy_data()
    model = cv.build_cv_model("lgbm", LGBM_PARAMS)

    model.fit(X, y, None, None)

    booster = model._classifier.booster_
    assert cv.LGBM_ROUNDS == 128 and booster.current_iteration() == 128
    all_rounds = booster.predict(X, num_iteration=128).argmax(axis=1)
    np.testing.assert_array_equal(model.predict(X), all_rounds)


def test_lgbm_fit_gets_no_eval_data_and_no_callbacks(monkeypatch):
    X, y = _noisy_data()
    calls: list[tuple[int, dict[str, Any]]] = []
    original = lgb.LGBMClassifier.fit

    def spy(self, *args: Any, **kwargs: Any):
        calls.append((len(args), kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", spy)
    cv.build_cv_model("lgbm", LGBM_PARAMS).fit(X, y, None, None)

    assert calls == [(2, {})]


def test_lgbm_refuses_scoring_data_in_fit():
    X, y = _noisy_data()

    with pytest.raises(ValueError, match="không nhận"):
        cv.build_cv_model("lgbm", LGBM_PARAMS).fit(X, y, X, y)


def test_lgbm_reports_when_boosting_ends_before_128_rounds():
    X, y = _noisy_data()
    model = cv.build_cv_model("lgbm", {**LGBM_PARAMS, "min_child_samples": len(X)})

    with pytest.raises(RuntimeError, match="128"):
        model.fit(X, y, None, None)


def test_real_configs_keep_every_param_except_lgbm_round_settings():
    for name in ("rf", "lgbm"):
        config = load_experiment_config(Path(PROJECT_ROOT) / "configs" / f"{name}.yaml")
        model = cv.build_cv_model(name, config.params)
        expected = dict(config.params)
        if name == "lgbm":
            del expected["early_stopping_rounds"]
            expected["n_estimators"] = 128
        assert model.params == expected
        assert model.seed == 0


# --- Chấm điểm và tổng hợp -----------------------------------------------------


def test_score_adds_precision_and_f1_consistent_with_macro_f1():
    y_true, y_pred = np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, 1, 0])

    result = cv.score(y_true, y_pred, CLASS_NAMES, train_seconds=1.0, infer_seconds=0.5)

    assert result["precision"] == pytest.approx({"Benign": 0.5, "ddos": 2 / 3, "ransomware": 0.0})
    assert result["recall"] == pytest.approx({"Benign": 0.5, "ddos": 1.0, "ransomware": 0.0})
    assert result["f1"] == pytest.approx({"Benign": 0.5, "ddos": 0.8, "ransomware": 0.0})
    assert np.mean(list(result["f1"].values())) == pytest.approx(result["macro_f1"])


def _result(macro_f1: float) -> dict[str, Any]:
    per_class = {name: macro_f1 for name in CLASS_NAMES}
    return {
        "macro_f1": macro_f1,
        "precision": per_class,
        "recall": per_class,
        "f1": per_class,
        "train_seconds": 2.0,
        "infer_seconds": 1.0,
    }


def test_summary_uses_sample_std_and_counts_strict_lgbm_wins():
    rf, lgbm = [0.70, 0.72, 0.74], [0.73, 0.72, 0.73]
    results = {"rf": [_result(v) for v in rf], "lgbm": [_result(v) for v in lgbm]}

    summary = cv.summarize_folds(results)

    assert summary["models"]["rf"]["macro_f1"] == pytest.approx({"mean": 0.72, "std": 0.02})
    assert summary["models"]["lgbm"]["f1"]["ddos"]["std"] == pytest.approx(np.std(lgbm, ddof=1))
    difference = summary["macro_f1_lgbm_minus_rf"]
    assert difference["per_fold"] == pytest.approx([0.03, 0.0, -0.01])
    assert difference["mean"] == pytest.approx(0.02 / 3)
    assert difference["std"] == pytest.approx(np.std([0.03, 0.0, -0.01], ddof=1))
    assert (difference["lgbm_wins"], difference["n_folds"]) == (1, 3)


# --- Chạy trọn vẹn ---------------------------------------------------------------


class RecordingModel:
    """Ghi lại dòng nào được train và dòng nào được chấm."""

    log: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    def __init__(self, name: str) -> None:
        self.name = name
        self.params: dict[str, Any] = {}

    def fit(self, X_train, y_train, X_val, y_val) -> None:
        assert X_val is None and y_val is None
        self.train_rows = tuple(X_train.index)

    def predict(self, X) -> np.ndarray:
        RecordingModel.log.append((self.name, self.train_rows, tuple(X.index)))
        return np.zeros(len(X), dtype=np.int64)


def test_both_models_use_identical_folds_and_new_model_each_fold(cv_project: Path, monkeypatch):
    monkeypatch.setattr(RecordingModel, "log", [])
    monkeypatch.setattr(cv, "build_cv_model", lambda name, params: RecordingModel(name))

    cv.run_cross_validation(project_root=cv_project)

    rf = [entry[1:] for entry in RecordingModel.log if entry[0] == "rf"]
    lgbm = [entry[1:] for entry in RecordingModel.log if entry[0] == "lgbm"]
    assert len(rf) == 5 and rf == lgbm
    scored = sorted(row for _, rows in rf for row in rows)
    assert scored == list(range(len(scored)))
    assert all(set(train).isdisjoint(rows) for train, rows in rf)


def test_run_writes_all_results_and_does_not_disturb_summarize(cv_project: Path, capsys):
    update_protocol(cv_project, test_set_open=True)
    git(cv_project, "commit", "-aqm", "open test")

    run_dir = cv.run_cross_validation(project_root=cv_project)

    assert run_dir.parent == cv_project / "runs" / "cv"
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and meta["after_test_opened"] is True
    assert meta["evaluated_on"] == "cv_train_val" and meta["model_seed"] == 0
    assert meta["cv"] == {"method": "StratifiedKFold", "n_splits": 5, "shuffle": True, "random_state": 42}
    assert meta["params"]["lgbm"]["n_estimators"] == 128
    assert "early_stopping_rounds" not in meta["params"]["lgbm"]

    counts = pd.read_csv(run_dir / "fold_class_counts.csv")
    report = json.loads((run_dir / "cv_results.json").read_text(encoding="utf-8"))
    assert counts["total"].sum() == meta["n_rows"]
    assert len(report["per_fold"]) == 5
    for fold in report["per_fold"]:
        for name in ("rf", "lgbm"):
            saved = run_dir / f"fold_{fold['fold']}" / name
            assert json.loads((saved / "metrics.json").read_text(encoding="utf-8")) == fold[name]
            assert (saved / "confusion_matrix.csv").exists()
            assert np.sum(fold[name]["confusion_matrix"]) == fold["n_scored"]
    assert report["summary"]["macro_f1_lgbm_minus_rf"]["n_folds"] == 5
    assert "LightGBM − RF" in capsys.readouterr().out
    assert load_runs(cv_project / "runs") == ()


def test_refuses_dirty_worktree_and_feature_subset(cv_project: Path):
    path = cv_project / "configs" / "rf.yaml"
    write_yaml(path, {"model": "rf", "features": ["IN_BYTES"], "params": RF_PARAMS})

    with pytest.raises(DirtyWorktreeError):
        cv.run_cross_validation(project_root=cv_project)

    git(cv_project, "commit", "-aqm", "subset")
    with pytest.raises(ExperimentConfigError, match="all"):
        cv.run_cross_validation(project_root=cv_project)
    assert not (cv_project / "runs" / "cv").exists()


def test_cli_reports_errors_without_traceback(monkeypatch, capsys):
    def fail(**kwargs: Any) -> None:
        raise DirtyWorktreeError("còn thay đổi")

    monkeypatch.setattr(cv, "run_cross_validation", fail)

    assert cv.main([]) == 1
    assert "LỖI: còn thay đổi" in capsys.readouterr().err

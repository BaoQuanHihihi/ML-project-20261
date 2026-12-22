"""Test cho src/scalability.py: mẫu lồng nhau và phân tầng, không nạp test, cùng dòng cho ba mô hình."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src import model_worker, scalability as sc
from src.analysis_run import SourceRunError
from src.data import load_split
from src.experiment import DirtyWorktreeError
from src.protocol import load_protocol
from src.summarize import load_runs
from tests.conftest import CLASS_NAMES, git, update_protocol, write_yaml

SMALL_PARAMS = {
    "rf": {"n_estimators": 5, "max_depth": 4},
    "lgbm": {"n_estimators": 6, "early_stopping_rounds": 3, "num_leaves": 4, "min_child_samples": 2, "n_jobs": 1},
    "mlp": {"hidden_layers": 1, "hidden_width": 8, "batch_size": 64, "max_epochs": 2, "patience": 1},
}


@pytest.fixture
def model_project(git_project: Path, monkeypatch) -> Path:
    """Dự án tạm có config nhỏ của ba mô hình, giao thức đã mở test."""
    for name, params in SMALL_PARAMS.items():
        write_yaml(git_project / "configs" / f"{name}.yaml", {"model": name, "features": "all", "params": params})
    update_protocol(git_project, test_set_open=True)
    git(git_project, "add", "-A")
    git(git_project, "commit", "-q", "-m", "configs")
    monkeypatch.setattr(sc, "OLD_VAL_RUNS", {})
    monkeypatch.setattr(sc, "SAME_MACHINE_RUNS", {})
    return git_project


def _in_process(module: str, model: str, root: Path, out_dir: Path, commit: str, extra=()) -> None:
    sc.run_worker(model, root, out_dir)


# --- Lấy mẫu -----------------------------------------------------------------


def test_samples_are_nested_within_a_seed():
    y = np.random.default_rng(0).permutation(np.repeat([0, 1, 2], [3000, 400, 73]))

    samples = sc.nested_samples(y, seed=3)

    assert list(samples) == [0.10, 0.25, 0.50, 1.0]
    rows = list(samples.values())
    for small, large in zip(rows, rows[1:]):
        assert set(small) < set(large)
    for selected in rows:
        assert len(np.unique(selected)) == len(selected)


def test_samples_keep_the_class_ratio_and_every_class():
    y = np.random.default_rng(0).permutation(np.repeat([0, 1, 2], [3000, 400, 73]))

    for fraction, rows in sc.nested_samples(y, seed=0).items():
        counts = np.bincount(y[rows], minlength=3)
        np.testing.assert_array_less(np.abs(counts - np.bincount(y) * fraction), 0.51)
        assert (counts > 0).all()


def test_full_sample_is_the_original_training_set_in_original_order():
    y = np.random.default_rng(0).permutation(np.repeat([0, 1], [50, 9]))

    for seed in (0, 1):
        np.testing.assert_array_equal(sc.nested_samples(y, seed)[1.0], np.arange(len(y)))


def test_samples_are_reproducible_and_differ_between_seeds():
    y = np.repeat([0, 1], [500, 90])

    first, again, other = sc.nested_samples(y, 0), sc.nested_samples(y, 0), sc.nested_samples(y, 1)

    np.testing.assert_array_equal(first[0.10], again[0.10])
    assert set(first[0.10]) != set(other[0.10])


# --- Không nạp test ----------------------------------------------------------


def test_loader_never_requests_test_and_refuses_it_if_returned(ready_project: Path, monkeypatch):
    update_protocol(ready_project, test_set_open=True)
    protocol = load_protocol(ready_project / "configs" / "protocol.yaml")
    requested: list[bool] = []

    def leaky(protocol: Any, *, include_test: bool = False, **kwargs: Any):
        requested.append(include_test)
        return load_split(protocol, include_test=True, **kwargs)

    monkeypatch.setattr(model_worker, "load_split", leaky)

    with pytest.raises(RuntimeError, match="test"):
        model_worker.load_train_val(protocol)
    assert requested == [False]


# --- Tiến trình con ----------------------------------------------------------


def test_only_mlp_process_gets_single_openmp_thread(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    assert model_worker.worker_env("mlp")["OMP_NUM_THREADS"] == "1"
    assert "OMP_NUM_THREADS" not in model_worker.worker_env("rf")
    assert "OMP_NUM_THREADS" not in model_worker.worker_env("lgbm")


def test_failed_worker_is_reported(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(model_worker.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": -11})())

    with pytest.raises(model_worker.WorkerError, match="mlp.*-11"):
        model_worker.launch_worker("src.scalability", "mlp", tmp_path, tmp_path, "abc")


# --- Chạy cả thí nghiệm ------------------------------------------------------


def test_run_writes_all_results_with_identical_rows_for_all_models(model_project: Path):
    run_dir = sc.run_scalability(project_root=model_project, launch=_in_process)

    results = pd.read_csv(run_dir / "results.csv")
    assert len(results) == 3 * 2 * 4  # mô hình × seed × cỡ
    assert (results.groupby(["seed", "fraction"])["sample_sha256"].nunique() == 1).all()
    assert results.groupby("seed")["n_val"].nunique().eq(1).all() and results["n_val"].nunique() == 1
    for part in ("train", "val"):
        assert results[f"{part}_macro_f1"].between(0, 1).all()
        np.testing.assert_allclose(
            results[[f"{part}_f1_{name}" for name in CLASS_NAMES]].mean(axis=1), results[f"{part}_macro_f1"]
        )
    gap = pd.read_csv(run_dir / "train_val_gap_100.csv")
    np.testing.assert_allclose(gap["gap_mean"], gap["train_mean"] - gap["val_mean"])
    counts = pd.read_csv(run_dir / "class_counts.csv")
    assert set(counts["fraction"]) == {0.10, 0.25, 0.50, 1.0} and set(CLASS_NAMES) <= set(counts)
    for name in ("macro_f1_by_train_size.png", "rare_class_f1_by_train_size.png", "summary.csv"):
        assert (run_dir / name).stat().st_size > 0
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed" and meta["evaluated_on"] == "val"
    assert "test" in meta["note"] and not load_runs(model_project / "runs")


def test_mismatched_rows_between_models_are_rejected(model_project: Path):
    def tampered(module: str, model: str, root: Path, out_dir: Path, commit: str, extra=()) -> None:
        sc.run_worker(model, root, out_dir)
        if model == "lgbm":
            path = out_dir / model / model_worker.RESULTS_FILE
            rows = json.loads(path.read_text(encoding="utf-8"))
            rows[0]["sample_sha256"] = "khac"
            path.write_text(json.dumps(rows), encoding="utf-8")

    with pytest.raises(RuntimeError, match="cùng"):
        sc.run_scalability(project_root=model_project, launch=tampered)


def test_run_requires_clean_commit(model_project: Path):
    (model_project / "moi.txt").write_text("x", encoding="utf-8")

    with pytest.raises(DirtyWorktreeError):
        sc.run_scalability(project_root=model_project, launch=_in_process)


def test_missing_reference_run_stops_before_training(model_project: Path, monkeypatch):
    monkeypatch.setattr(sc, "OLD_VAL_RUNS", {"rf": "rf/khong_co"})

    with pytest.raises(SourceRunError):
        sc.run_scalability(project_root=model_project, launch=lambda *a, **k: pytest.fail("đã train"))


def test_worker_refuses_a_commit_other_than_the_parent(model_project: Path, tmp_path: Path):
    with pytest.raises(model_worker.WorkerError, match="commit"):
        model_worker.require_same_commit(model_project, "0" * 40)


def test_mlp_runs_in_a_real_subprocess(model_project: Path, tmp_path: Path):
    commit = git(model_project, "rev-parse", "HEAD")

    model_worker.launch_worker("src.scalability", "mlp", model_project, tmp_path, commit)

    assert len(model_worker.read_results(tmp_path, "mlp")) == 2 * 4

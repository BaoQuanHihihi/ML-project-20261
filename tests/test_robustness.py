"""Test cho src/robustness.py: cột mã không bị nhiễu, val gốc không bị sửa, mức 0% phải khớp, không đọc điểm test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import model_worker, robustness as rb, saved_models as sm, scalability as sc
from src.analysis_run import SourceRunError
from src.data import load_split
from src.experiment import run_experiment
from src.protocol import load_protocol
from tests.conftest import CLASS_NAMES, git
from tests.test_scalability import _in_process as _scalability_in_process
from tests.test_scalability import model_project  # noqa: F401 (fixture)

ALL_COLUMNS = (*rb.NOISE_COLUMNS, *rb.UNTOUCHED_COLUMNS)


def _val(n_rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({name: rng.integers(0, 5000, n_rows).astype(np.int32) for name in ALL_COLUMNS})


# --- Danh sách cột -----------------------------------------------------------


def test_column_lists_cover_33_features_without_overlap():
    assert len(rb.NOISE_COLUMNS) == 20 and len(rb.UNTOUCHED_COLUMNS) == 13
    assert set(rb.NOISE_COLUMNS).isdisjoint(rb.UNTOUCHED_COLUMNS)
    forbidden = ("PROTO", "FLAGS", "TTL", "TCP_WIN", "TYPE", "RET_CODE")
    assert not [name for name in rb.NOISE_COLUMNS if any(word in name for word in forbidden)]


def test_unknown_feature_set_is_rejected():
    with pytest.raises(ValueError, match="cột"):
        rb.check_columns([*ALL_COLUMNS[:-1], "LA"])


# --- Nhiễu -------------------------------------------------------------------


def test_noise_leaves_code_columns_and_original_val_untouched():
    X = _val()
    before = X.copy(deep=True)

    noisy = rb.add_noise(X, rb.noise_draws(len(X), seed=0), 0.20)

    pd.testing.assert_frame_equal(X, before)
    pd.testing.assert_frame_equal(noisy[list(rb.UNTOUCHED_COLUMNS)], before[list(rb.UNTOUCHED_COLUMNS)])
    assert list(noisy.columns) == list(X.columns)
    assert all((noisy[name] != X[name]).any() for name in rb.NOISE_COLUMNS)


@pytest.mark.parametrize("level", rb.LEVELS)
def test_noise_stays_in_range_and_is_nonnegative_integer(level: float):
    X = _val()

    noisy = rb.add_noise(X, rb.noise_draws(len(X), seed=1), level)

    for name in rb.NOISE_COLUMNS:
        assert np.issubdtype(noisy[name].dtype, np.integer) and (noisy[name] >= 0).all()
        assert ((noisy[name] - X[name]).abs() <= level * X[name] + 0.5 + 1e-9).all()


def test_noise_does_not_overflow_small_integer_types():
    X = _val(4).assign(RETRANSMITTED_IN_PKTS=np.array([32767] * 4, dtype=np.int16))

    noisy = rb.add_noise(X, np.ones((4, len(rb.NOISE_COLUMNS))), 0.20)

    assert (noisy["RETRANSMITTED_IN_PKTS"] == 39320).all()


# --- Thiếu -------------------------------------------------------------------


def test_missing_replaces_exact_share_of_cells_with_train_median():
    X = _val().astype(np.int64) + 1
    before = X.copy(deep=True)
    medians = pd.Series(-1.0, index=X.columns)  # giá trị không có trong X nên đếm được ô bị thay
    order = rb.missing_order(X.shape, seed=0)

    replaced = {level: rb.fill_missing(X, order, level, medians) == -1 for level in rb.LEVELS}

    pd.testing.assert_frame_equal(X, before)
    for level, mask in replaced.items():
        assert int(mask.to_numpy().sum()) == round(level * X.size)
        assert mask.any().all()  # có ở cả 33 cột
    assert not (replaced[0.05] & ~replaced[0.10]).to_numpy().any()
    assert not (replaced[0.10] & ~replaced[0.20]).to_numpy().any()


def test_corruption_is_reproducible_and_differs_between_seeds():
    np.testing.assert_array_equal(rb.noise_draws(50, 2), rb.noise_draws(50, 2))
    assert not np.array_equal(rb.noise_draws(50, 2), rb.noise_draws(50, 3))
    assert not np.array_equal(rb.missing_order((50, 33), 2), rb.missing_order((50, 33), 3))


# --- Chạy cả thí nghiệm ------------------------------------------------------


def _poison_test_scores(run_dir: Path) -> None:
    """Điểm test trong run nguồn: đọc vào là lỗi JSON, nên run chạy được nghĩa là không ai đọc."""
    for path in [*run_dir.rglob("metrics.json"), *run_dir.rglob("confusion_matrix.csv")]:
        path.write_text("KHÔNG ĐƯỢC ĐỌC", encoding="utf-8")


@pytest.fixture
def robustness_project(model_project: Path, monkeypatch) -> tuple[Path, Path]:  # noqa: F811
    """Dự án tạm có 3 run chấm test đã lưu mô hình và một run scalability; trả về (root, run scalability)."""
    commit = git(model_project, "rev-parse", "HEAD")
    runs = {name: run_experiment(model_project / "configs" / f"{name}.yaml", use_test=True, project_root=model_project)
            for name in model_worker.MODEL_NAMES}
    scalability_run = sc.run_scalability(project_root=model_project, launch=_scalability_in_process)
    for run_dir in runs.values():
        _poison_test_scores(run_dir)
    monkeypatch.setattr(sm, "SOURCE_COMMIT", commit[:7])
    monkeypatch.setattr(sm, "SOURCE_RUNS", {name: f"{name}/{path.name}" for name, path in runs.items()})
    monkeypatch.setattr(sm, "N_FEATURES", 4)
    monkeypatch.setattr(rb, "NOISE_COLUMNS", ("IN_BYTES", "OUT_BYTES"))
    monkeypatch.setattr(rb, "UNTOUCHED_COLUMNS", ("FLOW_DURATION_MILLISECONDS", "SRC_TO_DST_SECOND_BYTES"))
    return model_project, scalability_run


def _in_process(module: str, model: str, root: Path, out_dir: Path, commit: str, extra=()) -> None:
    rb.run_worker(model, root, out_dir, Path(extra[1]))


def test_run_scores_same_corrupted_val_for_all_models_without_reading_test_scores(robustness_project, monkeypatch):
    root, scalability_run = robustness_project
    requested: list[bool] = []

    def recording(protocol, *, include_test: bool = False, **kwargs):
        requested.append(include_test)
        return load_split(protocol, include_test=include_test, **kwargs)

    monkeypatch.setattr(model_worker, "load_split", recording)

    run_dir = rb.run_robustness(scalability_run, project_root=root, launch=_in_process)

    assert requested == [False] * 3  # mỗi tiến trình mô hình nạp dữ liệu một lần, không lấy test
    results = pd.read_csv(run_dir / "results.csv")
    assert len(results) == 3 * 2 * 7  # mô hình × seed × (0% + 3 nhiễu + 3 thiếu)
    assert (results.groupby(["seed", "kind", "level"])["val_sha256"].nunique() == 1).all()
    assert results["val_sha256"].nunique() == 1 + 2 * 6
    clean = results[results["kind"] == "clean"]
    assert (clean[["drop_macro_f1", *[f"drop_f1_{n}" for n in CLASS_NAMES]]] == 0).all(axis=None)
    base = results.merge(clean[["model", "seed", "macro_f1"]], on=["model", "seed"], suffixes=("", "_0"))
    np.testing.assert_allclose(base["drop_macro_f1"], base["macro_f1_0"] - base["macro_f1"])
    for name in ("noise.png", "missing.png", "summary.csv", "changed_cells.csv", "clean_check.csv"):
        assert (run_dir / name).stat().st_size > 0
    assert json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))["status"] == "completed"


def test_run_stops_when_clean_score_does_not_match(robustness_project):
    root, scalability_run = robustness_project
    path = scalability_run / "results.csv"
    table = pd.read_csv(path)
    table.assign(val_macro_f1=table["val_macro_f1"] + 0.001).to_csv(path, index=False)

    with pytest.raises(rb.CleanScoreMismatchError, match="rf"):
        rb.run_robustness(scalability_run, project_root=root, launch=_in_process)


def test_unfinished_source_run_is_rejected(robustness_project):
    root, _ = robustness_project
    meta_path = root / "runs" / sm.SOURCE_RUNS["mlp"] / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**meta, "status": "running"}), encoding="utf-8")
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)

    with pytest.raises(SourceRunError, match="running"):
        sm.require_source_run(root, "mlp", protocol)


def test_broken_mlp_run_is_not_in_the_source_list():
    assert set(sm.SOURCE_RUNS) == set(model_worker.MODEL_NAMES)
    assert all(run.endswith("_e9da166") for run in sm.SOURCE_RUNS.values())
    assert not any("1101" in run for run in sm.SOURCE_RUNS.values())

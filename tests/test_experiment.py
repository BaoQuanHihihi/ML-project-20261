import json
import re
import weakref
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

import src.experiment as experiment
from src.experiment import (
    DirtyWorktreeError,
    ExperimentConfigError,
    make_run_dir,
    resolve_config_argument,
    run_experiment,
)
from src.protocol import ChecksumMismatchError, ProtocolError, ProtocolNotReadyError, TestSetLockedError
from tests.conftest import git, update_protocol, write_yaml

RUN_NAME = re.compile(r"^\d{8}-\d{4}_fake_[0-9a-f]{7}$")


class FakeModel:
    """Mô hình giả: luôn dự đoán lớp nhiều nhất trong train."""

    def __init__(self, params, seed):
        self.params = dict(params)
        self.seed = seed
        self._label = None

    def fit(self, X_train, y_train, X_val, y_val):
        self._label = int(np.bincount(y_train).argmax())

    def predict(self, X):
        return np.full(len(X), self._label)

    def save(self, out_dir: Path):
        (out_dir / "model.txt").write_text(str(self._label), encoding="utf-8")


class MutatingModel(FakeModel):
    """Mô hình sửa dữ liệu đầu vào tại chỗ và ghi lại dữ liệu thấy lúc bắt đầu fit."""

    observations: list = []

    def fit(self, X_train, y_train, X_val, y_val):
        MutatingModel.observations.append(
            (int(X_train["IN_BYTES"].min()), len(np.unique(y_train)), int(X_val["IN_BYTES"].min()))
        )
        X_train["IN_BYTES"] = -1
        X_train.loc[:, "OUT_BYTES"] = -1
        X_val["IN_BYTES"] = -1
        y_train[:] = 0
        super().fit(X_train, y_train, X_val, y_val)

    def predict(self, X):
        X["IN_BYTES"] = -1
        return super().predict(X)


class TrackedModel(FakeModel):
    """Mô hình giả đếm số mô hình đã fit còn sống trong RAM ở thời điểm mỗi lần fit."""

    alive: weakref.WeakSet = weakref.WeakSet()
    peak_alive: int = 0

    def fit(self, X_train, y_train, X_val, y_val):
        super().fit(X_train, y_train, X_val, y_val)
        TrackedModel.alive.add(self)
        TrackedModel.peak_alive = max(TrackedModel.peak_alive, len(TrackedModel.alive))


class BrokenModel(FakeModel):
    def fit(self, X_train, y_train, X_val, y_val):
        raise RuntimeError("hỏng khi train")


@pytest.fixture
def fake_builder(monkeypatch):
    monkeypatch.setattr(experiment, "build_model", lambda name, params, seed: FakeModel(params, seed))


def _config(root):
    return root / "configs" / "fake.yaml"


def _runs(root):
    """Mọi thư mục run, nằm trong runs/<model>/."""
    runs_dir = root / "runs"
    return sorted(runs_dir.glob("*/*")) if runs_dir.exists() else []


# ---------- Bước 1: git phải sạch ----------


def test_refuses_when_worktree_has_uncommitted_changes(git_project, fake_builder):
    (git_project / "notes.txt").write_text("chưa commit", encoding="utf-8")

    with pytest.raises(DirtyWorktreeError, match="commit trước đã") as excinfo:
        run_experiment(_config(git_project), project_root=git_project)

    assert "notes.txt" in str(excinfo.value)
    assert _runs(git_project) == []


def test_refuses_repo_without_commits(ready_project, fake_builder):
    git(ready_project, "init", "-q")

    with pytest.raises(DirtyWorktreeError, match="chưa có commit"):
        run_experiment(_config(ready_project), project_root=ready_project)


def test_refuses_directory_that_is_not_a_git_repo(ready_project, fake_builder, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(ready_project.parent))

    with pytest.raises(DirtyWorktreeError, match="git"):
        run_experiment(_config(ready_project), project_root=ready_project)


# ---------- Bước 2: checksum và thư mục run ----------


def test_checksum_mismatch_raises_before_creating_run_dir(git_project, fake_builder):
    path = git_project / "data" / "processed" / "split.parquet"
    path.write_bytes(path.read_bytes() + b"x")  # data/ bị gitignore nên git vẫn sạch

    with pytest.raises(ChecksumMismatchError):
        run_experiment(_config(git_project), project_root=git_project)

    assert _runs(git_project) == []


def test_successful_run_writes_complete_record(git_project, fake_builder, capsys):
    run_dir = run_experiment(_config(git_project), project_root=git_project)

    assert RUN_NAME.match(run_dir.name), run_dir.name
    assert run_dir.parent == git_project / "runs" / "fake"
    commit = git(git_project, "rev-parse", "HEAD")
    assert run_dir.name.endswith(commit[:7])

    # config.yaml là bản sao nguyên văn
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == _config(git_project).read_text(
        encoding="utf-8"
    )

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["commit"] == commit
    assert meta["run_id"] == run_dir.name
    assert meta["seeds"] == [0, 1]
    assert meta["evaluated_on"] == "val"
    assert len(meta["data"]["dataset_sha256"]) == 64 and len(meta["data"]["split_sha256"]) == 64
    assert "numpy" in {name.lower() for name in meta["packages"]}
    assert {"platform", "python", "cpu_count"} <= set(meta["machine"])
    assert meta["started_at"] and meta["finished_at"]

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["evaluated_on"] == "val"
    assert set(metrics["per_seed"]) == {"0", "1"}
    assert metrics["summary"]["n_seeds"] == 2
    assert 0.0 <= metrics["summary"]["macro_f1"]["mean"] <= 1.0
    assert metrics["reference_majority_class"]["majority_class"] == "Benign"
    assert (run_dir / "confusion_matrix.csv").exists()

    for seed in (0, 1):
        seed_dir = run_dir / f"seed_{seed}"
        assert (seed_dir / "confusion_matrix.csv").exists()
        assert (seed_dir / "confusion_matrix.png").exists()
        assert (seed_dir / "model.txt").exists()

    # Bước 3: nhắc ghi experiment log
    out = capsys.readouterr().out
    assert run_dir.name in out and "experiment_log.md" in out


def test_run_on_test_set_requires_open_protocol(git_project, fake_builder):
    with pytest.raises(TestSetLockedError):
        run_experiment(_config(git_project), project_root=git_project, use_test=True)


def test_run_on_test_set_when_open(git_project, fake_builder):
    update_protocol(git_project, test_set_open=True)
    git(git_project, "commit", "-qam", "Cổng 3: mở test")

    run_dir = run_experiment(_config(git_project), project_root=git_project, use_test=True)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["evaluated_on"] == "test"


def test_failed_run_is_kept_and_marked_failed(git_project, monkeypatch):
    monkeypatch.setattr(experiment, "build_model", lambda name, params, seed: BrokenModel(params, seed))

    with pytest.raises(RuntimeError, match="hỏng khi train"):
        run_experiment(_config(git_project), project_root=git_project)

    (run_dir,) = _runs(git_project)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert "hỏng khi train" in meta["error"]


def test_each_seed_gets_untouched_data_even_if_model_mutates_inputs(git_project, monkeypatch):
    MutatingModel.observations = []
    monkeypatch.setattr(experiment, "build_model", lambda name, params, seed: MutatingModel(params, seed))

    run_experiment(_config(git_project), project_root=git_project)

    first, second = MutatingModel.observations
    assert first == second
    assert first[0] >= 0 and first[1] == 3 and first[2] >= 0


def test_each_seed_model_is_released_before_the_next_seed_fits(git_project, monkeypatch):
    TrackedModel.alive = weakref.WeakSet()
    TrackedModel.peak_alive = 0
    update_protocol(git_project, seeds=[0, 1, 2])
    git(git_project, "commit", "-qam", "3 seed")
    monkeypatch.setattr(experiment, "build_model", lambda name, params, seed: TrackedModel(params, seed))

    run_dir = run_experiment(_config(git_project), project_root=git_project)

    assert TrackedModel.peak_alive == 1
    assert all((run_dir / f"seed_{seed}" / "model.txt").exists() for seed in (0, 1, 2))


def test_failure_before_run_dir_leaves_nothing_behind(git_project, fake_builder, monkeypatch):
    def broken_machine_info():
        raise RuntimeError("torch hỏng")

    monkeypatch.setattr(experiment, "machine_info", broken_machine_info)

    with pytest.raises(RuntimeError, match="torch hỏng"):
        run_experiment(_config(git_project), project_root=git_project)

    assert _runs(git_project) == []


def test_tbd_seeds_in_protocol_are_refused(git_project, fake_builder):
    update_protocol(git_project, seeds="TBD")
    git(git_project, "commit", "-qam", "seeds TBD")

    with pytest.raises(ProtocolNotReadyError, match="seeds"):
        run_experiment(_config(git_project), project_root=git_project)

    assert _runs(git_project) == []


def test_duplicate_seeds_are_refused(git_project, fake_builder):
    update_protocol(git_project, seeds=[0, 0])
    git(git_project, "commit", "-qam", "seeds trùng")

    with pytest.raises(ProtocolError, match="khác nhau"):
        run_experiment(_config(git_project), project_root=git_project)


# ---------- Config mô hình ----------


def test_config_outside_repo_is_refused(git_project, fake_builder, tmp_path_factory):
    outside = write_yaml(tmp_path_factory.mktemp("outside") / "fake.yaml", {"model": "fake", "params": {}})

    with pytest.raises(ExperimentConfigError, match="trong repo"):
        run_experiment(outside, project_root=git_project)


def test_config_in_gitignored_dir_is_refused(git_project, fake_builder):
    ignored = write_yaml(git_project / "runs" / "fake.yaml", {"model": "fake", "params": {}})

    with pytest.raises(ExperimentConfigError, match="chưa được commit"):
        run_experiment(ignored, project_root=git_project)


def test_unknown_model_is_refused_before_creating_run_dir(git_project):
    write_yaml(_config(git_project), {"model": "xgboost", "features": "all", "params": {}})
    git(git_project, "commit", "-qam", "mô hình lạ")

    with pytest.raises(ExperimentConfigError, match="xgboost"):
        run_experiment(_config(git_project), project_root=git_project)

    assert _runs(git_project) == []


def test_dtree_depth_above_limit_is_refused(git_project):
    write_yaml(_config(git_project), {"model": "dtree", "features": "all", "params": {"max_depth": 5}})
    git(git_project, "commit", "-qam", "cây quá sâu")

    with pytest.raises(ExperimentConfigError, match="max_depth"):
        run_experiment(_config(git_project), project_root=git_project)


@pytest.mark.parametrize("name", ["../../x", "LGBM", "a b"])
def test_invalid_model_name_is_refused(git_project, fake_builder, name):
    write_yaml(_config(git_project), {"model": name, "features": "all", "params": {}})
    git(git_project, "commit", "-qam", "tên sai")

    with pytest.raises(ExperimentConfigError, match="model"):
        run_experiment(_config(git_project), project_root=git_project)


def test_config_with_tbd_params_is_refused(git_project, fake_builder):
    write_yaml(_config(git_project), {"model": "fake", "features": "all", "params": "TBD"})
    git(git_project, "commit", "-qam", "config TBD")

    with pytest.raises(ExperimentConfigError, match="params"):
        run_experiment(_config(git_project), project_root=git_project)


def test_config_without_model_key_is_refused(git_project, fake_builder):
    write_yaml(_config(git_project), {"params": {}})
    git(git_project, "commit", "-qam", "config thiếu model")

    with pytest.raises(ExperimentConfigError, match="model"):
        run_experiment(_config(git_project), project_root=git_project)


def test_config_feature_subset_is_used(git_project, fake_builder):
    write_yaml(_config(git_project), {"model": "fake", "features": ["IN_BYTES"], "params": {}})
    git(git_project, "commit", "-qam", "chỉ một đặc trưng")

    run_dir = run_experiment(_config(git_project), project_root=git_project)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["features"] == ["IN_BYTES"]


# ---------- Tên thư mục run ----------


def test_make_run_dir_adds_suffix_on_collision(tmp_path):
    now = datetime(2026, 11, 21, 9, 5)

    first = make_run_dir(tmp_path, "lgbm", "abcdef1234", now)
    second = make_run_dir(tmp_path, "lgbm", "abcdef1234", now)
    third = make_run_dir(tmp_path, "lgbm", "abcdef1234", now)

    assert first.parent == tmp_path / "lgbm"
    assert first.name == "20261121-0905_lgbm_abcdef1"
    assert second.name == "20261121-0905_lgbm_abcdef1_2"
    assert third.name == "20261121-0905_lgbm_abcdef1_3"


def test_make_run_dir_separates_models(tmp_path):
    now = datetime(2026, 11, 21, 9, 5)

    lgbm = make_run_dir(tmp_path, "lgbm", "abcdef1234", now)
    rf = make_run_dir(tmp_path, "rf", "abcdef1234", now)

    assert lgbm.parent == tmp_path / "lgbm"
    assert rf.parent == tmp_path / "rf"


# ---------- CLI ----------


def test_cli_reports_dirty_worktree_without_traceback(git_project, fake_builder, capsys, monkeypatch):
    monkeypatch.setattr(experiment, "PROJECT_ROOT", git_project)
    (git_project / "scratch.py").write_text("x = 1", encoding="utf-8")

    exit_code = experiment.main([str(_config(git_project))])

    assert exit_code == 1
    assert "commit trước đã" in capsys.readouterr().err


def test_cli_success(git_project, fake_builder, monkeypatch):
    monkeypatch.setattr(experiment, "PROJECT_ROOT", git_project)

    assert experiment.main([str(_config(git_project))]) == 0
    assert len(_runs(git_project)) == 1


def test_cli_accepts_config_name(git_project, fake_builder, monkeypatch):
    monkeypatch.setattr(experiment, "PROJECT_ROOT", git_project)
    monkeypatch.chdir(git_project.parent)  # tên config không phụ thuộc thư mục đang đứng

    assert experiment.main(["fake"]) == 0
    assert len(_runs(git_project)) == 1


def test_cli_reports_unknown_config_name(git_project, fake_builder, capsys, monkeypatch):
    monkeypatch.setattr(experiment, "PROJECT_ROOT", git_project)

    assert experiment.main(["xgboost"]) == 1
    assert "không tồn tại" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("lgbm", Path("/repo/configs/lgbm.yaml")),
        ("configs/lgbm.yaml", Path("configs/lgbm.yaml")),
        ("other/x.yaml", Path("other/x.yaml")),
    ],
)
def test_resolve_config_argument(argument, expected):
    assert resolve_config_argument(argument, Path("/repo")) == expected


def test_config_feature_list_with_duplicates_is_refused(git_project, fake_builder):
    write_yaml(_config(git_project), {"model": "fake", "features": ["IN_BYTES", "IN_BYTES"], "params": {}})
    git(git_project, "commit", "-qam", "cột trùng")

    with pytest.raises(ExperimentConfigError, match="trùng"):
        run_experiment(_config(git_project), project_root=git_project)


def test_config_file_must_exist(git_project, fake_builder):
    with pytest.raises(ExperimentConfigError, match="không tồn tại"):
        run_experiment(git_project / "configs" / "missing.yaml", project_root=git_project)


def test_config_must_be_a_mapping(git_project, fake_builder):
    _config(git_project).write_text(yaml.safe_dump(["a", "b"]), encoding="utf-8")
    git(git_project, "commit", "-qam", "config sai dạng")

    with pytest.raises(ExperimentConfigError):
        run_experiment(_config(git_project), project_root=git_project)

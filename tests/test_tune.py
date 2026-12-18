import json
import re
import weakref

import numpy as np
import pytest
import yaml

import src.tune as tune
from src.experiment import DirtyWorktreeError
from src.protocol import ProtocolNotReadyError
from src.tune import (
    TuningConfigError,
    grid_trials,
    load_tuning_config,
    plan_trials,
    run_tuning,
    sample_trials,
)
from tests.conftest import git, update_protocol, write_yaml

TUNE_RUN_NAME = re.compile(r"^\d{8}-\d{4}_fake_tune_[0-9a-f]{7}$")


class ConstantModel:
    """Mô hình giả: luôn đoán nhãn `label` trong params; ghi lại params và seed của mô hình đã fit."""

    fitted: list = []

    def __init__(self, params, seed):
        self.params = dict(params)
        self.seed = seed

    def fit(self, X_train, y_train, X_val, y_val):
        self.n_val = len(y_val)
        ConstantModel.fitted.append((dict(self.params), self.seed))

    def predict(self, X):
        return np.full(len(X), self.params.get("label", 0), dtype=np.int64)

    def save(self, out_dir):
        raise AssertionError("tinh chỉnh không được ghi trọng số")


class BrokenOnSecondTrial(ConstantModel):
    def fit(self, X_train, y_train, X_val, y_val):
        if self.params.get("label") == 1:
            raise RuntimeError("hỏng khi train")


class TrackedModel(ConstantModel):
    """Mô hình giả đếm số mô hình đã fit còn sống trong RAM ở thời điểm mỗi lần fit."""

    alive: weakref.WeakSet = weakref.WeakSet()
    peak_alive: int = 0

    def fit(self, X_train, y_train, X_val, y_val):
        TrackedModel.alive.add(self)
        TrackedModel.peak_alive = max(TrackedModel.peak_alive, len(TrackedModel.alive))


class EpochModel(ConstantModel):
    """Mô hình giả có dừng sớm: báo số epoch đã chạy bằng params['epochs_run']."""

    def fit(self, X_train, y_train, X_val, y_val):
        self.epochs_trained = self.params["epochs_run"]


@pytest.fixture
def epoch_builder(monkeypatch):
    monkeypatch.setattr(tune, "build_model", lambda name, params, seed: EpochModel(params, seed))


@pytest.fixture
def constant_builder(monkeypatch):
    ConstantModel.fitted = []
    monkeypatch.setattr(tune, "build_model", lambda name, params, seed: ConstantModel(params, seed))


def _commit_project(root, *, budget, config=None, name="fake"):
    """Ghi tuning_budget và config mô hình, rồi commit để worktree sạch."""
    update_protocol(root, tuning_budget=budget)
    content = config or {"model": name, "features": "all", "params": "TBD"}
    write_yaml(root / "configs" / f"{name}.yaml", content)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "tuning setup")
    return root / "configs" / f"{name}.yaml"


def _tune_runs(root):
    runs_dir = root / "runs"
    return sorted(p for p in runs_dir.glob("*/*") if "_tune_" in p.name) if runs_dir.exists() else []


def _read_trials(run_dir):
    lines = (run_dir / tune.TRIALS_FILE).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# ---------- Lưới ----------


def test_grid_trials_is_cartesian_product_in_declared_order():
    trials = grid_trials({"a": [1, 2], "b": ["x", "y"]})

    assert trials == [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}, {"a": 2, "b": "x"}, {"a": 2, "b": "y"}]


@pytest.mark.parametrize("grid", [{}, {"C": []}, {"C": 1}])
def test_grid_trials_rejects_empty_or_non_list_values(grid):
    with pytest.raises(TuningConfigError):
        grid_trials(grid)


# ---------- Random search ----------


SPACE = {
    "layers": [2, 3],
    "width": [128, 256, 512],
    "learning_rate": {"log_uniform": [1.0e-4, 1.0e-2]},
    "subsample": {"uniform": [0.5, 1.0]},
    "leaves": {"int_uniform": [16, 256]},
}


def test_sample_trials_stays_inside_the_space():
    trials = sample_trials(SPACE, n_trials=50, seed=0)

    assert len(trials) == 50
    for trial in trials:
        assert trial["layers"] in (2, 3)
        assert trial["width"] in (128, 256, 512)
        assert 1.0e-4 <= trial["learning_rate"] <= 1.0e-2
        assert 0.5 <= trial["subsample"] <= 1.0
        assert type(trial["leaves"]) is int and 16 <= trial["leaves"] <= 256


def test_sample_trials_is_reproducible_and_unique():
    first = sample_trials(SPACE, n_trials=20, seed=0)

    assert first == sample_trials(SPACE, n_trials=20, seed=0)
    assert first != sample_trials(SPACE, n_trials=20, seed=1)
    assert len({json.dumps(t, sort_keys=True) for t in first}) == 20


def test_sample_trials_returns_plain_python_numbers_rounded_to_four_significant_digits():
    trials = sample_trials(SPACE, n_trials=10, seed=0)

    for trial in trials:
        rate = trial["learning_rate"]
        assert type(rate) is float and type(trial["layers"]) is int
        assert rate == float(f"{rate:.4g}")


def test_sample_trials_on_small_discrete_space_returns_every_combination_once():
    trials = sample_trials({"a": [1, 2], "b": ["x", "y"]}, n_trials=20, seed=0)

    assert sorted(json.dumps(t, sort_keys=True) for t in trials) == sorted(
        json.dumps(t, sort_keys=True) for t in grid_trials({"a": [1, 2], "b": ["x", "y"]})
    )


@pytest.mark.parametrize(
    "space",
    [
        {},
        {"a": []},
        {"a": {"log_uniform": [0, 1]}},
        {"a": {"log_uniform": [1, 0.5]}},
        {"a": {"uniform": [1, 1]}},
        {"a": {"int_uniform": [1.5, 3]}},
        {"a": {"normal": [0, 1]}},
        {"a": {"uniform": [0, 1], "log_uniform": [1, 2]}},
        {"a": "TBD"},
        {"a": 3},
    ],
)
def test_sample_trials_rejects_invalid_space(space):
    with pytest.raises(TuningConfigError):
        sample_trials(space, n_trials=5, seed=0)


# ---------- Kế hoạch theo tuning_budget ----------


def test_plan_trials_grid_uses_protocol_grid():
    assert plan_trials({"method": "grid", "max_depth": [1, 2, 3]}, None, seed=0) == [
        {"max_depth": 1},
        {"max_depth": 2},
        {"max_depth": 3},
    ]


def test_plan_trials_random_uses_config_space_and_budget():
    trials = plan_trials({"method": "random", "n_trials": 7}, SPACE, seed=0)

    assert trials == sample_trials(SPACE, n_trials=7, seed=0)


@pytest.mark.parametrize(
    ("budget", "space", "message"),
    [
        ({"method": "random", "n_trials": 5}, None, "search_space"),
        ({"method": "grid", "C": [1, 10]}, {"C": [1]}, "search_space"),
        ({"method": "random", "n_trials": 0}, SPACE, "n_trials"),
        ({"method": "random", "n_trials": True}, SPACE, "n_trials"),
        ({"method": "random", "n_trials": 5, "C": [1]}, SPACE, "C"),
        ({"method": "bayes"}, SPACE, "method"),
        ({"n_trials": 5}, SPACE, "method"),
    ],
)
def test_plan_trials_rejects_inconsistent_budget(budget, space, message):
    with pytest.raises(TuningConfigError, match=message):
        plan_trials(budget, space, seed=0)


# ---------- Config ----------


def test_load_tuning_config_treats_tbd_params_as_no_fixed_params(tmp_path):
    content = {"model": "rf", "features": "all", "params": "TBD", "search_space": SPACE}
    path = write_yaml(tmp_path / "m.yaml", content)

    config = load_tuning_config(path)

    assert config.model == "rf"
    assert config.base_params == {}
    assert config.features is None
    assert config.search_space == SPACE


def test_load_tuning_config_keeps_fixed_params(tmp_path):
    path = write_yaml(tmp_path / "m.yaml", {"model": "dtree", "params": {"class_weight": "balanced"}})

    config = load_tuning_config(path)

    assert config.base_params == {"class_weight": "balanced"}
    assert config.search_space is None


@pytest.mark.parametrize(
    "content",
    [
        {"model": "rf", "params": "TBD", "search_space": "TBD"},
        {"model": "rf", "params": {"a": "TBD"}},
        {"params": {}},
        {"model": "Bad Name", "params": {}},
        {"model": "rf", "params": [1]},
    ],
)
def test_load_tuning_config_rejects_unready_config(tmp_path, content):
    path = write_yaml(tmp_path / "m.yaml", content)

    with pytest.raises(TuningConfigError):
        load_tuning_config(path)


def test_load_tuning_config_requires_existing_file(tmp_path):
    with pytest.raises(TuningConfigError, match="không tồn tại"):
        load_tuning_config(tmp_path / "missing.yaml")


# ---------- Chạy tinh chỉnh ----------


def test_successful_tuning_writes_every_trial_and_picks_best(git_project, constant_builder, capsys):
    config = _commit_project(
        git_project,
        budget={"fake": {"method": "grid", "label": [2, 0, 1]}},
        config={"model": "fake", "features": "all", "params": {"fixed": "x"}},
    )

    run_dir = run_tuning(config, project_root=git_project)

    assert TUNE_RUN_NAME.match(run_dir.name), run_dir.name
    assert run_dir.parent == git_project / "runs" / "fake"
    trials = _read_trials(run_dir)
    assert [t["params"] for t in trials] == [{"label": 2}, {"label": 0}, {"label": 1}]
    assert all(t["evaluated_on"] == "val" for t in trials)
    best = json.loads((run_dir / tune.BEST_FILE).read_text(encoding="utf-8"))
    assert best["trial"] == 1  # nhãn 0 (Benign) là lớp nhiều nhất nên macro-F1 cao nhất
    assert best["macro_f1"] == max(t["macro_f1"] for t in trials)
    assert best["params"] == {"fixed": "x", "label": 0}
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["commit"] == git(git_project, "rev-parse", "HEAD")
    assert meta["seed"] == 0
    assert meta["n_trials"] == 3
    assert meta["evaluated_on"] == "val"
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == config.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert yaml.safe_dump({"params": best["params"]}, allow_unicode=True, sort_keys=False) in out


def test_each_trial_gets_fixed_params_merged_with_trial_params_and_first_seed(git_project, constant_builder):
    update_protocol(git_project, seeds=[3, 4])
    config = _commit_project(
        git_project,
        budget={"fake": {"method": "grid", "label": [0, 1]}},
        config={"model": "fake", "params": {"fixed": "x", "label": 9}},
    )

    run_tuning(config, project_root=git_project)

    assert ConstantModel.fitted == [({"fixed": "x", "label": 0}, 3), ({"fixed": "x", "label": 1}, 3)]


def test_finished_trial_models_are_released_before_the_next_fit(git_project, monkeypatch):
    TrackedModel.alive = weakref.WeakSet()
    TrackedModel.peak_alive = 0
    monkeypatch.setattr(tune, "build_model", lambda name, params, seed: TrackedModel(params, seed))
    config = _commit_project(git_project, budget={"fake": {"method": "grid", "label": [0, 1, 2, 0]}})

    run_tuning(config, project_root=git_project)

    assert TrackedModel.peak_alive == 1


def test_random_search_runs_budgeted_number_of_trials(git_project, constant_builder):
    config = _commit_project(
        git_project,
        budget={"fake": {"method": "random", "n_trials": 4}},
        config={
            "model": "fake",
            "params": "TBD",
            "search_space": {"label": [0, 1, 2], "rate": {"uniform": [0, 1]}},
        },
    )

    run_dir = run_tuning(config, project_root=git_project)

    assert len(_read_trials(run_dir)) == 4


def test_tuning_never_opens_the_test_set(git_project, constant_builder, monkeypatch):
    calls = []
    original = tune.load_split

    def spy(protocol, **kwargs):
        calls.append(kwargs)
        return original(protocol, **kwargs)

    monkeypatch.setattr(tune, "load_split", spy)
    update_protocol(git_project, test_set_open=True)
    config = _commit_project(git_project, budget={"fake": {"method": "grid", "label": [0]}})

    run_tuning(config, project_root=git_project)

    assert calls and all(call.get("include_test") is False for call in calls)


def test_model_missing_from_budget_is_refused_before_creating_run_dir(git_project, constant_builder):
    config = _commit_project(git_project, budget={"rf": {"method": "random", "n_trials": 20}})

    with pytest.raises(TuningConfigError, match="fake"):
        run_tuning(config, project_root=git_project)

    assert _tune_runs(git_project) == []


def test_tbd_budget_is_refused(git_project, constant_builder):
    config = _commit_project(git_project, budget="TBD")

    with pytest.raises(ProtocolNotReadyError):
        run_tuning(config, project_root=git_project)


def test_invalid_trial_params_are_refused_before_creating_run_dir(git_project):
    config = _commit_project(
        git_project,
        budget={"dtree": {"method": "grid", "max_depth": [3, 4]}},
        config={"model": "dtree", "params": {}},
        name="dtree",
    )

    with pytest.raises(TuningConfigError, match="max_depth"):
        run_tuning(config, project_root=git_project)

    assert not (git_project / "runs").exists()


def test_dirty_worktree_is_refused(git_project, constant_builder):
    config = _commit_project(git_project, budget={"fake": {"method": "grid", "label": [0]}})
    (git_project / "notes.txt").write_text("chưa commit", encoding="utf-8")

    with pytest.raises(DirtyWorktreeError):
        run_tuning(config, project_root=git_project)


def test_failed_trial_stops_tuning_and_keeps_finished_trials(git_project, monkeypatch):
    monkeypatch.setattr(tune, "build_model", lambda name, params, seed: BrokenOnSecondTrial(params, seed))
    config = _commit_project(git_project, budget={"fake": {"method": "grid", "label": [0, 1, 2]}})

    with pytest.raises(RuntimeError, match="hỏng khi train"):
        run_tuning(config, project_root=git_project)

    (run_dir,) = _tune_runs(git_project)
    assert [t["params"] for t in _read_trials(run_dir)] == [{"label": 0}]
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert "hỏng khi train" in meta["error"]
    assert not (run_dir / tune.BEST_FILE).exists()


# ---------- Chạm trần max_epochs ----------


def _epoch_project(root, epochs_run):
    return _commit_project(
        root,
        budget={"fake": {"method": "grid", "epochs_run": epochs_run}},
        config={"model": "fake", "params": {"max_epochs": 50, "patience": 5}},
    )


def test_trials_record_epochs_and_whether_they_hit_max_epochs(git_project, epoch_builder):
    config = _epoch_project(git_project, [12, 50])

    run_dir = run_tuning(config, project_root=git_project)

    trials = _read_trials(run_dir)
    assert [t["epochs_trained"] for t in trials] == [12, 50]
    assert [t["hit_max_epochs"] for t in trials] == [False, True]
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["max_epoch_hits"] == 1
    assert meta["max_epoch_hits_to_stop"] == tune.MAX_EPOCH_HITS_TO_STOP


def test_tuning_stops_when_too_many_trials_hit_max_epochs(git_project, epoch_builder, capsys):
    limit = tune.MAX_EPOCH_HITS_TO_STOP
    config = _epoch_project(git_project, [20] + [50] * (limit + 2))

    with pytest.raises(tune.EpochCapReachedError):
        run_tuning(config, project_root=git_project)

    (run_dir,) = _tune_runs(git_project)
    trials = _read_trials(run_dir)
    assert len(trials) == limit + 1  # dừng ngay ở lần chạm trần thứ `limit`
    assert sum(t["hit_max_epochs"] for t in trials) == limit
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "stopped"
    assert "max_epochs" in meta["stop_reason"]
    assert meta["max_epoch_hits"] == limit
    assert not (run_dir / tune.BEST_FILE).exists()


def test_model_with_max_epochs_must_report_epochs_trained(git_project, constant_builder):
    config = _commit_project(
        git_project,
        budget={"fake": {"method": "grid", "label": [0, 1]}},
        config={"model": "fake", "params": {"max_epochs": 50}},
    )

    with pytest.raises(TuningConfigError, match="epochs_trained"):
        run_tuning(config, project_root=git_project)


def test_models_without_max_epochs_record_no_epoch_fields(git_project, constant_builder):
    config = _commit_project(git_project, budget={"fake": {"method": "grid", "label": [0, 1]}})

    run_dir = run_tuning(config, project_root=git_project)

    assert all("hit_max_epochs" not in t for t in _read_trials(run_dir))


class InfoModel(ConstantModel):
    """Mô hình giả báo trial_info sau fit (như số vòng boosting của LightGBM)."""

    def fit(self, X_train, y_train, X_val, y_val):
        self.trial_info = {"best_iteration": 10 + self.params["label"], "hit_n_estimators": False}


def test_trials_record_model_trial_info(git_project, monkeypatch):
    monkeypatch.setattr(tune, "build_model", lambda name, params, seed: InfoModel(params, seed))
    config = _commit_project(git_project, budget={"fake": {"method": "grid", "label": [0, 1]}})

    run_dir = run_tuning(config, project_root=git_project)

    trials = _read_trials(run_dir)
    assert [t["best_iteration"] for t in trials] == [10, 11]
    assert all(t["hit_n_estimators"] is False for t in trials)


def test_cli_reports_epoch_cap_stop_without_traceback(git_project, epoch_builder, capsys, monkeypatch):
    _epoch_project(git_project, [50] * tune.MAX_EPOCH_HITS_TO_STOP)
    monkeypatch.setattr(tune, "PROJECT_ROOT", git_project)

    assert tune.main(["fake"]) == 1
    err = capsys.readouterr().err
    assert "DỪNG" in err and "max_epochs" in err and "Traceback" not in err


def test_real_decision_tree_grid_end_to_end(git_project):
    config = _commit_project(
        git_project,
        budget={"dtree": {"method": "grid", "max_depth": [1, 2, 3]}},
        config={"model": "dtree", "features": "all", "params": {"max_depth": 3}},
        name="dtree",
    )

    run_dir = run_tuning(config, project_root=git_project)

    trials = _read_trials(run_dir)
    assert [t["params"] for t in trials] == [{"max_depth": 1}, {"max_depth": 2}, {"max_depth": 3}]
    assert all(0.0 <= t["macro_f1"] <= 1.0 for t in trials)
    assert not list(run_dir.rglob("*.joblib"))


# ---------- CLI ----------


def test_cli_success_accepts_config_name(git_project, constant_builder, monkeypatch):
    _commit_project(git_project, budget={"fake": {"method": "grid", "label": [0]}})
    monkeypatch.setattr(tune, "PROJECT_ROOT", git_project)

    assert tune.main(["fake"]) == 0
    assert len(_tune_runs(git_project)) == 1


def test_cli_reports_config_error_without_traceback(git_project, constant_builder, capsys, monkeypatch):
    _commit_project(git_project, budget={"rf": {"method": "random", "n_trials": 20}})
    monkeypatch.setattr(tune, "PROJECT_ROOT", git_project)

    assert tune.main(["fake"]) == 1
    err = capsys.readouterr().err
    assert "LỖI" in err and "Traceback" not in err

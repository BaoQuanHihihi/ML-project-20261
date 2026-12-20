import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.data import load_split
from src.experiment import run_experiment
from src.models import REGISTRY, build_model
from src.protocol import load_protocol
from src.tune import run_tuning
from tests.conftest import git, update_protocol, write_yaml

EXPECTED_MODELS = {"logreg", "dtree", "rf", "lgbm", "mlp"}


def test_registry_has_the_five_project_models():
    assert set(REGISTRY) == EXPECTED_MODELS


def test_registry_is_read_only():
    with pytest.raises(TypeError):
        REGISTRY["xgboost"] = object  # type: ignore[index]


def test_build_model_unknown_name_lists_available():
    with pytest.raises(KeyError, match="lgbm"):
        build_model("xgboost", {}, seed=0)


@pytest.mark.parametrize("depth", [0, 4, 2.5, "3", None, True])
def test_dtree_rejects_depth_outside_limit(depth):
    with pytest.raises(ValueError, match="max_depth"):
        build_model("dtree", {"max_depth": depth}, seed=0)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_dtree_accepts_depth_up_to_three(depth):
    assert build_model("dtree", {"max_depth": depth}, seed=0).params["max_depth"] == depth


def test_dtree_fits_predicts_and_saves_readable_rules(tmp_path):
    X = pd.DataFrame({"MIN_TTL": [10, 20, 70, 80], "IN_BYTES": [5, 5, 5, 5]})
    y = np.array([0, 0, 2, 2])
    model = build_model("dtree", {"max_depth": 2}, seed=1)
    model.fit(X, y, X, y)
    pred = model.predict(X)
    assert pred.dtype == np.int64
    np.testing.assert_array_equal(pred, y)

    model.save(tmp_path)
    tree = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_array_equal(tree.predict(X), y)
    rules = (tmp_path / "tree_rules.txt").read_text(encoding="utf-8")
    assert "MIN_TTL <=" in rules and "weights:" in rules
    summary = json.loads((tmp_path / "tree_summary.json").read_text(encoding="utf-8"))
    assert summary["depth"] == 1
    assert [s["feature"] for s in summary["splits"]] == ["MIN_TTL"]
    assert summary["feature_importance"] == {"MIN_TTL": 1.0}
    assert summary["leaf_predictions"] == [0, 2]


def test_dtree_passes_extra_params_to_sklearn():
    model = build_model("dtree", {"max_depth": 1, "class_weight": "balanced"}, seed=0)
    X = pd.DataFrame({"f": [0, 0, 0, 0, 0, 0, 1, 1]})
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    model.fit(X, y, X, y)
    np.testing.assert_array_equal(model.predict(X), [0, 0, 0, 0, 0, 0, 1, 1])


def test_dtree_rejects_random_state_in_config():
    with pytest.raises(ValueError, match="random_state"):
        build_model("dtree", {"random_state": 7}, seed=0)


def test_dtree_default_depth_is_three():
    model = build_model("dtree", {}, seed=0)
    X = pd.DataFrame({"f": np.arange(16)})
    model.fit(X, np.arange(16) % 16 // 2, X, np.zeros(16, dtype=int))
    assert model._tree.get_depth() == 3


def _lgbm_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.integers(0, 50, size=n), "noise": rng.normal(size=n)})
    y = np.where(X["a"] > 0.5, 2, np.where(X["b"] > 25, 1, 0)).astype(np.int64)
    return X, y


def test_lgbm_fits_predicts_and_saves_model_and_summary(tmp_path):
    import lightgbm as lgb

    X, y = _lgbm_data()
    model = build_model("lgbm", {"n_estimators": 200, "learning_rate": 0.1, "min_child_samples": 5}, seed=3)
    model.fit(X, y, X, y)
    pred = model.predict(X)
    assert pred.dtype == np.int64
    assert (pred == y).mean() > 0.95

    info = model.trial_info
    assert 1 <= info["best_iteration"] <= 200
    assert info["n_estimators"] == 200
    assert info["hit_n_estimators"] is False
    assert 0.95 < info["val_macro_f1_best_iteration"] <= 1.0

    model.save(tmp_path)
    booster = lgb.Booster(model_file=str(tmp_path / "model.txt"))
    assert booster.current_iteration() == info["best_iteration"]
    np.testing.assert_array_equal(booster.predict(X).argmax(axis=1), pred)
    summary = json.loads((tmp_path / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["best_iteration"] == info["best_iteration"]
    assert summary["early_stopping_metric"] == "macro_f1"
    assert set(summary["feature_importance_gain"]) <= {"a", "b", "noise"}
    assert {"a", "b"} <= set(summary["feature_importance_gain"])


def test_lgbm_reports_hitting_n_estimators_cap():
    X, y = _lgbm_data()
    model = build_model("lgbm", {"n_estimators": 3, "early_stopping_rounds": 5}, seed=0)
    model.fit(X, y, X, y)
    assert model.trial_info["hit_n_estimators"] is True


def test_lgbm_is_reproducible_for_a_seed():
    X, y = _lgbm_data()
    params = {"n_estimators": 30, "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 0.7}
    preds = []
    for _ in range(2):
        model = build_model("lgbm", params, seed=5)
        model.fit(X, y, X, y)
        preds.append(model.predict(X))
    np.testing.assert_array_equal(*preds)


@pytest.mark.parametrize("name", ["random_state", "objective", "metric", "num_class"])
def test_lgbm_rejects_params_it_sets_itself(name):
    with pytest.raises(ValueError, match=name):
        build_model("lgbm", {name: 1}, seed=0)


@pytest.mark.parametrize("rounds", [0, -1, 2.5, "50", True])
def test_lgbm_rejects_invalid_early_stopping_rounds(rounds):
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        build_model("lgbm", {"early_stopping_rounds": rounds}, seed=0)


def test_lgbm_macro_f1_matches_sklearn_on_all_classes():
    from sklearn.metrics import f1_score

    from src.models.lgbm import macro_f1_from_labels

    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 4, size=500)
    y_pred = rng.integers(0, 3, size=500)  # lớp 3 không bao giờ được đoán
    expected = f1_score(y_true, y_pred, labels=np.arange(5), average="macro", zero_division=0)
    assert macro_f1_from_labels(y_true, y_pred, 5) == pytest.approx(expected)


@pytest.mark.parametrize("use_log1p", [True, False])
def test_logreg_fits_predicts_int64_and_saves_loadable_pipeline(use_log1p, tmp_path):
    X_train = pd.DataFrame(
        {
            "SMALL": pd.Series([0, 1, 2, 3, 20, 21, 22, 23, 40, 41, 42, 43], dtype=np.int8),
            "MID": pd.Series(
                [0, 10, 20, 30, 5_000, 5_100, 5_200, 5_300, 500_000, 510_000, 520_000, 530_000],
                dtype=np.int32,
            ),
            "LARGE": pd.Series(
                [
                    0,
                    1_000,
                    2_000,
                    3_000,
                    80_000_000,
                    81_000_000,
                    82_000_000,
                    83_000_000,
                    80_000_000_000,
                    80_100_000_000,
                    80_200_000_000,
                    80_300_000_000,
                ],
                dtype=np.int64,
            ),
        }
    )
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    X_val = X_train.iloc[:3].copy()
    y_val = y_train[:3].copy()

    model = build_model("logreg", {"log1p": use_log1p, "max_iter": 500}, seed=7)
    model.fit(X_train, y_train, X_val, y_val)
    pred = model.predict(X_train)

    assert pred.dtype == np.int64
    np.testing.assert_array_equal(pred, y_train)

    model.save(tmp_path)
    pipeline = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_array_equal(pipeline.predict(X_train), pred)


@pytest.mark.parametrize("use_log1p", [True, False])
def test_logreg_applies_log1p_or_raw_before_scaler_on_train_only(use_log1p):
    X_train = pd.DataFrame(
        {
            "A": pd.Series([0, 1, 10, 1_000, 5_000, 10_000], dtype=np.int64),
            "B": pd.Series([1, 2, 3, 4, 5, 6], dtype=np.int8),
        }
    )
    y_train = np.array([0, 0, 0, 1, 1, 1])
    X_val = pd.DataFrame({"A": [1e12, 1e12], "B": [1e12, 1e12]})
    y_val = np.array([0, 1])

    model = build_model("logreg", {"log1p": use_log1p}, seed=0)
    model.fit(X_train, y_train, X_val, y_val)

    raw = X_train.to_numpy(dtype=np.float64)
    expected_input = np.log1p(raw) if use_log1p else raw
    expected_scaler = StandardScaler().fit(expected_input)
    scaler = model._pipeline.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, expected_scaler.mean_)
    np.testing.assert_allclose(scaler.scale_, expected_scaler.scale_)


def test_logreg_defaults_to_log1p_enabled():
    X_train = pd.DataFrame({"A": [0, 10, 1_000, 10_000], "B": [1, 2, 3, 4]})
    y_train = np.array([0, 0, 1, 1])

    model = build_model("logreg", {}, seed=0)
    model.fit(X_train, y_train, X_train, y_train)

    expected_scaler = StandardScaler().fit(np.log1p(X_train.to_numpy(dtype=np.float64)))
    scaler = model._pipeline.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, expected_scaler.mean_)
    np.testing.assert_allclose(scaler.scale_, expected_scaler.scale_)


@pytest.mark.parametrize("use_log1p", [True, False])
def test_logreg_rejects_reordered_columns_and_accepts_ndarray(use_log1p, tmp_path):
    X_train = pd.DataFrame({"A": [0.0, 1.0, 10.0, 11.0], "B": [1.0, 2.0, 5.0, 6.0]})
    y_train = np.array([0, 0, 1, 1])
    X_reordered = X_train[["B", "A"]]

    model = build_model("logreg", {"log1p": use_log1p}, seed=0)
    model.fit(X_train, y_train, X_train, y_train)
    assert list(model._pipeline.named_steps["scaler"].feature_names_in_) == ["A", "B"]
    with pytest.raises(ValueError, match="feature names"):
        model.predict(X_reordered)

    model.save(tmp_path)
    loaded = joblib.load(tmp_path / "model.joblib")
    assert list(loaded.named_steps["scaler"].feature_names_in_) == ["A", "B"]
    with pytest.raises(ValueError, match="feature names"):
        loaded.predict(X_reordered)

    X_array = X_train.to_numpy(dtype=np.float64)
    array_model = build_model("logreg", {"log1p": use_log1p}, seed=0)
    array_model.fit(X_array, y_train, X_array, y_train)
    array_pred = array_model.predict(X_array)
    assert array_pred.dtype == np.int64
    np.testing.assert_array_equal(array_pred, model.predict(X_train))


def test_logreg_rejects_negative_and_nonfinite_inputs():
    X_ok = pd.DataFrame({"A": [0.0, 1.0, 10.0, 11.0], "B": [1.0, 2.0, 5.0, 6.0]})
    X_neg = pd.DataFrame({"A": [-1.0, 1.0, 10.0, 11.0], "B": [1.0, 2.0, 5.0, 6.0]})
    X_nan = pd.DataFrame({"A": [np.nan, 1.0, 10.0, 11.0], "B": [1.0, 2.0, 5.0, 6.0]})
    X_inf = pd.DataFrame({"A": [np.inf, 1.0, 10.0, 11.0], "B": [1.0, 2.0, 5.0, 6.0]})
    X_ninf = pd.DataFrame({"A": [-np.inf, 1.0, 10.0, 11.0], "B": [1.0, 2.0, 5.0, 6.0]})
    y = np.array([0, 0, 1, 1])

    bad_raw_cases = [
        (X_nan, "NaN hoặc vô cực"),
        (X_inf, "NaN hoặc vô cực"),
        (X_ninf, "NaN hoặc vô cực"),
    ]
    bad_log_cases = [(X_neg, "giá trị âm"), *bad_raw_cases]

    m_log = build_model("logreg", {"log1p": True}, seed=0)
    for bad, pattern in bad_log_cases:
        with pytest.raises(ValueError, match=pattern):
            m_log.fit(bad, y, X_ok, y)
    m_log.fit(X_ok, y, X_ok, y)
    for bad, pattern in bad_log_cases:
        with pytest.raises(ValueError, match=pattern):
            m_log.predict(bad)

    m_raw = build_model("logreg", {"log1p": False}, seed=0)
    for bad, pattern in bad_raw_cases:
        with pytest.raises(ValueError, match=pattern):
            m_raw.fit(bad, y, X_ok, y)
    m_raw.fit(X_neg, y, X_neg, y)
    assert m_raw.predict(X_neg).dtype == np.int64
    for bad, pattern in bad_raw_cases:
        with pytest.raises(ValueError, match=pattern):
            m_raw.predict(bad)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"random_state": 0}, "random_state"),
        ({"log1p": "yes"}, "log1p"),
        ({"log1p": 1}, "log1p"),
        ({"unknown_param": 1}, "unknown_param"),
        ({"multi_class": "multinomial"}, "multi_class"),
        ({"C": -1}, "C"),
        ({"solver": "khong_co"}, "solver"),
        ({"max_iter": 0}, "max_iter"),
        ({"max_iter": True}, "max_iter"),
    ],
)
def test_logreg_rejects_random_state_and_invalid_params(params, match):
    with pytest.raises(ValueError, match=match):
        build_model("logreg", params, seed=0)


def test_logreg_works_with_grid_tuning_and_experiment_pipeline(git_project):
    update_protocol(git_project, tuning_budget={"logreg": {"method": "grid", "C": [0.1, 1.0]}})
    config_path = write_yaml(
        git_project / "configs" / "logreg.yaml",
        {"model": "logreg", "features": "all", "params": {"log1p": True, "max_iter": 500}},
    )
    git(git_project, "add", "-A")
    git(git_project, "commit", "-q", "-m", "logreg tuning setup")

    tune_dir = run_tuning(config_path, project_root=git_project)
    tune_meta = json.loads((tune_dir / "meta.json").read_text(encoding="utf-8"))
    best = json.loads((tune_dir / "best.json").read_text(encoding="utf-8"))
    assert tune_meta["status"] == "completed"
    assert tune_meta["n_trials"] == 2
    assert best["params"]["C"] in (0.1, 1.0)
    assert best["params"]["log1p"] is True

    write_yaml(
        config_path,
        {"model": "logreg", "features": "all", "params": best["params"]},
    )
    git(git_project, "commit", "-qam", "logreg best params")

    exp_dir = run_experiment(config_path, project_root=git_project)
    exp_meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
    metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
    assert exp_meta["status"] == "completed"
    assert metrics["evaluated_on"] == "val"
    assert 0.0 <= metrics["summary"]["macro_f1"]["mean"] <= 1.0
    split = load_split(load_protocol(git_project / "configs" / "protocol.yaml"))
    for seed in (0, 1):
        model_path = exp_dir / f"seed_{seed}" / "model.joblib"
        assert model_path.exists()
        pipeline = joblib.load(model_path)
        pred = pipeline.predict(split.X_val)
        assert pred.shape == (len(split.X_val),)
        assert set(pred).issubset({0, 1, 2})


@pytest.mark.parametrize("reserved", ["random_state", "n_jobs"])
def test_rf_rejects_reserved_params_in_config(reserved):
    with pytest.raises(ValueError, match=reserved):
        build_model("rf", {reserved: 1}, seed=0)


def test_rf_uses_protocol_seed_and_all_cores():
    model = build_model("rf", {"n_estimators": 7}, seed=3)
    assert model._forest.random_state == 3
    assert model._forest.n_jobs == -1
    assert model._forest.n_estimators == 7


def test_rf_fits_predicts_and_saves(tmp_path):
    X = pd.DataFrame({"IN_BYTES": np.repeat([10, 500, 9000], 20)})
    y = np.repeat([0, 1, 2], 20)
    model = build_model("rf", {"n_estimators": 10}, seed=0)
    model.fit(X, y, X, y)

    pred = model.predict(X)
    assert pred.dtype == np.int64
    np.testing.assert_array_equal(pred, y)

    model.save(tmp_path)
    forest = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_array_equal(forest.predict(X), y)


def test_rf_is_reproducible_for_same_seed():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.random((200, 4)), columns=list("abcd"))
    y = rng.integers(0, 3, 200)
    preds = []
    for _ in range(2):
        model = build_model("rf", {"n_estimators": 5}, seed=2)
        model.fit(X, y, X, y)
        preds.append(model.predict(X))
    np.testing.assert_array_equal(preds[0], preds[1])


# ---------- MLP (B08) ----------


def _mlp_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "bytes": rng.lognormal(6, 3, size=n),  # đuôi dài như IN_BYTES
            "pkts": rng.integers(1, 100, size=n),
            "noise": rng.uniform(0, 1, size=n),
        }
    )
    y = np.where(np.log1p(X["bytes"]) > 8, 2, np.where(X["pkts"] > 50, 1, 0)).astype(np.int64)
    return X, y


MLP_SMALL = {"hidden_layers": 2, "hidden_width": 32, "learning_rate": 0.01, "batch_size": 64, "max_epochs": 30}


def test_mlp_fits_predicts_and_saves_model_scaler_and_summary(tmp_path):
    import torch

    from src.models.mlp import build_network

    X, y = _mlp_data()
    model = build_model("mlp", MLP_SMALL, seed=1)
    model.fit(X, y, X, y)
    pred = model.predict(X)
    assert pred.dtype == np.int64
    assert (pred == y).mean() > 0.9
    assert 1 <= model.epochs_trained <= 30
    assert 1 <= model.trial_info["best_epoch"] <= model.epochs_trained

    model.save(tmp_path)
    preprocess = joblib.load(tmp_path / "scaler.joblib")
    summary = json.loads((tmp_path / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["log1p"] is True
    assert summary["epochs_trained"] == model.epochs_trained
    assert len(summary["history"]) == model.epochs_trained
    arch = summary["architecture"]
    network = build_network(arch["n_features"], arch["n_classes"], arch["hidden_layers"], arch["hidden_width"], arch["dropout"])
    network.load_state_dict(torch.load(tmp_path / "model.pt"))
    network.eval()
    with torch.no_grad():
        logits = network(torch.as_tensor(preprocess.transform(X), dtype=torch.float32))
    np.testing.assert_array_equal(logits.argmax(dim=1).numpy(), pred)


def test_mlp_keeps_best_epoch_weights_and_stops_after_patience():
    X, y = _mlp_data()
    model = build_model("mlp", {**MLP_SMALL, "patience": 2, "max_epochs": 40}, seed=0)
    model.fit(X, y, X, y)
    history = model._history
    best = max(range(len(history)), key=lambda i: (history[i]["val_macro_f1"], -i))
    assert model.trial_info["best_epoch"] == best + 1
    if model.epochs_trained < 40:
        assert model.epochs_trained - model.trial_info["best_epoch"] == 2
    from sklearn.metrics import f1_score

    score = f1_score(y, model.predict(X), labels=[0, 1, 2], average="macro", zero_division=0)
    assert score == pytest.approx(model.trial_info["val_macro_f1_best_epoch"])


def test_mlp_is_reproducible_for_a_seed():
    X, y = _mlp_data()
    params = {**MLP_SMALL, "dropout": 0.3, "max_epochs": 5}
    runs = []
    for _ in range(2):
        model = build_model("mlp", params, seed=4)
        model.fit(X, y, X, y)
        runs.append((model.predict(X), [h["train_loss"] for h in model._history]))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    assert runs[0][1] == runs[1][1]


@pytest.mark.parametrize("use_log1p", [True, False])
def test_mlp_preprocessing_matches_logreg_and_fits_on_train_only(use_log1p):
    from sklearn.preprocessing import StandardScaler

    X_train, y_train = _mlp_data(seed=0)
    X_val, y_val = _mlp_data(seed=1)
    model = build_model("mlp", {**MLP_SMALL, "max_epochs": 1, "log1p": use_log1p}, seed=0)
    model.fit(X_train, y_train, X_val, y_val)
    raw = X_train.to_numpy(dtype=np.float64)
    expected = StandardScaler().fit(np.log1p(raw) if use_log1p else raw)
    scaler = model._preprocess.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, expected.mean_)
    np.testing.assert_allclose(scaler.scale_, expected.scale_)


def test_mlp_rejects_negative_values_with_log1p():
    X, y = _mlp_data()
    X.loc[0, "pkts"] = -1
    model = build_model("mlp", {**MLP_SMALL, "max_epochs": 1}, seed=0)
    with pytest.raises(ValueError, match="giá trị âm"):
        model.fit(X, y, X, y)


@pytest.mark.parametrize(
    "params, message",
    [
        ({"hidden_layer": 2}, "không hợp lệ"),
        ({"class_weight": "balanced"}, "không hợp lệ"),
        ({"hidden_layers": 0}, "hidden_layers"),
        ({"hidden_width": 2.5}, "hidden_width"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": -0.1}, "dropout"),
        ({"learning_rate": 0}, "learning_rate"),
        ({"batch_size": True}, "batch_size"),
        ({"weight_decay": -1e-5}, "weight_decay"),
        ({"max_epochs": 0}, "max_epochs"),
        ({"patience": "5"}, "patience"),
        ({"log1p": 1}, "log1p"),
    ],
)
def test_mlp_rejects_invalid_params(params, message):
    with pytest.raises(ValueError, match=message):
        build_model("mlp", params, seed=0)


def test_mlp_param_names_match_config_search_space():
    import yaml

    from src.models.mlp import DEFAULTS

    from src.protocol import PROJECT_ROOT

    config = yaml.safe_load((PROJECT_ROOT / "configs" / "mlp.yaml").read_text(encoding="utf-8"))
    assert set(config["search_space"]) <= set(DEFAULTS)
    assert set(config["params"]) <= set(DEFAULTS)


def test_baseline_keeps_old_log1p_names_for_saved_b05_pipelines():
    from src.models import baseline, preprocessing

    assert baseline._frame_log1p_nonnegative is preprocessing.frame_log1p_nonnegative
    assert baseline._frame_finite_float64 is preprocessing.frame_finite_float64

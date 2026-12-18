import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models import REGISTRY, build_model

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


@pytest.mark.parametrize("name", sorted(EXPECTED_MODELS - {"dtree", "lgbm"}))
def test_model_skeletons_are_not_implemented_yet(name, tmp_path):
    model = build_model(name, {"any": 1}, seed=0)
    X = pd.DataFrame({"f": [1.0, 2.0]})
    y = np.array([0, 1])

    assert model.seed == 0
    assert model.params == {"any": 1}
    with pytest.raises(NotImplementedError, match="backlog"):
        model.fit(X, y, X, y)
    with pytest.raises(NotImplementedError):
        model.predict(X)
    with pytest.raises(NotImplementedError):
        model.save(tmp_path)

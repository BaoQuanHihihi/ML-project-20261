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


@pytest.mark.parametrize("name", sorted(EXPECTED_MODELS - {"dtree"}))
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

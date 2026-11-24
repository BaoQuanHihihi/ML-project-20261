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


@pytest.mark.parametrize("depth", [0, 4, 2.5, "3"])
def test_dtree_rejects_depth_outside_limit(depth):
    with pytest.raises(ValueError, match="max_depth"):
        build_model("dtree", {"max_depth": depth}, seed=0)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_dtree_accepts_depth_up_to_three(depth):
    assert build_model("dtree", {"max_depth": depth}, seed=0).params["max_depth"] == depth


@pytest.mark.parametrize("name", sorted(EXPECTED_MODELS))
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

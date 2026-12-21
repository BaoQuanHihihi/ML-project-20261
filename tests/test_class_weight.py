"""B09: trọng số lớp `balanced_sqrt` (căn bậc hai của `balanced`) cho RF, LightGBM, LR."""

import numpy as np
import pandas as pd
import pytest

from src.models import build_model
from src.models.class_weight import BALANCED_SQRT, balanced_sqrt_weights, split_class_weight


def _imbalanced_data(seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], [300, 60, 12]).astype(np.int64)
    X = pd.DataFrame({"a": rng.random(size=len(y)) + y, "b": rng.integers(0, 50, size=len(y))})
    return X, y


def test_balanced_sqrt_weights_are_square_root_of_sklearn_balanced():
    from sklearn.utils.class_weight import compute_class_weight

    y = np.repeat([0, 1, 2], [300, 60, 12])
    balanced = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y)

    weights = balanced_sqrt_weights(y)

    assert list(weights) == [0, 1, 2]
    assert all(type(key) is int and type(value) is float for key, value in weights.items())
    np.testing.assert_allclose(list(weights.values()), np.sqrt(balanced))


def test_balanced_sqrt_weights_rejects_empty_labels():
    with pytest.raises(ValueError, match="y_train"):
        balanced_sqrt_weights(np.array([], dtype=np.int64))


def test_split_class_weight_removes_only_balanced_sqrt():
    params = {"n_estimators": 5, "class_weight": BALANCED_SQRT}

    estimator_params, use_sqrt = split_class_weight(params)

    assert estimator_params == {"n_estimators": 5}
    assert use_sqrt is True
    assert params == {"n_estimators": 5, "class_weight": BALANCED_SQRT}  # không sửa dict gốc
    assert split_class_weight({"class_weight": "balanced"}) == ({"class_weight": "balanced"}, False)
    assert split_class_weight({}) == ({}, False)


def _fitted_class_weight(name, model):
    if name == "rf":
        return model._forest.class_weight
    if name == "lgbm":
        return model._classifier.class_weight
    return model._pipeline.named_steps["clf"].class_weight


@pytest.mark.parametrize(
    "name, extra",
    [("rf", {"n_estimators": 5}), ("lgbm", {"n_estimators": 20, "min_child_samples": 5}), ("logreg", {})],
)
def test_models_fit_with_balanced_sqrt_from_train_labels(name, extra):
    X, y = _imbalanced_data()
    model = build_model(name, {**extra, "class_weight": BALANCED_SQRT}, seed=0)

    model.fit(X, y, X.iloc[:30], y[:30])

    assert _fitted_class_weight(name, model) == balanced_sqrt_weights(y)
    assert model.params["class_weight"] == BALANCED_SQRT
    assert model.predict(X).dtype == np.int64


@pytest.mark.parametrize("name", ["rf", "lgbm", "logreg"])
def test_models_pass_balanced_through_unchanged(name):
    model = build_model(name, {"class_weight": "balanced"}, seed=0)
    assert _fitted_class_weight(name, model) == "balanced"

"""Registry mô hình: tên trong config (`model: <tên>`) → lớp mô hình."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from src.models.base import Model, ModelSkeleton
from src.models.baseline import DecisionTreeModel, LogisticRegressionModel
from src.models.lgbm import LightGBMModel
from src.models.mlp import MLPModel
from src.models.rf import RandomForestModel

REGISTRY: Mapping[str, type] = MappingProxyType(
    {
        "logreg": LogisticRegressionModel,
        "dtree": DecisionTreeModel,
        "rf": RandomForestModel,
        "lgbm": LightGBMModel,
        "mlp": MLPModel,
    }
)


def build_model(name: str, params: Mapping[str, Any], seed: int) -> Model:
    if name not in REGISTRY:
        raise KeyError(f"Không có mô hình '{name}'. Các mô hình hợp lệ: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](params, seed)


__all__ = ["REGISTRY", "Model", "ModelSkeleton", "build_model"]

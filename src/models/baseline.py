"""Baseline: logistic regression và cây quyết định độ sâu ≤ 3.

Lớp đa số không phải mô hình, mà là dòng tham chiếu do run_experiment() tự tính.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text

from src.models.base import ModelSkeleton

DTREE_MAX_DEPTH_LIMIT = 3
_TREE_RATE_COLUMNS = ("SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES")


def _transform_tree_rates(frame: pd.DataFrame) -> pd.DataFrame:
    """Đưa tốc độ byte về miền float32 bằng log1p trước khi sklearn ép kiểu."""
    transformed = {
        column: np.log1p(frame[column].astype(np.float64))
        for column in _TREE_RATE_COLUMNS
        if column in frame
    }
    return frame.assign(**transformed) if transformed else frame


class LogisticRegressionModel(ModelSkeleton):
    """Logistic regression đa lớp.

    Cần cài đặt:
    - Pipeline(StandardScaler → LogisticRegression), mọi bước chỉ fit trên X_train. Hai cột *_SECOND_BYTES
      đã bỏ ở prepare (D15); có log1p cho các cột đuôi dài còn lại không: TBD — cần duyệt (D15).
    - random_state = seed; siêu tham số từ configs/logreg.yaml.
    - save(): joblib.dump(pipeline, out_dir / "model.joblib").
    """

    backlog_item = "B05"


class DecisionTreeModel(ModelSkeleton):
    """Cây quyết định độ sâu ≤ 3 để kiểm tra luật chia và cột nghi rò rỉ."""

    backlog_item = "B03"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        depth = params.get("max_depth", DTREE_MAX_DEPTH_LIMIT)
        if type(depth) is not int or not 1 <= depth <= DTREE_MAX_DEPTH_LIMIT:
            raise ValueError(
                f"dtree: max_depth phải là số nguyên trong 1..{DTREE_MAX_DEPTH_LIMIT} (quyết định đã chốt)."
            )
        super().__init__(params, seed)
        tree_options = {**self.params, "max_depth": depth, "random_state": self.seed}
        self._pipeline = Pipeline([
            ("rate_transform", FunctionTransformer(_transform_tree_rates)),
            ("tree", DecisionTreeClassifier(**tree_options)),
        ])

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None:
        self._pipeline.fit(X_train, y_train)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict(X)

    def save(self, out_dir: Path) -> None:
        tree = self._pipeline.named_steps["tree"]
        rules = export_text(tree, feature_names=list(tree.feature_names_in_), decimals=6)
        rate_columns = [column for column in _TREE_RATE_COLUMNS if column in tree.feature_names_in_]
        if rate_columns:
            rules = f"Ngưỡng của {', '.join(rate_columns)} dùng thang log1p.\n\n{rules}"
        joblib.dump(self._pipeline, out_dir / "model.joblib")
        (out_dir / "tree_rules.txt").write_text(rules, encoding="utf-8")

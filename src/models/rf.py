"""Random Forest — đại diện bagging, đối chứng với LightGBM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.models.base import ModelSkeleton

_RESERVED_PARAMS = ("random_state", "n_jobs")


class RandomForestModel(ModelSkeleton):
    """Random Forest đa lớp (B06).

    - random_state lấy từ seed của giao thức, n_jobs = -1; hai tham số này không đặt trong config.
    - Các tham số khác trong configs/rf.yaml chuyển thẳng cho RandomForestClassifier.
    - Không chuẩn hóa (cây chỉ dùng thứ tự giá trị), không dùng X_val.
    - save(): joblib.dump(model, out_dir / "model.joblib", compress=3).
    """

    backlog_item = "B06"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        reserved = [name for name in _RESERVED_PARAMS if name in params]
        if reserved:
            raise ValueError(
                f"rf: {', '.join(reserved)} do code đặt (random_state = seed của giao thức, n_jobs = -1), "
                "không ghi trong config."
            )
        super().__init__(params, seed)
        self._forest = RandomForestClassifier(**self.params, random_state=self.seed, n_jobs=-1)

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None:
        self._forest.fit(X_train, y_train)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._forest.predict(X).astype(np.int64)

    def save(self, out_dir: Path) -> None:
        joblib.dump(self._forest, out_dir / "model.joblib", compress=3)

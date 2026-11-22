"""Giao diện chung của mọi mô hình và lớp khung cho mô hình chưa cài đặt.

Chống rò rỉ: tiền xử lý riêng của mô hình (chuẩn hóa, mã hóa, …) nằm trong fit() và chỉ
fit trên X_train. X_val chỉ dùng cho early stopping.

Mỗi seed nhận bản sao dữ liệu riêng nên mô hình được sửa tại chỗ. Ép kiểu cột số nguyên
trước khi tính toán để tránh tràn số.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol

import numpy as np
import pandas as pd


class Model(Protocol):
    """Giao diện mọi mô hình phải có để chạy qua run_experiment()."""

    @property
    def seed(self) -> int: ...

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Trả về nhãn số nguyên 0..K-1 theo thứ tự class_names."""
        ...

    def save(self, out_dir: Path) -> None:
        """Ghi trọng số vào out_dir (runs/<model>/<id>/seed_<s>/)."""
        ...


class ModelSkeleton:
    """Khung mô hình: chỉ giữ params và seed, chưa cài đặt fit/predict/save."""

    backlog_item = "TBD"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        self._params = MappingProxyType(dict(params))
        self._seed = int(seed)

    @property
    def params(self) -> dict[str, Any]:
        return dict(self._params)

    @property
    def seed(self) -> int:
        return self._seed

    def _not_implemented(self) -> NotImplementedError:
        return NotImplementedError(
            f"{type(self).__name__} chưa được cài đặt — xem docs/backlog.md (mục {self.backlog_item})."
        )

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None:
        raise self._not_implemented()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise self._not_implemented()

    def save(self, out_dir: Path) -> None:
        raise self._not_implemented()

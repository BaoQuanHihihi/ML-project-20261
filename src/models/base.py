"""Giao diện chung của mọi mô hình, và lớp khung cho mô hình chưa cài đặt.

Quy tắc chống rò rỉ (giao thức): mọi tiền xử lý riêng của mô hình (chuẩn hóa, mã hóa, …)
phải nằm BÊN TRONG fit() và chỉ được fit trên X_train. X_val chỉ dùng cho early stopping.

Mỗi seed nhận bản sao riêng của dữ liệu (run_experiment lo việc này), nên mô hình được phép
sửa X/y tại chỗ mà không ảnh hưởng seed khác. Cột số nguyên được lưu ở kiểu nhỏ nhất
(int8/16/32): ép kiểu trước khi tự làm phép tính trên cột để tránh tràn số.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol

import numpy as np
import pandas as pd


class Model(Protocol):
    """Mọi mô hình chạy qua run_experiment() phải có đủ các thành phần này."""

    @property
    def seed(self) -> int: ...

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Trả về nhãn số nguyên 0..K-1 theo thứ tự class_names."""
        ...

    def save(self, out_dir: Path) -> None:
        """Ghi trọng số vào out_dir (thư mục runs/<id>/seed_<s>/)."""
        ...


class ModelSkeleton:
    """Khung mô hình: giữ params và seed; fit/predict/save chưa cài đặt."""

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

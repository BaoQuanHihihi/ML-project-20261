"""Biến đổi đầu vào dùng chung cho LR (B05), MLP (B08) và lượt chạy lại ở B11.

D15 (TV1 duyệt): trước StandardScaler, áp log1p (float64) cho cả 33 cột. Đặt ở một chỗ để mọi mô hình
dùng đúng một phép biến đổi. Các hàm không học gì từ dữ liệu; StandardScaler (bước sau) mới fit trên train.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

ArrayLike = pd.DataFrame | np.ndarray


def to_finite_float64(X: ArrayLike) -> np.ndarray:
    """Chuyển đầu vào sang mảng float64 và từ chối mọi giá trị NaN hoặc vô cực."""
    arr = np.asarray(X, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Dữ liệu đầu vào chứa giá trị NaN hoặc vô cực (Inf/-Inf).")
    return arr


def log1p_nonnegative(X: ArrayLike) -> np.ndarray:
    """Ép float64 hữu hạn, kiểm tra không âm rồi áp dụng log1p."""
    arr = to_finite_float64(X)
    if not (arr >= 0).all():
        raise ValueError("Không thể áp dụng log1p cho giá trị âm.")
    return np.log1p(arr)


def _restore_frame(X: ArrayLike, arr: np.ndarray) -> ArrayLike:
    """Giữ lại tên cột và index của DataFrame để StandardScaler kiểm tra khớp tên/thứ tự cột."""
    if isinstance(X, pd.DataFrame):
        return pd.DataFrame(arr, columns=X.columns, index=X.index, copy=False)
    return arr


def frame_finite_float64(X: ArrayLike) -> ArrayLike:
    """Ép float64 hữu hạn và giữ nguyên metadata DataFrame nếu đầu vào là DataFrame."""
    return _restore_frame(X, to_finite_float64(X))


def frame_log1p_nonnegative(X: ArrayLike) -> ArrayLike:
    """Áp dụng log1p cho dữ liệu không âm và giữ nguyên metadata DataFrame nếu đầu vào là DataFrame."""
    return _restore_frame(X, log1p_nonnegative(X))


def input_transform(use_log1p: bool) -> Callable[[ArrayLike], ArrayLike]:
    """Phép biến đổi trước StandardScaler: log1p (mặc định theo D15) hoặc chỉ ép float64 (đối chứng)."""
    return frame_log1p_nonnegative if use_log1p else frame_finite_float64

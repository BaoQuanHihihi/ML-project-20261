"""Trọng số lớp dùng chung cho RF, LightGBM, LR (B09).

`class_weight` trong config nhận:
- không ghi: không trọng số (mô hình gốc B05–B07);
- `balanced`: chuyển thẳng cho thư viện, trọng số lớp c = n / (K · n_c);
- `balanced_sqrt`: căn bậc hai của `balanced`, dịu hơn. Với train của dự án, `balanced` cho `backdoor`
  (73 dòng) trọng số khoảng 850; `balanced_sqrt` còn khoảng 29. Tính từ y_train trong fit(), không
  dùng val.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

BALANCED_SQRT = "balanced_sqrt"


def balanced_sqrt_weights(y_train: np.ndarray) -> dict[int, float]:
    """{nhãn: sqrt(n / (K · n_nhãn))}, cùng công thức `balanced` của scikit-learn, lấy căn bậc hai."""
    labels = np.asarray(y_train)
    if labels.size == 0:
        raise ValueError("balanced_sqrt: y_train rỗng, không tính được trọng số lớp.")
    classes, counts = np.unique(labels, return_counts=True)
    balanced = labels.size / (classes.size * counts)
    return {int(label): float(weight) for label, weight in zip(classes, np.sqrt(balanced))}


def split_class_weight(params: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Tách `class_weight: balanced_sqrt` khỏi params (thư viện không hiểu giá trị này).

    Trả về (params cho thư viện, có dùng balanced_sqrt không); không sửa params gốc.
    """
    if params.get("class_weight") != BALANCED_SQRT:
        return dict(params), False
    return {name: value for name, value in params.items() if name != "class_weight"}, True

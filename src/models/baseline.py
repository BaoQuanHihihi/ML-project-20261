"""Baseline: logistic regression và cây quyết định độ sâu ≤ 3.

Lớp đa số KHÔNG phải mô hình — nó là dòng tham chiếu, được run_experiment() tự tính
(src/evaluate.py: majority_reference) và ghi vào metrics.json của mọi run.
"""

from __future__ import annotations

from typing import Any, Mapping

from src.models.base import ModelSkeleton

DTREE_MAX_DEPTH_LIMIT = 3


class LogisticRegressionModel(ModelSkeleton):
    """Logistic regression đa lớp.

    Cần cài đặt:
    - Pipeline(StandardScaler → LogisticRegression); scaler CHỈ fit trên X_train.
    - random_state = seed; siêu tham số lấy từ configs/logreg.yaml (params).
    - save(): joblib.dump(pipeline, out_dir / "model.joblib").
    """

    backlog_item = "B04"


class DecisionTreeModel(ModelSkeleton):
    """Cây quyết định độ sâu ≤ 3 — dùng làm PHÉP THỬ RÒ RỈ.

    Một cây nông chỉ có vài luật. Nếu nó đạt macro-F1 gần 1 thì nhiều khả năng có cột
    "quá dễ" (định danh máy/phiên) → xem luật của cây để tìm cột rò rỉ.

    Cần cài đặt:
    - DecisionTreeClassifier(max_depth ≤ 3, random_state = seed).
    - save(): joblib + luật dạng văn bản (sklearn.tree.export_text) để cả nhóm đọc được.
    """

    backlog_item = "B03"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        depth = params.get("max_depth")
        if depth is not None and not (isinstance(depth, int) and 1 <= depth <= DTREE_MAX_DEPTH_LIMIT):
            raise ValueError(
                f"dtree: max_depth phải là số nguyên trong 1..{DTREE_MAX_DEPTH_LIMIT} (quyết định đã chốt)."
            )
        super().__init__(params, seed)

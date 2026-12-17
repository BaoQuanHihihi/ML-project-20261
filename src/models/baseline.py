"""Baseline: logistic regression và cây quyết định độ sâu ≤ 3.

Lớp đa số không phải mô hình, mà là dòng tham chiếu do run_experiment() tự tính.
"""

from __future__ import annotations

from typing import Any, Mapping

from src.models.base import ModelSkeleton

DTREE_MAX_DEPTH_LIMIT = 3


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
    """Cây quyết định độ sâu ≤ 3, dùng làm phép thử rò rỉ.

    Nếu macro-F1 gần 1 thì nhiều khả năng có cột rò rỉ; đọc luật của cây để tìm cột đó.

    Cần cài đặt:
    - DecisionTreeClassifier(max_depth ≤ 3, random_state = seed).
    - save(): joblib + luật dạng văn bản (export_text) để cả nhóm đọc được.
    """

    backlog_item = "B03"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        depth = params.get("max_depth")
        if depth is not None and not (isinstance(depth, int) and 1 <= depth <= DTREE_MAX_DEPTH_LIMIT):
            raise ValueError(
                f"dtree: max_depth phải là số nguyên trong 1..{DTREE_MAX_DEPTH_LIMIT} (quyết định đã chốt)."
            )
        super().__init__(params, seed)

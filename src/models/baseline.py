"""Baseline: logistic regression và cây quyết định độ sâu ≤ 3.

Lớp đa số không phải mô hình, mà là dòng tham chiếu do run_experiment() tự tính.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.models.base import ModelSkeleton

DTREE_MAX_DEPTH_LIMIT = 3
TREE_RULES_FILE = "tree_rules.txt"
TREE_SUMMARY_FILE = "tree_summary.json"


def _to_finite_float64(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Chuyển đầu vào sang mảng float64 và từ chối mọi giá trị NaN hoặc vô cực."""
    arr = np.asarray(X, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("logreg: dữ liệu đầu vào chứa giá trị NaN hoặc vô cực (Inf/-Inf).")
    return arr


def _log1p_nonnegative(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Ép float64 hữu hạn, kiểm tra không âm rồi áp dụng log1p."""
    arr = _to_finite_float64(X)
    if not (arr >= 0).all():
        raise ValueError("logreg: không thể áp dụng log1p cho giá trị âm.")
    return np.log1p(arr)


def _restore_frame(X: pd.DataFrame | np.ndarray, arr: np.ndarray) -> pd.DataFrame | np.ndarray:
    """Giữ lại tên cột và index của DataFrame để StandardScaler kiểm tra khớp tên/thứ tự cột."""
    if isinstance(X, pd.DataFrame):
        return pd.DataFrame(arr, columns=X.columns, index=X.index, copy=False)
    return arr


def _frame_finite_float64(X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Ép float64 hữu hạn và giữ nguyên metadata DataFrame nếu đầu vào là DataFrame."""
    return _restore_frame(X, _to_finite_float64(X))


def _frame_log1p_nonnegative(X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Áp dụng log1p cho dữ liệu không âm và giữ nguyên metadata DataFrame nếu đầu vào là DataFrame."""
    return _restore_frame(X, _log1p_nonnegative(X))


class LogisticRegressionModel(ModelSkeleton):
    """Logistic regression đa lớp với pipeline tiền xử lý gắn trong fit().

    Pipeline: FunctionTransformer(log1p hoặc ép float64 hữu hạn) → StandardScaler → LogisticRegression.
    Mọi bước tiền xử lý chỉ fit trên X_train; X_val và y_val không được dùng.
    Tùy chọn ``log1p: bool = True`` bật mặc định và có thể tắt bằng ``log1p: false`` trong config
    để thử nghiệm trước khi chốt quyết định cho đặc trưng đuôi dài.
    ``random_state`` lấy từ seed của giao thức; các siêu tham số còn lại chuyển thẳng cho
    LogisticRegression. ``save()`` ghi pipeline bằng ``joblib.dump`` ra ``model.joblib``.
    """

    backlog_item = "B05"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        if "random_state" in params:
            raise ValueError("logreg: random_state lấy từ seed của giao thức, không đặt trong config.")
        sklearn_params = dict(params)
        use_log1p = sklearn_params.pop("log1p", True)
        if type(use_log1p) is not bool:
            raise ValueError("logreg: log1p phải là kiểu bool (true/false).")
        if "max_iter" in sklearn_params:
            max_iter = sklearn_params["max_iter"]
            if type(max_iter) is not int or max_iter < 1:
                raise ValueError("logreg: max_iter phải là số nguyên dương (>= 1).")
        super().__init__(params, seed)
        try:
            clf = LogisticRegression(**sklearn_params, random_state=self.seed)
        except TypeError as error:
            raise ValueError(f"logreg: tham số không hợp lệ cho LogisticRegression: {error}") from error
        # scikit-learn==1.9.1 chỉ kiểm tra tham số khi fit(), nên gọi sớm ở đây để báo lỗi ngay khi dựng mô hình;
        # vẫn cần kiểm tra max_iter ở trên vì _validate_params() chấp nhận max_iter=0 và max_iter=True.
        clf._validate_params()
        transform = _frame_log1p_nonnegative if use_log1p else _frame_finite_float64
        self._pipeline = Pipeline(
            [
                ("transform", FunctionTransformer(transform, validate=False)),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None:
        self._pipeline.fit(X_train, y_train)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict(X).astype(np.int64)

    def save(self, out_dir: Path) -> None:
        """Ghi toàn bộ pipeline (biến đổi, chuẩn hóa, phân lớp) vào model.joblib."""
        joblib.dump(self._pipeline, out_dir / "model.joblib")


class DecisionTreeModel(ModelSkeleton):
    """Cây quyết định độ sâu ≤ 3, dùng làm phép thử rò rỉ (B03).

    Nếu macro-F1 gần 1 thì nhiều khả năng có cột rò rỉ; đọc luật của cây để tìm cột đó.
    Mọi tham số trong config (trừ random_state) chuyển thẳng cho DecisionTreeClassifier,
    ví dụ class_weight: balanced. Không dùng X_val.
    """

    backlog_item = "B03"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        depth = params.get("max_depth", DTREE_MAX_DEPTH_LIMIT)
        if type(depth) is not int or not 1 <= depth <= DTREE_MAX_DEPTH_LIMIT:
            raise ValueError(
                f"dtree: max_depth phải là số nguyên trong 1..{DTREE_MAX_DEPTH_LIMIT} (quyết định đã chốt)."
            )
        if "random_state" in params:
            raise ValueError("dtree: random_state lấy từ seed của giao thức, không đặt trong config.")
        super().__init__(params, seed)
        self._tree = DecisionTreeClassifier(**{**self.params, "max_depth": depth, "random_state": self.seed})

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None:
        self._tree.fit(X_train, y_train)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._tree.predict(X).astype(np.int64)

    def save(self, out_dir: Path) -> None:
        """Ghi model.joblib, luật dạng văn bản (kèm số mẫu train mỗi lớp ở từng nút) và tóm tắt cây."""
        joblib.dump(self._tree, out_dir / "model.joblib")
        names = list(self._tree.feature_names_in_)
        rules = export_text(self._tree, feature_names=names, decimals=6, show_weights=True)
        header = f"Thứ tự lớp trong weights: nhãn số {list(map(int, self._tree.classes_))}\n\n"
        (out_dir / TREE_RULES_FILE).write_text(header + rules, encoding="utf-8")
        (out_dir / TREE_SUMMARY_FILE).write_text(
            json.dumps(tree_summary(self._tree), ensure_ascii=False, indent=2), encoding="utf-8"
        )


def tree_summary(tree: DecisionTreeClassifier) -> dict[str, Any]:
    """Cột được dùng (kèm ngưỡng, importance) và nhãn dự đoán ở các lá, để so sánh giữa các run."""
    structure = tree.tree_
    names = list(tree.feature_names_in_)
    splits = [
        {"node": node, "feature": names[structure.feature[node]], "threshold": float(structure.threshold[node])}
        for node in range(structure.node_count)
        if structure.children_left[node] != structure.children_right[node]
    ]
    leaves = [node for node in range(structure.node_count) if structure.children_left[node] == -1]
    importance = {
        names[i]: float(value) for i, value in enumerate(tree.feature_importances_) if value > 0
    }
    return {
        "depth": int(tree.get_depth()),
        "n_leaves": int(tree.get_n_leaves()),
        "splits": splits,
        "feature_importance": dict(sorted(importance.items(), key=lambda item: -item[1])),
        "leaf_predictions": sorted(
            {int(tree.classes_[int(np.argmax(structure.value[leaf][0]))]) for leaf in leaves}
        ),
    }

"""LightGBM — mô hình chính, cũng là nguồn TreeSHAP để chọn đặc trưng (B07, B10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.base import ModelSkeleton
from src.models.class_weight import balanced_sqrt_weights, split_class_weight

DEFAULT_EARLY_STOPPING_ROUNDS = 50
EARLY_STOPPING_METRIC = "macro_f1"
MODEL_FILE = "model.txt"
TRAINING_SUMMARY_FILE = "training_summary.json"
# Tham số do mô hình tự đặt, không được ghi trong config
_RESERVED = ("random_state", "objective", "metric", "num_class")


class LightGBMModel(ModelSkeleton):
    """LightGBM đa lớp, dừng sớm theo macro-F1 trên val.

    - Mọi tham số trong config (trừ `early_stopping_rounds` và các tham số trong _RESERVED) chuyển thẳng
      cho LGBMClassifier, ví dụ num_leaves, class_weight: balanced. Riêng `class_weight: balanced_sqrt`
      (B09) được tính từ y_train trong fit() (src.models.class_weight).
    - `n_estimators` là trần số vòng boosting; dừng sớm chọn số vòng thật (`best_iteration`).
    - Dừng sớm theo macro-F1 trên (X_val, y_val), cùng chỉ số với việc chọn mô hình và với MLP (D14).
      Val chỉ dùng để chọn số vòng, không dùng để fit cây. Tắt metric mặc định (multi_logloss) để
      dừng sớm chỉ nhìn macro-F1.
    - Sau fit(): `trial_info` ghi số vòng tốt nhất và việc có chạm trần n_estimators không; src.tune ghi
      trường này vào trials.jsonl. Chạm trần nghĩa là dừng sớm chưa kích hoạt, mô hình có thể chưa xong.
    - save(): model.txt (chỉ giữ tới vòng tốt nhất) và training_summary.json (số vòng, importance gain).
    - TreeSHAP là thí nghiệm riêng (B10), chỉ dùng train/val.
    """

    backlog_item = "B07"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        reserved = [name for name in _RESERVED if name in params]
        if reserved:
            raise ValueError(
                f"lgbm: {', '.join(reserved)} do mô hình tự đặt (random_state lấy từ seed), "
                "không ghi trong config."
            )
        rounds = params.get("early_stopping_rounds", DEFAULT_EARLY_STOPPING_ROUNDS)
        if type(rounds) is not int or rounds < 1:
            raise ValueError("lgbm: early_stopping_rounds phải là số nguyên dương.")
        super().__init__(params, seed)
        self._early_stopping_rounds = rounds
        lgbm_params, self._balanced_sqrt = split_class_weight(
            {name: value for name, value in self.params.items() if name != "early_stopping_rounds"}
        )
        self._classifier = lgb.LGBMClassifier(
            **{"verbose": -1, **lgbm_params},
            objective="multiclass",
            metric="None",
            random_state=self.seed,
        )
        self.trial_info: dict[str, Any] = {}

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None:
        if self._balanced_sqrt:
            self._classifier.set_params(class_weight=balanced_sqrt_weights(y_train))
        self._classifier.fit(
            X_train,
            y_train,
            eval_X=(X_val,),
            eval_y=(y_val,),
            eval_names=["val"],
            eval_metric=_macro_f1_eval,
            callbacks=[lgb.early_stopping(self._early_stopping_rounds, first_metric_only=True, verbose=False)],
        )
        best = int(self._classifier.best_iteration_ or self._classifier.n_estimators)
        cap = int(self._classifier.n_estimators)
        self.trial_info = {
            "best_iteration": best,
            "n_estimators": cap,
            # Dừng sớm cần thêm early_stopping_rounds vòng sau vòng tốt nhất, nên best + rounds > cap
            # nghĩa là đã hết trần trước khi kịp xác nhận điểm dừng.
            "hit_n_estimators": best + self._early_stopping_rounds > cap,
            "val_macro_f1_best_iteration": float(
                self._classifier.best_score_["val"][EARLY_STOPPING_METRIC]
            ),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # sklearn API của LightGBM tự dùng best_iteration_ khi đã dừng sớm
        return np.asarray(self._classifier.predict(X)).astype(np.int64)

    def save(self, out_dir: Path) -> None:
        booster = self._classifier.booster_
        booster.save_model(str(out_dir / MODEL_FILE), num_iteration=self.trial_info.get("best_iteration"))
        gain = booster.feature_importance(importance_type="gain", iteration=self.trial_info.get("best_iteration"))
        importance = {name: float(value) for name, value in zip(booster.feature_name(), gain) if value > 0}
        summary = {
            **self.trial_info,
            "early_stopping_rounds": self._early_stopping_rounds,
            "early_stopping_metric": EARLY_STOPPING_METRIC,
            "feature_importance_gain": dict(sorted(importance.items(), key=lambda item: -item[1])),
        }
        (out_dir / TRAINING_SUMMARY_FILE).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def macro_f1_from_labels(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1 trên đủ n_classes lớp (lớp không xuất hiện tính F1 = 0), giống src.evaluate.

    Tính bằng bincount cho nhanh vì được gọi ở mỗi vòng boosting.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_classes)[:n_classes]
    true_count = np.bincount(y_true, minlength=n_classes)[:n_classes]
    pred_count = np.bincount(y_pred, minlength=n_classes)[:n_classes]
    denominator = true_count + pred_count
    f1 = np.divide(2 * tp, denominator, out=np.zeros(n_classes, dtype=float), where=denominator > 0)
    return float(f1.mean())


def _macro_f1_eval(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
    """Hàm đánh giá cho LightGBM: y_pred là ma trận (n_dòng, n_lớp), nhãn đã mã hóa 0..n_lớp-1."""
    scores = np.asarray(y_pred)
    labels = scores.argmax(axis=1)
    return EARLY_STOPPING_METRIC, macro_f1_from_labels(y_true, labels, scores.shape[1]), True

"""Random Forest — đại diện họ bagging cây, đối chứng trực tiếp với boosting (LightGBM)."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class RandomForestModel(ModelSkeleton):
    """Random Forest đa lớp.

    Cần cài đặt:
    - RandomForestClassifier(random_state = seed, n_jobs = -1); siêu tham số từ configs/rf.yaml.
    - Không cần chuẩn hóa. Không dùng X_val khi fit (không có early stopping).
    - save(): joblib.dump(model, out_dir / "model.joblib", compress=3).
    """

    backlog_item = "B05"

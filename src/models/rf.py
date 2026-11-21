"""Random Forest — đại diện bagging, đối chứng với LightGBM."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class RandomForestModel(ModelSkeleton):
    """Random Forest đa lớp.

    Cần cài đặt:
    - RandomForestClassifier(random_state = seed, n_jobs = -1); siêu tham số từ configs/rf.yaml.
    - Không chuẩn hóa, không dùng X_val.
    - save(): joblib.dump(model, out_dir / "model.joblib", compress=3).
    """

    backlog_item = "B05"

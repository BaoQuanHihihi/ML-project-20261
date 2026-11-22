"""LightGBM — mô hình chính, cũng là nguồn TreeSHAP để chọn đặc trưng."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class LightGBMModel(ModelSkeleton):
    """LightGBM đa lớp.

    Cần cài đặt:
    - LGBMClassifier(objective="multiclass", random_state = seed); siêu tham số từ configs/lgbm.yaml.
    - Early stopping trên (X_val, y_val); val không dùng để fit.
    - save(): booster_.save_model(out_dir / "model.txt").
    - TreeSHAP là thí nghiệm riêng trong backlog, chỉ dùng train/val.
    """

    backlog_item = "B07"

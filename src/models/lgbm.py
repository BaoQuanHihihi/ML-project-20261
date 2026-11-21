"""LightGBM — mô hình chính; TreeSHAP trên mô hình này dùng để lựa chọn đặc trưng."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class LightGBMModel(ModelSkeleton):
    """LightGBM đa lớp.

    Cần cài đặt:
    - lightgbm.LGBMClassifier(objective="multiclass", random_state = seed); siêu tham số từ configs/lgbm.yaml.
    - Early stopping trên (X_val, y_val) — val chỉ dùng để dừng sớm, không dùng để fit.
    - save(): booster_.save_model(out_dir / "model.txt").
    - TreeSHAP (chọn đặc trưng) là thí nghiệm riêng trong backlog, chỉ dùng dữ liệu train/val.
    """

    backlog_item = "B06"

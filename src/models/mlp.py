"""MLP (PyTorch). Phạm vi quyết định ở Cổng 2."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class MLPModel(ModelSkeleton):
    """MLP đa lớp viết bằng PyTorch.

    Cần cài đặt:
    - StandardScaler chỉ fit trên X_train.
    - torch.manual_seed(seed); thiết bị: mps → cuda → cpu.
    - Loss cross-entropy (trọng số lớp theo kết quả B09).
    - Early stopping theo macro-F1 trên (X_val, y_val).
    - save(): torch.save(state_dict, out_dir / "model.pt") + joblib scaler (out_dir / "scaler.joblib").
    """

    backlog_item = "B08"

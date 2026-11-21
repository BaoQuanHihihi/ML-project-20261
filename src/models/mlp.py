"""MLP (PyTorch). Phạm vi deep learning được quyết định ở Cổng 2."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class MLPModel(ModelSkeleton):
    """Mạng nơ-ron truyền thẳng đa lớp viết bằng PyTorch.

    Cần cài đặt:
    - StandardScaler CHỈ fit trên X_train (không bao giờ fit trên val/test).
    - torch.manual_seed(seed); thiết bị: mps → cuda → cpu.
    - Loss cross-entropy (trọng số lớp: theo kết quả mục xử lý mất cân bằng trong backlog).
    - Early stopping theo macro-F1 trên (X_val, y_val).
    - save(): torch.save(state_dict, out_dir / "model.pt") + joblib scaler (out_dir / "scaler.joblib").
    """

    backlog_item = "B07"

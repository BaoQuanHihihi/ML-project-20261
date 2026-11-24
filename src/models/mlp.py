"""MLP (PyTorch). Phạm vi: MLP cơ bản (docs/decisions.md D14)."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class MLPModel(ModelSkeleton):
    """MLP đa lớp viết bằng PyTorch.

    Cần cài đặt:
    - Tiền xử lý chỉ fit trên X_train: log1p rồi cắt ở phân vị 99,9 cho hai cột *_SECOND_BYTES (D13),
      sau đó StandardScaler.
    - Không gian tìm kiếm và dừng sớm: docs/decisions.md D14.
    - torch.manual_seed(seed); thiết bị: mps → cuda → cpu.
    - Loss cross-entropy (trọng số lớp theo kết quả B09).
    - Early stopping theo macro-F1 trên (X_val, y_val).
    - save(): torch.save(state_dict, out_dir / "model.pt") + joblib scaler (out_dir / "scaler.joblib").
    """

    backlog_item = "B08"

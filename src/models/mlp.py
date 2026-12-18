"""MLP (PyTorch). Phạm vi: MLP cơ bản (docs/decisions.md D14)."""

from __future__ import annotations

from src.models.base import ModelSkeleton


class MLPModel(ModelSkeleton):
    """MLP đa lớp viết bằng PyTorch.

    Cần cài đặt:
    - Tiền xử lý chỉ fit trên X_train: StandardScaler. Hai cột *_SECOND_BYTES đã bỏ ở prepare (D15);
      có log1p cho các cột đuôi dài còn lại không: TBD — cần duyệt (D15).
    - Không gian tìm kiếm và dừng sớm: docs/decisions.md D14.
    - torch.manual_seed(seed); thiết bị: mps → cuda → cpu.
    - Loss cross-entropy (trọng số lớp theo kết quả B09).
    - Early stopping theo macro-F1 trên (X_val, y_val): params `max_epochs` và `patience` (configs/mlp.yaml).
    - Sau fit() đặt self.epochs_trained = số epoch đã chạy (int); src.tune cần để phát hiện chạm trần
      max_epochs.
    - save(): torch.save(state_dict, out_dir / "model.pt") + joblib scaler (out_dir / "scaler.joblib").
    """

    backlog_item = "B08"

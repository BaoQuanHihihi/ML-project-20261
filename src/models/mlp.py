"""MLP (PyTorch). Phạm vi: MLP cơ bản (docs/decisions.md D14)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch import nn

from src.models.base import ModelSkeleton
from src.models.preprocessing import input_transform

MODEL_FILE = "model.pt"
PREPROCESS_FILE = "scaler.joblib"
TRAINING_SUMMARY_FILE = "training_summary.json"
PREDICT_BATCH_SIZE = 65536

# Giá trị mặc định khi config không ghi; tên khớp search_space trong configs/mlp.yaml (D14)
DEFAULTS: Mapping[str, Any] = {
    "hidden_layers": 2,
    "hidden_width": 256,
    "dropout": 0.1,
    "learning_rate": 1.0e-3,
    "batch_size": 1024,
    "weight_decay": 0.0,
    "max_epochs": 50,
    "patience": 5,
    "log1p": True,
}


def _positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"mlp: {name} phải là số nguyên dương.")
    return value


def _number(name: str, value: Any, *, low: float, high: float | None = None, low_open: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"mlp: {name} phải là số.")
    value = float(value)
    too_low = value <= low if low_open else value < low
    if too_low or (high is not None and value >= high):
        bounds = f"{'(' if low_open else '['}{low}, {high if high is not None else '∞'})"
        raise ValueError(f"mlp: {name} phải nằm trong {bounds}.")
    return value


def select_device() -> torch.device:
    """Thứ tự ưu tiên: mps → cuda → cpu."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_network(n_features: int, n_classes: int, hidden_layers: int, hidden_width: int, dropout: float) -> nn.Module:
    """Mạng truyền thẳng: [Linear → ReLU → Dropout] × hidden_layers → Linear (logit từng lớp)."""
    layers: list[nn.Module] = []
    width_in = n_features
    for _ in range(hidden_layers):
        layers += [nn.Linear(width_in, hidden_width), nn.ReLU(), nn.Dropout(dropout)]
        width_in = hidden_width
    layers.append(nn.Linear(width_in, n_classes))
    return nn.Sequential(*layers)


class MLPModel(ModelSkeleton):
    """MLP đa lớp viết bằng PyTorch, đúng phạm vi MLP cơ bản của D14.

    - Tiền xử lý chỉ fit trên X_train: log1p (float64) cho cả 33 cột rồi StandardScaler (D15, dùng chung
      với LR qua src.models.preprocessing). `log1p: false` chỉ để chạy đối chứng.
    - Kiến trúc: hidden_layers lớp ẩn rộng hidden_width, ReLU, dropout. Loss cross-entropy không trọng số
      lớp (B09 cho thấy trọng số lớp không có lợi trên mô hình cây, D14, D17). Adam, learning rate cố định, weight_decay.
    - Dừng sớm theo macro-F1 trên (X_val, y_val): dừng khi `patience` epoch liền không tăng, tối đa
      `max_epochs`; giữ trọng số của epoch tốt nhất. Val chỉ dùng để chọn epoch, không dùng để fit.
    - Sau fit(): `epochs_trained` (số epoch đã chạy, src.tune dùng để phát hiện chạm trần max_epochs) và
      `trial_info` (epoch tốt nhất).
    - Tái lập: torch.manual_seed(seed) cho khởi tạo và dropout, generator riêng theo seed cho thứ tự batch.
    - save(): model.pt (state_dict), scaler.joblib (log1p + StandardScaler), training_summary.json.
    """

    backlog_item = "B08"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        unknown = sorted(set(params) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"mlp: tham số không hợp lệ: {', '.join(unknown)} (hợp lệ: {', '.join(DEFAULTS)}).")
        super().__init__(params, seed)
        p = {**DEFAULTS, **params}
        self._hidden_layers = _positive_int("hidden_layers", p["hidden_layers"])
        self._hidden_width = _positive_int("hidden_width", p["hidden_width"])
        self._dropout = _number("dropout", p["dropout"], low=0.0, high=1.0)
        self._learning_rate = _number("learning_rate", p["learning_rate"], low=0.0, low_open=True)
        self._batch_size = _positive_int("batch_size", p["batch_size"])
        self._weight_decay = _number("weight_decay", p["weight_decay"], low=0.0)
        self._max_epochs = _positive_int("max_epochs", p["max_epochs"])
        self._patience = _positive_int("patience", p["patience"])
        if type(p["log1p"]) is not bool:
            raise ValueError("mlp: log1p phải là kiểu bool (true/false).")
        self._log1p = p["log1p"]
        self._preprocess = Pipeline(
            [("transform", FunctionTransformer(input_transform(self._log1p), validate=False)), ("scaler", StandardScaler())]
        )
        self._device = select_device()
        self._network: nn.Module | None = None
        self._n_classes: int | None = None
        self._history: list[dict[str, float]] = []
        self.epochs_trained: int | None = None
        self.trial_info: dict[str, Any] = {}

    # ------------------------------------------------------------------

    def _to_tensor(self, X: pd.DataFrame, *, fit: bool) -> torch.Tensor:
        arr = self._preprocess.fit_transform(X) if fit else self._preprocess.transform(X)
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self._device)

    def _predict_tensor(self, X: torch.Tensor) -> np.ndarray:
        assert self._network is not None
        self._network.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(X), PREDICT_BATCH_SIZE):
                out.append(self._network(X[start : start + PREDICT_BATCH_SIZE]).argmax(dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.int64)

    def fit(
        self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray
    ) -> None:
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        X_tr = self._to_tensor(X_train, fit=True)
        X_va = self._to_tensor(X_val, fit=False)
        y_tr = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=self._device)
        y_va = np.asarray(y_val, dtype=np.int64)
        self._n_classes = int(max(y_tr.max().item(), y_va.max())) + 1
        labels = np.arange(self._n_classes)

        network = build_network(
            X_tr.shape[1], self._n_classes, self._hidden_layers, self._hidden_width, self._dropout
        ).to(self._device)
        self._network = network
        optimizer = torch.optim.Adam(network.parameters(), lr=self._learning_rate, weight_decay=self._weight_decay)
        loss_fn = nn.CrossEntropyLoss()

        best_f1, best_epoch, best_state = -1.0, 0, None
        self._history = []
        epochs_without_gain = 0
        n = len(X_tr)
        for epoch in range(1, self._max_epochs + 1):
            network.train()
            order = torch.randperm(n, generator=generator).to(self._device)
            total_loss = 0.0
            for start in range(0, n, self._batch_size):
                idx = order[start : start + self._batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(network(X_tr[idx]), y_tr[idx])
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(idx)
            val_f1 = float(f1_score(y_va, self._predict_tensor(X_va), labels=labels, average="macro", zero_division=0))
            self._history.append({"epoch": epoch, "train_loss": total_loss / n, "val_macro_f1": val_f1})
            if val_f1 > best_f1:
                best_f1, best_epoch, epochs_without_gain = val_f1, epoch, 0
                best_state = copy.deepcopy(network.state_dict())
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= self._patience:
                    break

        assert best_state is not None
        network.load_state_dict(best_state)
        self.epochs_trained = len(self._history)
        self.trial_info = {"best_epoch": best_epoch, "val_macro_f1_best_epoch": best_f1}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._network is None:
            raise RuntimeError("mlp: gọi fit() trước predict().")
        return self._predict_tensor(self._to_tensor(X, fit=False))

    def save(self, out_dir: Path) -> None:
        if self._network is None:
            raise RuntimeError("mlp: gọi fit() trước save().")
        torch.save(self._network.state_dict(), out_dir / MODEL_FILE)
        joblib.dump(self._preprocess, out_dir / PREPROCESS_FILE)
        summary = {
            "architecture": {
                "n_features": int(self._preprocess.named_steps["scaler"].n_features_in_),
                "n_classes": self._n_classes,
                "hidden_layers": self._hidden_layers,
                "hidden_width": self._hidden_width,
                "dropout": self._dropout,
            },
            "log1p": self._log1p,
            "device": str(self._device),
            "epochs_trained": self.epochs_trained,
            "max_epochs": self._max_epochs,
            "patience": self._patience,
            **self.trial_info,
            "history": self._history,
        }
        (out_dir / TRAINING_SUMMARY_FILE).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

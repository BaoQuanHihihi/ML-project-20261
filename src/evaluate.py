"""Thước đo chung cho mọi mô hình (phần "thước đo" của giao thức đánh giá).

- Thước đo chính: macro-F1.
- Kèm theo: recall từng lớp, confusion matrix, thời gian train/infer (giây, đồng hồ thực).
- Báo cáo: trung bình ± độ lệch chuẩn mẫu (ddof=1) qua các seed.
- Dòng tham chiếu: lớp đa số (dự đoán mọi mẫu là lớp nhiều nhất của tập train) — không phải mô hình.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix, f1_score, recall_score

CONFUSION_CSV = "confusion_matrix.csv"
CONFUSION_PNG = "confusion_matrix.png"
_TIME_KEYS = ("train_seconds", "infer_seconds")


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    *,
    train_seconds: float,
    infer_seconds: float,
) -> dict[str, Any]:
    """Tính thước đo theo giao thức. Nhãn là số nguyên 0..K-1 theo thứ tự class_names."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    _validate_labels(y_true, y_pred, len(class_names))
    labels = np.arange(len(class_names))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall": {name: float(value) for name, value in zip(class_names, recalls)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "train_seconds": float(train_seconds),
        "infer_seconds": float(infer_seconds),
        "n_eval": int(len(y_true)),
    }


def _validate_labels(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true và y_pred khác độ dài ({len(y_true)} ≠ {len(y_pred)}).")
    if len(y_true) == 0:
        raise ValueError("Không đánh giá được trên tập rỗng.")
    for name, values in (("y_true", y_true), ("y_pred", y_pred)):
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} phải là mảng 1 chiều các nhãn số nguyên (đang là {values.dtype}).")
        if values.min() < 0 or values.max() >= n_classes:
            raise ValueError(f"{name} có nhãn nằm ngoài khoảng 0..{n_classes - 1}.")


def majority_reference(
    y_train: np.ndarray, y_eval: np.ndarray, class_names: Sequence[str]
) -> dict[str, Any]:
    """Dòng tham chiếu lớp đa số: mức sàn mà mọi mô hình phải vượt qua."""
    majority = int(np.bincount(np.asarray(y_train), minlength=len(class_names)).argmax())
    result = evaluate(
        y_eval,
        np.full(len(y_eval), majority),
        class_names,
        train_seconds=0.0,
        infer_seconds=0.0,
    )
    without_times = {k: v for k, v in result.items() if k not in _TIME_KEYS}
    return {**without_times, "majority_class": class_names[majority]}


def _mean_std(values: Sequence[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=float)
    std = float(np.std(array, ddof=1)) if len(array) > 1 else None
    return {"mean": float(array.mean()), "std": std}


def aggregate_seeds(per_seed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Gộp kết quả nhiều seed thành trung bình ± độ lệch chuẩn mẫu (std = None nếu chỉ 1 seed)."""
    if not per_seed:
        raise ValueError("Cần ít nhất một kết quả seed để tổng hợp.")
    class_names = list(per_seed[0]["recall"])
    return {
        "n_seeds": len(per_seed),
        "macro_f1": _mean_std([r["macro_f1"] for r in per_seed]),
        "recall": {name: _mean_std([r["recall"][name] for r in per_seed]) for name in class_names},
        **{key: _mean_std([r[key] for r in per_seed]) for key in _TIME_KEYS},
    }


def sum_confusion_matrices(per_seed: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """Confusion matrix cộng dồn qua các seed."""
    return np.sum([np.asarray(r["confusion_matrix"]) for r in per_seed], axis=0).tolist()


def save_confusion_matrix(
    matrix: Sequence[Sequence[int]], class_names: Sequence[str], out_dir: Path, *, title: str
) -> None:
    """Ghi confusion matrix ra CSV (số đếm) và PNG (màu = tỷ lệ theo hàng, tức recall; chữ = số đếm)."""
    counts = np.asarray(matrix)
    names = list(class_names)
    pd.DataFrame(counts, index=names, columns=names).to_csv(out_dir / CONFUSION_CSV)

    row_totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, row_totals, out=np.zeros(counts.shape, dtype=float), where=row_totals > 0)
    size = max(4.0, 0.7 * len(names) + 2)
    figure = Figure(figsize=(size, size))
    axes = figure.add_subplot()
    image = axes.imshow(shares, cmap="Blues", vmin=0.0, vmax=1.0)
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="Tỷ lệ theo hàng (recall)")
    axes.set_xticks(range(len(names)), labels=names, rotation=45, ha="right")
    axes.set_yticks(range(len(names)), labels=names)
    axes.set_xlabel("Dự đoán")
    axes.set_ylabel("Thực tế")
    axes.set_title(title)
    for row in range(len(names)):
        for col in range(len(names)):
            color = "white" if shares[row, col] > 0.5 else "black"
            axes.text(col, row, f"{counts[row, col]:,}", ha="center", va="center", fontsize=7, color=color)
    figure.tight_layout()
    figure.savefig(out_dir / CONFUSION_PNG, dpi=150)

"""Phần dùng chung của B17, B18: mỗi mô hình chạy trong một tiến trình riêng, chỉ dùng train và val.

Trên macOS, torch, scikit-learn và LightGBM nạp nhiều bản OpenMP nên MLP có thể segfault (docs/risks.md).
Tiến trình của MLP vì vậy chạy với OMP_NUM_THREADS=1; RF và LightGBM giữ số luồng như các run cũ.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Protocol as TypingProtocol, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.cross_validate import score
from src.data import Split, load_split
from src.experiment import (
    ExperimentConfig,
    ExperimentConfigError,
    _require_committed_config,
    load_experiment_config,
    require_clean_commit,
    resolve_config_argument,
)
from src.protocol import PROJECT_ROOT, Protocol

MODEL_NAMES = ("rf", "lgbm", "mlp")
MODEL_LABELS: Mapping[str, str] = {"rf": "Random Forest", "lgbm": "LightGBM", "mlp": "MLP"}
RESULTS_FILE = "results.json"
SINGLE_THREAD_MODELS = ("mlp",)
MODEL_STYLES: Mapping[str, tuple[str, str]] = {  # màu và ký hiệu cố định theo mô hình
    "rf": ("#257de0", "o"),
    "lgbm": ("#f47230", "s"),
    "mlp": ("#00b894", "^"),
}


class WorkerError(RuntimeError):
    """Tiến trình con của một mô hình bị lỗi hoặc chạy sai commit."""


class Launcher(TypingProtocol):
    def __call__(
        self, module: str, model: str, root: Path, out_dir: Path, commit: str, extra: Sequence[str] = ()
    ) -> None: ...


# ---------------------------------------------------------------------------
# Tiến trình con
# ---------------------------------------------------------------------------


def worker_env(model: str) -> dict[str, str]:
    env = dict(os.environ)
    return {**env, "OMP_NUM_THREADS": "1"} if model in SINGLE_THREAD_MODELS else env


def launch_worker(
    module: str, model: str, root: Path, out_dir: Path, commit: str, extra: Sequence[str] = ()
) -> None:
    """Chạy `python -m <module> --worker <model>` và chờ xong; báo lỗi nếu tiến trình hỏng."""
    command = [sys.executable, "-m", module, "--worker", model, "--root", str(root)]
    command += ["--out", str(out_dir), "--commit", commit, *extra]
    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=worker_env(model), check=False)
    if completed.returncode != 0:
        raise WorkerError(f"Tiến trình của {model} dừng với mã {completed.returncode}; xem thông báo ở trên.")


def require_same_commit(root: Path, commit: str) -> None:
    """Code không được đổi giữa lúc tiến trình cha bắt đầu và lúc tiến trình con chạy."""
    current = require_clean_commit(root)
    if current != commit:
        raise WorkerError(f"Tiến trình con chạy ở commit {current[:7]}, khác commit {commit[:7]} của run.")


def write_results(out_dir: Path, model: str, rows: Sequence[Mapping[str, Any]]) -> None:
    model_dir = out_dir / model
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / RESULTS_FILE).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def read_results(out_dir: Path, model: str) -> list[dict[str, Any]]:
    return json.loads((out_dir / model / RESULTS_FILE).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Dữ liệu, config, chấm điểm
# ---------------------------------------------------------------------------


def load_train_val(protocol: Protocol) -> Split:
    """Chỉ train và val. Test đã mở (Cổng 3) nên phải chặn ở đây, không dựa vào khóa của giao thức."""
    split = load_split(protocol, include_test=False)
    if split.X_test is not None or split.y_test is not None:
        raise RuntimeError("load_split trả về dữ liệu test; thí nghiệm này chỉ được dùng train và val.")
    return split


def load_model_config(root: Path, model: str) -> ExperimentConfig:
    """Config chính của mô hình trong configs/: đã commit và dùng mọi đặc trưng."""
    config = load_experiment_config(resolve_config_argument(model, root))
    _require_committed_config(root, config.path)
    if config.model != model or config.features is not None:
        raise ExperimentConfigError(f"{config.path} phải có model: {model} và features: all.")
    return config


def f1_scores(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict[str, float]:
    """macro_f1 và f1_<lớp>, tính bằng thước đo chung của src.evaluate."""
    result = score(y_true, y_pred, class_names, train_seconds=0.0, infer_seconds=0.0)
    return {"macro_f1": result["macro_f1"], **{f"f1_{name}": value for name, value in result["f1"].items()}}


def mean_std_table(table: pd.DataFrame, keys: Sequence[str], values: Sequence[str]) -> pd.DataFrame:
    """Trung bình và std (ddof=1) qua các seed, cột <tên>_mean và <tên>_std."""
    grouped = table.groupby(list(keys), sort=False)[list(values)].agg(["mean", "std"])
    grouped.columns = [f"{name}_{stat}" for name, stat in grouped.columns]
    return grouped.reset_index()


# ---------------------------------------------------------------------------
# Hình
# ---------------------------------------------------------------------------


def save_line_figure(
    summary: pd.DataFrame,
    x: str,
    panels: Mapping[str, str],
    out_path: Path,
    *,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    """Mỗi ô một đại lượng (tên cột → tiêu đề ô), mỗi mô hình một đường trung bình ± std qua các seed."""
    figure = Figure(figsize=(6.4 * len(panels), 4.6))
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    ticks = sorted(summary[x].unique())
    for axis, (column, panel_title) in zip(axes, panels.items()):
        for model in MODEL_NAMES:
            rows = summary[summary["model"] == model].sort_values(x)
            color, marker = MODEL_STYLES[model]
            axis.errorbar(
                rows[x] * 100,
                rows[f"{column}_mean"],
                yerr=rows[f"{column}_std"],
                color=color,
                marker=marker,
                markersize=8,
                linewidth=2,
                capsize=4,
                label=MODEL_LABELS[model],
            )
        axis.set_xticks([tick * 100 for tick in ticks], labels=[f"{tick * 100:g}%" for tick in ticks])
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.set_title(panel_title, fontsize=11)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    figure.suptitle(title, fontsize=12)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)

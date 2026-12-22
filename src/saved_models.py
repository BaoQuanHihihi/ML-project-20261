"""Nạp mô hình 33 cột đã lưu ở B15 (commit e9da166) và điểm val của chúng, cho B17 và B18.

Các run này chấm trên test, nên metrics.json và confusion_matrix.csv của chúng chứa điểm test: module này
không mở hai file đó. Mô hình chỉ học từ train; điểm val lấy từ training_summary.json (dừng sớm).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from src.analysis_run import CHECKSUM_KEYS, SourceRunError, require_val_run
from src.experiment import load_experiment_config
from src.models.mlp import MODEL_FILE as MLP_MODEL_FILE
from src.models.mlp import PREPROCESS_FILE, TRAINING_SUMMARY_FILE, MLPModel, build_network
from src.protocol import Protocol

SOURCE_COMMIT = "e9da166"
N_FEATURES = 33
# Không dùng 20261222-1101_mlp_e9da166: lượt bị segfault, không có mô hình nào
SOURCE_RUNS: Mapping[str, str] = {
    "rf": "rf/20261222-1052_rf_e9da166",
    "lgbm": "lgbm/20261222-1054_lgbm_e9da166",
    "mlp": "mlp/20261222-1104_mlp_e9da166",
}
_VAL_SCORE_KEYS = {"lgbm": "val_macro_f1_best_iteration", "mlp": "val_macro_f1_best_epoch"}

Predictor = Callable[[pd.DataFrame], np.ndarray]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SourceRunError(f"Không tìm thấy {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def require_source_run(root: Path, model: str, protocol: Protocol) -> tuple[Path, dict[str, Any]]:
    """Thư mục và meta.json của run đã lưu mô hình; từ chối run hỏng, sai mô hình hoặc sai dữ liệu."""
    run_dir = root / "runs" / SOURCE_RUNS[model]
    meta = _read_json(run_dir / "meta.json")
    data = meta.get("data") or {}
    problems = [
        message
        for wrong, message in (
            (meta.get("status") != "completed", f"status={meta.get('status')!r}"),
            (meta.get("model") != model, f"model={meta.get('model')!r}"),
            (not str(meta.get("commit")).startswith(SOURCE_COMMIT), f"commit={meta.get('commit')!r}"),
            (len(meta.get("features") or []) != N_FEATURES, "sai số đặc trưng"),
            (any(data.get(k) != protocol.get(f"processed.{k}") for k in CHECKSUM_KEYS), "lệch checksum dữ liệu"),
        )
        if wrong
    ]
    if problems:
        raise SourceRunError(f"Không dùng được run {run_dir.name}: {'; '.join(problems)}.")
    return run_dir, meta


def early_stopping_val_scores(root: Path, model: str, protocol: Protocol) -> dict[int, float]:
    """Macro-F1 val của từng seed, ghi lúc dừng sớm (chỉ LightGBM và MLP)."""
    run_dir, meta = require_source_run(root, model, protocol)
    return {
        seed: float(_read_json(run_dir / f"seed_{seed}" / TRAINING_SUMMARY_FILE)[_VAL_SCORE_KEYS[model]])
        for seed in meta["seeds"]
    }


def old_val_scores(run_dir: Path, protocol: Protocol) -> dict[int, float]:
    """Macro-F1 val từng seed của một run chấm trên val."""
    require_val_run(run_dir, protocol)
    per_seed = _read_json(run_dir / "metrics.json")["per_seed"]
    return {int(seed): float(result["macro_f1"]) for seed, result in per_seed.items()}


def load_predictor(root: Path, model: str, seed: int, protocol: Protocol) -> Predictor:
    """Hàm dự đoán của mô hình đã lưu, cho ra đúng nhãn như lúc vừa train."""
    run_dir, _ = require_source_run(root, model, protocol)
    seed_dir = run_dir / f"seed_{seed}"
    if model == "rf":
        forest = joblib.load(seed_dir / "model.joblib")
        return lambda X: forest.predict(X).astype(np.int64)
    if model == "lgbm":
        booster = lgb.Booster(model_file=str(seed_dir / "model.txt"))
        return lambda X: np.asarray(booster.predict(X)).argmax(axis=1).astype(np.int64)
    return _load_mlp(run_dir, seed_dir, seed).predict


def _load_mlp(run_dir: Path, seed_dir: Path, seed: int) -> MLPModel:
    """Dựng lại MLPModel đã fit từ các file save() ghi ra, để dùng đúng predict() của nó."""
    shape = _read_json(seed_dir / TRAINING_SUMMARY_FILE)["architecture"]
    network = build_network(
        shape["n_features"], shape["n_classes"], shape["hidden_layers"], shape["hidden_width"], shape["dropout"]
    )
    network.load_state_dict(torch.load(seed_dir / MLP_MODEL_FILE, map_location="cpu"))
    model = MLPModel(load_experiment_config(run_dir / "config.yaml").params, seed)
    model._preprocess = joblib.load(seed_dir / PREPROCESS_FILE)
    model._network = network.to(model._device)
    return model

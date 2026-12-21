"""Xếp hạng đặc trưng bằng TreeSHAP trên LightGBM và đánh giá đường cong top-k (B10).

    python -m src.shap_select [--config lgbm] [--lgbm-run RUN_DIR] [--k-values 3,5,...] [--max-per-class 5000]

Quy tắc chống rò rỉ (D13):
- Luôn gọi `load_split(..., include_test=False)` — không bao giờ mở tập test kể cả khi `test_set_open: true`.
- TreeSHAP chỉ được tính trên mẫu cân bằng lấy từ `X_train` (giới hạn `max_per_class` dòng/lớp lớn,
  giữ 100% lớp hiếm).
- Đường cong top-k đánh giá macro-F1 trên `val` theo đúng thứ tự hạng TreeSHAP giảm dần.

Kết quả ghi vào `runs/shap/<thời gian>_shap_<commit>/`:
    meta.json, config.yaml, shap_ranking.csv, shap_summary.json, shap_bar.png,
    k_curve.jsonl, k_curve.json, k_curve.csv, macro_f1_vs_k.png
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from src.data import Split, load_split
from src.evaluate import aggregate_seeds, evaluate, majority_reference
from src.experiment import (
    RUNS_DIR_NAME,
    DirtyWorktreeError,
    ExperimentConfig,
    ExperimentConfigError,
    _isolated,
    _now,
    _require_committed_config,
    _seeds,
    _write_json,
    installed_packages,
    load_experiment_config,
    machine_info,
    make_run_dir,
    require_clean_commit,
    resolve_config_argument,
)
from src.models.lgbm import MODEL_FILE, LightGBMModel
from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, load_protocol, use_utf8_console

DEFAULT_CONFIG_NAME = "lgbm"
DEFAULT_MAX_PER_CLASS = 5000
DEFAULT_SAMPLE_SEED = 42
DEFAULT_K_VALUES = (3, 5, 8, 10, 12, 15, 18, 20, 25, 33)
FINGERPRINT_COLUMNS = ("MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT")
TCP_FLAG_COLUMNS = ("TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS")

SHAP_DIR_NAME = "shap"
EVALUATED_ON = "val"
_PROCESSED_KEYS = ("dataset_file", "dataset_sha256", "split_file", "split_sha256")
_ADDITIVITY_RTOL = 1e-4
_ADDITIVITY_ATOL = 1e-4


def _mean_std(values: Sequence[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=float)
    std = float(np.std(array, ddof=1)) if len(array) > 1 else None
    return {"mean": float(array.mean()), "std": std}


# ---------------------------------------------------------------------------
# Lấy mẫu cân bằng trên train & chuẩn hóa mốc k
# ---------------------------------------------------------------------------


def sample_balanced_train(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    max_per_class: int = DEFAULT_MAX_PER_CLASS,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> tuple[pd.DataFrame, np.ndarray, dict[int, int]]:
    """Lấy mẫu cân bằng từ X_train: lớp lớn chặn ở max_per_class, lớp hiếm giữ nguyên 100%."""
    if type(max_per_class) is not int or max_per_class < 1:
        raise ValueError("max_per_class phải là số nguyên dương.")
    if type(seed) is not int or seed < 0:
        raise ValueError("sample_seed phải là số nguyên không âm.")
    y_arr = np.asarray(y_train)
    if len(X_train) == 0 or len(X_train) != len(y_arr):
        raise ValueError(
            f"X_train và y_train phải khác rỗng và cùng số dòng ({len(X_train)} ≠ {len(y_arr)})."
        )
    if y_arr.ndim != 1 or not np.issubdtype(y_arr.dtype, np.integer):
        raise ValueError("y_train phải là mảng 1 chiều chứa nhãn số nguyên.")

    rng = np.random.default_rng(seed)
    selected_parts: list[np.ndarray] = []
    counts: dict[int, int] = {}
    for cls in np.unique(y_arr):
        indices = np.flatnonzero(y_arr == cls)
        if len(indices) > max_per_class:
            chosen = np.sort(rng.choice(indices, size=max_per_class, replace=False))
        else:
            chosen = indices
        counts[int(cls)] = int(len(chosen))
        selected_parts.append(chosen)

    selected = np.sort(np.concatenate(selected_parts))
    return X_train.iloc[selected].reset_index(drop=True), y_arr[selected].copy(), counts


def default_k_values(n_features: int) -> tuple[int, ...]:
    """Danh sách mốc k mặc định ứng với n_features (luôn tăng dần và kết thúc bằng n_features)."""
    if type(n_features) is not int or n_features < 1:
        raise ValueError("n_features phải là số nguyên dương.")
    values = [k for k in DEFAULT_K_VALUES if k < n_features]
    values.append(n_features)
    return tuple(values)


def validate_k_values(k_values: Sequence[int], n_features: int) -> tuple[int, ...]:
    """Kiểm tra và sắp tăng dần danh sách mốc k (1 ≤ k ≤ n_features, không trùng, không bool)."""
    if type(n_features) is not int or n_features < 1:
        raise ValueError("n_features phải là số nguyên dương.")
    items = list(k_values)
    if not items:
        raise ValueError("Danh sách k_values không được rỗng.")
    for value in items:
        if type(value) is not int:
            raise ValueError(f"Mỗi giá trị k phải là số nguyên (nhận được {value!r}).")
        if value < 1 or value > n_features:
            raise ValueError(f"Giá trị k={value} nằm ngoài khoảng hợp lệ 1..{n_features}.")
    if len(set(items)) != len(items):
        raise ValueError("Danh sách k_values có giá trị bị trùng.")
    return tuple(sorted(items))


# ---------------------------------------------------------------------------
# Nạp booster LightGBM từ run có sẵn
# ---------------------------------------------------------------------------


def load_lgbm_boosters(
    run_dir: Path,
    *,
    protocol: Protocol,
    config: ExperimentConfig,
    seeds: Sequence[int],
    feature_names: Sequence[str],
) -> list[lgb.Booster]:
    """Kiểm tra tính nhất quán của run LightGBM có sẵn và nạp đủ booster cho mọi seed."""
    resolved = Path(run_dir)
    if not resolved.is_dir():
        raise FileNotFoundError(f"Thư mục run LightGBM không tồn tại: {resolved}")

    meta_path = resolved / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Không tìm thấy meta.json trong run: {resolved}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"meta.json trong {resolved} không phải JSON hợp lệ: {error}") from error
    if not isinstance(meta, Mapping):
        raise ValueError(f"meta.json trong {resolved} phải là một đối tượng JSON.")

    if meta.get("status") != "completed":
        raise ValueError(f"Run {resolved.name} chưa hoàn tất (status={meta.get('status')!r}).")
    if meta.get("model") != "lgbm":
        raise ValueError(f"Run {resolved.name} không phải mô hình lgbm (model={meta.get('model')!r}).")

    meta_data = meta.get("data") if isinstance(meta.get("data"), Mapping) else {}
    for key in ("dataset_sha256", "split_sha256"):
        expected = protocol.get(f"processed.{key}")
        actual = meta_data.get(key)
        if actual != expected:
            raise ValueError(
                f"Run {resolved.name} lệch checksum dữ liệu ({key}): "
                f"run={actual!r}, giao thức={expected!r}."
            )

    expected_seeds = list(seeds)
    if meta.get("seeds") != expected_seeds:
        raise ValueError(
            f"Run {resolved.name} lệch danh sách seeds: "
            f"run={meta.get('seeds')!r}, giao thức={expected_seeds!r}."
        )

    expected_features = list(feature_names)
    if meta.get("features") != expected_features:
        raise ValueError(
            f"Run {resolved.name} lệch danh sách đặc trưng so với cấu hình/dữ liệu hiện tại."
        )

    run_config_path = resolved / "config.yaml"
    if not run_config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy config.yaml trong run: {resolved}")
    run_config = load_experiment_config(run_config_path)
    if dict(run_config.params) != dict(config.params):
        raise ValueError(
            f"Run {resolved.name} lệch tham số (params) trong config.yaml so với cấu hình đang chạy."
        )

    boosters: list[lgb.Booster] = []
    for seed in expected_seeds:
        model_path = resolved / f"seed_{seed}" / MODEL_FILE
        if not model_path.exists():
            raise FileNotFoundError(f"Thiếu file mô hình {model_path} trong run {resolved.name}.")
        try:
            booster = lgb.Booster(model_file=str(model_path))
        except Exception as error:
            raise ValueError(f"Không nạp được booster LightGBM từ {model_path}: {error}") from error
        if list(booster.feature_name()) != expected_features:
            raise ValueError(
                f"Booster trong {model_path} có tên/thứ tự đặc trưng không khớp với dữ liệu hiện tại."
            )
        boosters.append(booster)
    return boosters


# ---------------------------------------------------------------------------
# Tính và tổng hợp TreeSHAP
# ---------------------------------------------------------------------------


def normalize_shap_values(
    raw: Any, *, n_samples: int, n_features: int, n_classes: int
) -> np.ndarray:
    """Chuẩn hóa đầu ra TreeExplainer về mảng float64 kích thước (n_samples, n_features, n_classes)."""
    expected = (n_samples, n_features, n_classes)
    if isinstance(raw, (list, tuple)):
        if len(raw) != n_classes:
            raise ValueError(
                f"Danh sách SHAP phải có đúng {n_classes} lớp (nhận được {len(raw)})."
            )
        parts: list[np.ndarray] = []
        for idx, item in enumerate(raw):
            part = np.asarray(item, dtype=np.float64)
            if part.ndim != 2 or part.shape != (n_samples, n_features):
                raise ValueError(
                    f"Phần tử SHAP lớp {idx} có kích thước {part.shape}, "
                    f"kỳ vọng {(n_samples, n_features)}."
                )
            parts.append(part)
        array = np.stack(parts, axis=-1)
    else:
        array = np.asarray(raw, dtype=np.float64)
        if array.ndim != 3 or array.shape != expected:
            raise ValueError(
                f"Mảng SHAP có kích thước {array.shape}, kỳ vọng {expected}."
            )

    if not np.all(np.isfinite(array)):
        raise ValueError("Giá trị SHAP chứa NaN hoặc vô cực (Inf).")
    return array


def compute_shap_for_booster(
    booster: lgb.Booster,
    X_sample: pd.DataFrame,
    y_sample: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Tính TreeSHAP (tree_path_dependent) cho một booster trên (X_sample, y_sample)."""
    booster_features = list(booster.feature_name())
    sample_features = list(X_sample.columns)
    if booster_features != sample_features:
        raise ValueError(
            "Tên hoặc thứ tự cột của X_sample không khớp với booster.feature_name(): "
            f"X_sample={sample_features}, booster={booster_features}."
        )

    y_arr = np.asarray(y_sample)
    n_samples = len(X_sample)
    n_features = len(sample_features)
    n_classes = len(class_names)
    if n_samples == 0 or len(y_arr) != n_samples:
        raise ValueError("X_sample và y_sample phải khác rỗng và cùng số dòng.")
    if y_arr.ndim != 1 or not np.issubdtype(y_arr.dtype, np.integer):
        raise ValueError("y_sample phải là mảng 1 chiều chứa nhãn số nguyên.")
    if y_arr.min() < 0 or y_arr.max() >= n_classes:
        raise ValueError(f"y_sample có nhãn nằm ngoài khoảng 0..{n_classes - 1}.")

    explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")
    sv = normalize_shap_values(
        explainer.shap_values(X_sample),
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
    )

    # Kiểm tra cộng tính qua bias của pred_contrib (không dùng explainer.expected_value vì LightGBM
    # đa lớp có thể trả mảng 1 phần tử). Bias hằng theo dòng nên chỉ cần lấy trên dòng đầu.
    pred_contrib_first = np.asarray(
        booster.predict(X_sample.iloc[:1], pred_contrib=True), dtype=np.float64
    )
    bias = pred_contrib_first.reshape(1, n_classes, n_features + 1)[0, :, -1]
    raw_scores = np.asarray(booster.predict(X_sample, raw_score=True), dtype=np.float64)
    reconstructed = sv.sum(axis=1) + bias
    additivity_max_abs_error = float(np.max(np.abs(reconstructed - raw_scores)))
    if not np.isfinite(additivity_max_abs_error) or not np.allclose(
        reconstructed, raw_scores, rtol=_ADDITIVITY_RTOL, atol=_ADDITIVITY_ATOL
    ):
        raise ValueError(
            "Kiểm tra cộng tính TreeSHAP thất bại: "
            f"sai số tuyệt đối lớn nhất {additivity_max_abs_error:.3e} "
            f"(vượt ngưỡng rtol={_ADDITIVITY_RTOL:g}, atol={_ADDITIVITY_ATOL:g} "
            "hoặc không hữu hạn)."
        )

    abs_sv = np.abs(sv)
    mean_abs = abs_sv.mean(axis=(0, 2))
    mean_abs_shap = {feat: float(val) for feat, val in zip(sample_features, mean_abs)}

    per_output_class = {
        class_name: {
            feat: float(val)
            for feat, val in zip(sample_features, abs_sv[:, :, class_idx].mean(axis=0))
        }
        for class_idx, class_name in enumerate(class_names)
    }

    per_true_class: dict[str, dict[str, float]] = {}
    true_class_counts: dict[str, int] = {}
    present_class_means: list[np.ndarray] = []
    for class_idx, class_name in enumerate(class_names):
        mask = y_arr == class_idx
        count = int(mask.sum())
        true_class_counts[class_name] = count
        if count > 0:
            class_mean = abs_sv[mask].mean(axis=(0, 2))
            present_class_means.append(class_mean)
            per_true_class[class_name] = {
                feat: float(val) for feat, val in zip(sample_features, class_mean)
            }
        else:
            per_true_class[class_name] = {feat: 0.0 for feat in sample_features}

    macro_means = np.mean(present_class_means, axis=0)
    macro_class_mean_abs_shap = {
        feat: float(val) for feat, val in zip(sample_features, macro_means)
    }

    return {
        "mean_abs_shap": mean_abs_shap,
        "macro_class_mean_abs_shap": macro_class_mean_abs_shap,
        "per_output_class": per_output_class,
        "per_true_class": per_true_class,
        "true_class_counts": true_class_counts,
        "n_samples": int(n_samples),
        "additivity_max_abs_error": additivity_max_abs_error,
    }


def _pairwise_spearman(
    per_seed_shap: Sequence[Mapping[str, Any]], feature_names: Sequence[str]
) -> dict[str, Any]:
    """Tương quan hạng Spearman từng cặp seed theo mean_abs_shap."""
    n_seeds = len(per_seed_shap)
    pairwise: list[dict[str, Any]] = []
    valid_rhos: list[float] = []
    vectors = [
        np.array([entry["mean_abs_shap"][f] for f in feature_names], dtype=np.float64)
        for entry in per_seed_shap
    ]
    for i in range(n_seeds):
        for j in range(i + 1, n_seeds):
            if (
                len(feature_names) < 2
                or np.all(vectors[i] == vectors[i][0])
                or np.all(vectors[j] == vectors[j][0])
            ):
                rho: float | None = None
            else:
                stat = float(spearmanr(vectors[i], vectors[j]).statistic)
                rho = stat if np.isfinite(stat) else None
            pairwise.append({"seed_index_a": i, "seed_index_b": j, "rho": rho})
            if rho is not None:
                valid_rhos.append(rho)
    return {
        "n_pairs": len(pairwise),
        "mean": float(np.mean(valid_rhos)) if valid_rhos else None,
        "min": float(np.min(valid_rhos)) if valid_rhos else None,
        "max": float(np.max(valid_rhos)) if valid_rhos else None,
        "pairwise": pairwise,
    }


def _extract_special_group(
    columns: Sequence[str], by_feature: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    present = sorted(
        (by_feature[col] for col in columns if col in by_feature),
        key=lambda row: row["rank"],
    )
    missing = [col for col in columns if col not in by_feature]
    return {
        "columns": [row["feature"] for row in present],
        "missing_columns": missing,
        "ranks": {row["feature"]: int(row["rank"]) for row in present},
        "macro_ranks": {row["feature"]: int(row["macro_rank"]) for row in present},
        "mean_abs_shap_share": float(sum(row["share"] for row in present)),
        "items": [dict(row) for row in present],
    }


def aggregate_shap_rankings(
    per_seed_shap: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Tổng hợp xếp hạng TreeSHAP qua nhiều seed kèm Spearman và các nhóm cột đặc biệt."""
    if not per_seed_shap:
        raise ValueError("Cần ít nhất một kết quả TreeSHAP theo seed để tổng hợp.")
    features = list(feature_names)
    classes = list(class_names)
    if not features:
        raise ValueError("Danh sách feature_names không được rỗng.")
    if not classes:
        raise ValueError("Danh sách class_names không được rỗng.")

    rows: list[dict[str, Any]] = []
    for feat in features:
        primary = _mean_std([entry["mean_abs_shap"][feat] for entry in per_seed_shap])
        macro = _mean_std([entry["macro_class_mean_abs_shap"][feat] for entry in per_seed_shap])
        rows.append(
            {
                "feature": feat,
                "mean_abs_shap": primary["mean"],
                "mean_abs_shap_std": primary["std"],
                "macro_class_mean_abs_shap": macro["mean"],
                "macro_class_mean_abs_shap_std": macro["std"],
            }
        )

    macro_order = sorted(
        rows, key=lambda r: (-r["macro_class_mean_abs_shap"], r["feature"])
    )
    macro_rank_map = {row["feature"]: idx for idx, row in enumerate(macro_order, start=1)}

    rows.sort(key=lambda r: (-r["mean_abs_shap"], r["feature"]))
    total_mean = sum(row["mean_abs_shap"] for row in rows)
    cumulative = 0.0
    ranking: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        share = row["mean_abs_shap"] / total_mean if total_mean > 0 else 0.0
        cumulative += share
        ranking.append(
            {
                "rank": idx,
                "feature": row["feature"],
                "mean_abs_shap": row["mean_abs_shap"],
                "mean_abs_shap_std": row["mean_abs_shap_std"],
                "macro_rank": macro_rank_map[row["feature"]],
                "macro_class_mean_abs_shap": row["macro_class_mean_abs_shap"],
                "macro_class_mean_abs_shap_std": row["macro_class_mean_abs_shap_std"],
                "share": float(share),
                "cumulative_share": float(cumulative),
            }
        )

    per_output_class = {
        class_name: {
            feat: _mean_std(
                [entry["per_output_class"][class_name][feat] for entry in per_seed_shap]
            )
            for feat in features
        }
        for class_name in classes
    }
    per_true_class = {
        class_name: {
            feat: _mean_std(
                [entry["per_true_class"][class_name][feat] for entry in per_seed_shap]
            )
            for feat in features
        }
        for class_name in classes
    }

    by_feature = {row["feature"]: row for row in ranking}
    special_groups = {
        "fingerprint": _extract_special_group(FINGERPRINT_COLUMNS, by_feature),
        "tcp_flags": _extract_special_group(TCP_FLAG_COLUMNS, by_feature),
    }

    return {
        "n_seeds": len(per_seed_shap),
        "n_features": len(features),
        "ranking": ranking,
        "ranked_features": [row["feature"] for row in ranking],
        "seed_rank_spearman": _pairwise_spearman(per_seed_shap, features),
        "per_output_class": per_output_class,
        "per_true_class": per_true_class,
        "special_groups": special_groups,
    }


# ---------------------------------------------------------------------------
# Đường cong top-k trên tập val
# ---------------------------------------------------------------------------


def evaluate_k_curve(
    split: Split,
    ranked_features: Sequence[str],
    k_values: Sequence[int],
    lgbm_params: Mapping[str, Any],
    seeds: Sequence[int],
    *,
    progress_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Train lại LightGBM trên top-k cột theo đúng thứ tự hạng TreeSHAP giảm dần, đánh giá trên val."""
    ranked = list(ranked_features)
    if not ranked or len(set(ranked)) != len(ranked):
        raise ValueError("ranked_features phải khác rỗng và không có cột bị trùng.")
    missing_train = [col for col in ranked if col not in split.X_train.columns]
    missing_val = [col for col in ranked if col not in split.X_val.columns]
    if missing_train or missing_val:
        raise ValueError(
            f"ranked_features chứa cột không có trong split: {sorted(set(missing_train + missing_val))}."
        )
    if not seeds:
        raise ValueError("Danh sách seeds không được rỗng.")
    validated_k = validate_k_values(k_values, len(ranked))

    curve: list[dict[str, Any]] = []
    n_k = len(validated_k)
    n_seeds = len(seeds)
    for k_idx, k in enumerate(validated_k, start=1):
        k_start = perf_counter()
        top_k = list(ranked[:k])
        X_train_k = split.X_train[top_k]
        X_val_k = split.X_val[top_k]

        per_seed: dict[str, dict[str, Any]] = {}
        for seed in seeds:
            model = LightGBMModel(lgbm_params, seed)
            start = perf_counter()
            model.fit(
                _isolated(X_train_k),
                split.y_train.copy(),
                _isolated(X_val_k),
                split.y_val.copy(),
            )
            train_seconds = perf_counter() - start

            start = perf_counter()
            y_pred = model.predict(_isolated(X_val_k))
            infer_seconds = perf_counter() - start

            result = evaluate(
                split.y_val,
                y_pred,
                split.class_names,
                train_seconds=train_seconds,
                infer_seconds=infer_seconds,
            )
            result["best_iteration"] = int(model.trial_info["best_iteration"])
            result["hit_n_estimators"] = bool(model.trial_info["hit_n_estimators"])
            per_seed[str(seed)] = result
            # Giải phóng mô hình ngay sau mỗi seed để giữ RAM thấp
            del model

        results = list(per_seed.values())
        summary = aggregate_seeds(results)
        summary["best_iteration"] = _mean_std([r["best_iteration"] for r in results])
        summary["n_seeds_hit_cap"] = int(sum(1 for r in results if r["hit_n_estimators"]))

        entry = {
            "k": int(k),
            "features": list(top_k),
            "summary": summary,
            "per_seed": per_seed,
        }
        if progress_path is not None:
            with progress_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        curve.append(entry)
        k_elapsed = perf_counter() - k_start
        f1_info = summary["macro_f1"]
        f1_std = "—" if f1_info["std"] is None else f"{f1_info['std']:.4f}"
        print(
            f"[k={k} ({k_idx}/{n_k})] macro-F1 val {f1_info['mean']:.4f} ± {f1_std} "
            f"· chạm trần {summary['n_seeds_hit_cap']}/{n_seeds} · {k_elapsed:.1f}s",
            flush=True,
        )
    return curve


# ---------------------------------------------------------------------------
# Biểu đồ (matplotlib OO API — không dùng pyplot)
# ---------------------------------------------------------------------------


def save_shap_bar_plot(ranking: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    """Vẽ biểu đồ cột ngang thứ hạng đặc trưng theo trung bình |SHAP| (± 1 độ lệch chuẩn)."""
    if not ranking:
        raise ValueError("Bảng xếp hạng SHAP rỗng, không thể vẽ biểu đồ.")

    items = list(ranking)
    features = [str(row["feature"]) for row in items]
    means = np.array([float(row["mean_abs_shap"]) for row in items], dtype=float)
    has_std = all(row.get("mean_abs_shap_std") is not None for row in items)
    stds = np.array([float(row["mean_abs_shap_std"]) for row in items], dtype=float) if has_std else None

    fp_set = set(FINGERPRINT_COLUMNS)
    tcp_set = set(TCP_FLAG_COLUMNS)
    colors = [
        "#d95f02" if feat in fp_set else "#1b9e77" if feat in tcp_set else "#386cb0"
        for feat in features
    ]

    height = max(4.0, 0.34 * len(features) + 1.8)
    figure = Figure(figsize=(9.5, height))
    axes = figure.add_subplot()
    y_pos = np.arange(len(features))
    axes.barh(
        y_pos,
        means,
        xerr=stds,
        color=colors,
        alpha=0.9,
        ecolor="#333333",
        capsize=2.5 if has_std else 0,
    )
    axes.set_yticks(y_pos, labels=features, fontsize=8)
    axes.invert_yaxis()
    axes.set_xlabel("Trung bình |SHAP| qua mẫu và lớp")
    axes.set_ylabel("Đặc trưng")
    axes.set_title("Xếp hạng đặc trưng theo TreeSHAP (LightGBM)")
    axes.grid(axis="x", linestyle="--", alpha=0.35)

    # Chú giải nhóm màu khi có cột thuộc nhóm đặc biệt
    legend_handles: list[Patch] = []
    if any(feat in fp_set for feat in features):
        legend_handles.append(
            Patch(facecolor="#d95f02", label="Nhóm dấu vân tay (TTL / cửa sổ TCP)")
        )
    if any(feat in tcp_set for feat in features):
        legend_handles.append(Patch(facecolor="#1b9e77", label="Nhóm cờ TCP"))
    if legend_handles:
        legend_handles.append(Patch(facecolor="#386cb0", label="Đặc trưng khác"))
        axes.legend(handles=legend_handles, loc="lower right", fontsize=8)

    figure.tight_layout()
    figure.savefig(out_path, dpi=150)


def save_k_curve_plot(curve: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    """Vẽ đường cong macro-F1 trên tập val theo số lượng đặc trưng top-k."""
    if not curve:
        raise ValueError("Đường cong top-k rỗng, không thể vẽ biểu đồ.")

    ordered = sorted(curve, key=lambda entry: int(entry["k"]))
    ks = np.array([int(entry["k"]) for entry in ordered], dtype=int)
    means = np.array([float(entry["summary"]["macro_f1"]["mean"]) for entry in ordered], dtype=float)
    has_std = all(entry["summary"]["macro_f1"].get("std") is not None for entry in ordered)
    stds = (
        np.array([float(entry["summary"]["macro_f1"]["std"]) for entry in ordered], dtype=float)
        if has_std
        else None
    )

    figure = Figure(figsize=(8.0, 4.8))
    axes = figure.add_subplot()
    axes.errorbar(
        ks,
        means,
        yerr=stds,
        marker="o",
        linewidth=1.8,
        capsize=4 if has_std else 0,
        color="#386cb0",
        label="Macro-F1 trên val (trung bình ± 1 độ lệch chuẩn)" if has_std else "Macro-F1 trên val",
    )
    axes.axhline(
        means[-1],
        linestyle="--",
        linewidth=1.0,
        color="#666666",
        label=f"Mức k lớn nhất ({ks[-1]}): {means[-1]:.4f}",
    )
    axes.set_xticks(ks)
    axes.set_xlabel("Số lượng đặc trưng (top-k theo TreeSHAP)")
    axes.set_ylabel("Macro-F1 trên tập val")
    axes.set_title("Đường cong macro-F1 theo số đặc trưng top-k (LightGBM)")
    axes.grid(True, linestyle="--", alpha=0.35)
    axes.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)


# ---------------------------------------------------------------------------
# Quy trình đầu-cuối & CLI
# ---------------------------------------------------------------------------


def _curve_to_dataframe(curve: Sequence[Mapping[str, Any]], class_names: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for entry in curve:
        summary = entry["summary"]
        row: dict[str, Any] = {
            "k": entry["k"],
            "macro_f1_mean": summary["macro_f1"]["mean"],
            "macro_f1_std": summary["macro_f1"]["std"],
            "best_iteration_mean": summary["best_iteration"]["mean"],
            "best_iteration_std": summary["best_iteration"]["std"],
            "n_seeds_hit_cap": summary["n_seeds_hit_cap"],
            "train_seconds_mean": summary["train_seconds"]["mean"],
            "infer_seconds_mean": summary["infer_seconds"]["mean"],
        }
        for name in class_names:
            row[f"recall_{name}_mean"] = summary["recall"][name]["mean"]
        row["features"] = ",".join(entry["features"])
        rows.append(row)
    return pd.DataFrame(rows)


def _compute_per_seed_shap(
    *,
    boosters: list[lgb.Booster] | None,
    config: ExperimentConfig,
    split: Split,
    seeds: Sequence[int],
    X_sample: pd.DataFrame,
    y_sample: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Tính TreeSHAP cho từng seed (từ booster đã nạp hoặc tự train rồi lưu tạm model.txt)."""
    per_seed_shap: dict[str, dict[str, Any]] = {}
    n_seeds = len(seeds)
    if boosters is not None:
        for idx, (seed, booster) in enumerate(zip(seeds, boosters), start=1):
            start = perf_counter()
            res = compute_shap_for_booster(booster, X_sample, y_sample, split.class_names)
            elapsed = perf_counter() - start
            per_seed_shap[str(seed)] = res
            print(
                f"[SHAP seed {seed} ({idx}/{n_seeds})] xong trong {elapsed:.1f}s "
                f"· sai số cộng tính max {res['additivity_max_abs_error']:.2e}",
                flush=True,
            )
        return per_seed_shap

    for idx, seed in enumerate(seeds, start=1):
        start = perf_counter()
        model = LightGBMModel(config.params, seed)
        model.fit(
            _isolated(split.X_train),
            split.y_train.copy(),
            _isolated(split.X_val),
            split.y_val.copy(),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_seed_dir = Path(tmp_dir)
            model.save(tmp_seed_dir)
            del model
            booster = lgb.Booster(model_file=str(tmp_seed_dir / MODEL_FILE))
            res = compute_shap_for_booster(booster, X_sample, y_sample, split.class_names)
            del booster
        elapsed = perf_counter() - start
        per_seed_shap[str(seed)] = res
        print(
            f"[SHAP seed {seed} ({idx}/{n_seeds})] xong trong {elapsed:.1f}s "
            f"· sai số cộng tính max {res['additivity_max_abs_error']:.2e}",
            flush=True,
        )
    return per_seed_shap


def run_shap_selection(
    *,
    config_path: str | Path | None = None,
    lgbm_run_dir: str | Path | None = None,
    max_per_class: int = DEFAULT_MAX_PER_CLASS,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    k_values: Sequence[int] | None = None,
    project_root: str | Path | None = None,
) -> Path:
    """Chạy đầy đủ bước tính TreeSHAP và đánh giá đường cong top-k; trả về thư mục run."""
    root = Path(project_root or PROJECT_ROOT).resolve()

    # Bước 1 & kiểm tra toàn bộ đầu vào TRƯỚC khi tạo thư mục run để không sinh thư mục rác
    commit = require_clean_commit(root)
    if config_path is None:
        resolved_cfg_path = resolve_config_argument(DEFAULT_CONFIG_NAME, root)
    elif isinstance(config_path, str):
        resolved_cfg_path = resolve_config_argument(config_path, root)
    else:
        resolved_cfg_path = Path(config_path)

    config = load_experiment_config(resolved_cfg_path)
    _require_committed_config(root, config.path)
    if config.model != "lgbm":
        raise ExperimentConfigError(
            f"TreeSHAP chỉ hỗ trợ mô hình 'lgbm' (nhận được '{config.model}')."
        )

    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    seeds = _seeds(protocol)
    LightGBMModel(config.params, seeds[0])  # kiểm tra sớm params hợp lệ trước khi tạo run

    if type(max_per_class) is not int or max_per_class < 1:
        raise ValueError("max_per_class phải là số nguyên dương.")
    if type(sample_seed) is not int or sample_seed < 0:
        raise ValueError("sample_seed phải là số nguyên không âm.")

    # Chống rò rỉ (D13): không bao giờ mở tập test kể cả khi test_set_open: true
    split = load_split(protocol, include_test=False, columns=config.features)
    resolved_k = (
        default_k_values(len(split.feature_names))
        if k_values is None
        else validate_k_values(k_values, len(split.feature_names))
    )

    boosters: list[lgb.Booster] | None = None
    lgbm_run_name: str | None = None
    if lgbm_run_dir is not None:
        resolved_lgbm_run = Path(lgbm_run_dir).resolve()
        boosters = load_lgbm_boosters(
            resolved_lgbm_run,
            protocol=protocol,
            config=config,
            seeds=seeds,
            feature_names=split.feature_names,
        )
        lgbm_run_name = resolved_lgbm_run.name

    # Tạo thư mục run và ghi meta.json trạng thái running
    run_dir = make_run_dir(root / RUNS_DIR_NAME, SHAP_DIR_NAME, commit, datetime.now())
    meta: dict[str, Any] = {
        "run_id": run_dir.name,
        "status": "running",
        "commit": commit,
        "model": config.model,
        "config_file": config.path.resolve().relative_to(root).as_posix(),
        "lgbm_run": lgbm_run_name,
        "features": list(split.feature_names),
        "seeds": list(seeds),
        "evaluated_on": EVALUATED_ON,
        "n_train": int(len(split.y_train)),
        "n_val": int(len(split.y_val)),
        "max_per_class": int(max_per_class),
        "sample_seed": int(sample_seed),
        "n_shap_samples": None,
        "sample_counts_per_class": None,
        "max_additivity_error": None,
        "k_values": list(resolved_k),
        "data": {key: protocol.get(f"processed.{key}") for key in _PROCESSED_KEYS},
        "packages": installed_packages(),
        "machine": machine_info(),
        "started_at": _now(),
        "finished_at": None,
    }
    meta_path = run_dir / "meta.json"

    try:
        _write_json(meta_path, meta)
        shutil.copyfile(config.path, run_dir / "config.yaml")

        X_sample, y_sample, raw_counts = sample_balanced_train(
            split.X_train, split.y_train, max_per_class=max_per_class, seed=sample_seed
        )
        sample_counts_per_class = {
            split.class_names[cls_idx]: count for cls_idx, count in raw_counts.items()
        }
        meta["n_shap_samples"] = int(len(y_sample))
        meta["sample_counts_per_class"] = sample_counts_per_class
        _write_json(meta_path, meta)

        per_seed_shap = _compute_per_seed_shap(
            boosters=boosters,
            config=config,
            split=split,
            seeds=seeds,
            X_sample=X_sample,
            y_sample=y_sample,
        )
        del boosters
        max_additivity_error = float(
            max(entry["additivity_max_abs_error"] for entry in per_seed_shap.values())
        )
        meta["max_additivity_error"] = max_additivity_error
        _write_json(meta_path, meta)

        shap_agg = aggregate_shap_rankings(
            list(per_seed_shap.values()), split.feature_names, split.class_names
        )
        pd.DataFrame(shap_agg["ranking"]).to_csv(run_dir / "shap_ranking.csv", index=False)
        _write_json(
            run_dir / "shap_summary.json",
            {
                **shap_agg,
                "n_shap_samples": int(len(y_sample)),
                "sample_counts_per_class": sample_counts_per_class,
                "per_seed": per_seed_shap,
            },
        )
        save_shap_bar_plot(shap_agg["ranking"], run_dir / "shap_bar.png")

        ranked_features = shap_agg["ranked_features"]
        curve = evaluate_k_curve(
            split,
            ranked_features,
            resolved_k,
            config.params,
            seeds,
            progress_path=run_dir / "k_curve.jsonl",
        )
        _write_json(
            run_dir / "k_curve.json",
            {
                "evaluated_on": EVALUATED_ON,
                "primary_metric": "macro_f1",
                "reference_majority_class": majority_reference(
                    split.y_train, split.y_val, split.class_names
                ),
                "ranked_features": ranked_features,
                "k_values": list(resolved_k),
                "curve": curve,
            },
        )
        _curve_to_dataframe(curve, split.class_names).to_csv(run_dir / "k_curve.csv", index=False)
        save_k_curve_plot(curve, run_dir / "macro_f1_vs_k.png")
    except BaseException:
        _write_json(
            meta_path,
            {**meta, "status": "failed", "error": traceback.format_exc(), "finished_at": _now()},
        )
        raise

    _write_json(meta_path, {**meta, "status": "completed", "finished_at": _now()})
    _print_summary(run_dir, shap_agg, curve, max_additivity_error=max_additivity_error)
    return run_dir


def _print_summary(
    run_dir: Path,
    shap_agg: Mapping[str, Any],
    curve: Sequence[Mapping[str, Any]],
    *,
    max_additivity_error: float | None = None,
) -> None:
    top5 = ", ".join(row["feature"] for row in shap_agg["ranking"][:5])
    best = max(curve, key=lambda entry: entry["summary"]["macro_f1"]["mean"])
    best_f1 = best["summary"]["macro_f1"]
    std = "—" if best_f1["std"] is None else f"{best_f1['std']:.4f}"
    additivity_line = (
        f"Sai số cộng tính TreeSHAP lớn nhất qua các seed: {max_additivity_error:.3e}\n"
        if max_additivity_error is not None
        else ""
    )
    print(
        f"\n=== TreeSHAP & đường cong top-k hoàn tất: {run_dir.name}\n"
        f"Top 5 đặc trưng theo |SHAP|: {top5}\n"
        f"{additivity_line}"
        f"Đỉnh macro-F1 (val): {best_f1['mean']:.4f} ± {std} tại k={best['k']}\n"
        f"Kết quả: {run_dir}"
    )


def _parse_k_values_arg(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("Tham số --k-values không được rỗng hoặc có phần tử trống.")
    values: list[int] = []
    for part in parts:
        try:
            values.append(int(part))
        except ValueError as error:
            raise ValueError(f"Giá trị '{part}' trong --k-values không phải số nguyên.") from error
    return tuple(values)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(
        prog="python -m src.shap_select",
        description="Tính xếp hạng TreeSHAP trên LightGBM và đánh giá đường cong top-k trên tập val.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_NAME,
        help="tên config trong configs/ (mặc định: lgbm) hoặc đường dẫn file config YAML",
    )
    parser.add_argument(
        "--lgbm-run",
        default=None,
        help="đường dẫn thư mục run LightGBM đã hoàn tất để nạp lại booster thay vì tự train",
    )
    parser.add_argument(
        "--k-values",
        default=None,
        help="danh sách mốc k phân tách bởi dấu phẩy (ví dụ: 3,5,8,10,15,20,25,33)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CLASS,
        help=f"số mẫu train tối đa mỗi lớp khi tính TreeSHAP (mặc định: {DEFAULT_MAX_PER_CLASS})",
    )
    args = parser.parse_args(argv)
    try:
        parsed_k = _parse_k_values_arg(args.k_values) if args.k_values is not None else None
        run_shap_selection(
            config_path=args.config,
            lgbm_run_dir=args.lgbm_run,
            max_per_class=args.max_per_class,
            k_values=parsed_k,
        )
    except (DirtyWorktreeError, ExperimentConfigError, ProtocolError, FileNotFoundError, ValueError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

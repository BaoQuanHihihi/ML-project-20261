"""5-fold cross-validation cho Random Forest và LightGBM (B16, D19).

    python -m src.cross_validate

Câu hỏi: LightGBM có còn hơn Random Forest khi chia dữ liệu khác đi không? 5 seed trước đây chỉ đo độ ngẫu
nhiên của mô hình trên một cách chia cố định; ở đây seed mô hình cố định, chỉ cách chia thay đổi.

- Dữ liệu là train + val gộp lại, đủ mọi đặc trưng; không lấy tập test.
- Hai mô hình dùng đúng cùng các phần. Siêu tham số giữ nguyên theo configs/rf.yaml và configs/lgbm.yaml.
- LightGBM chạy cố định LGBM_ROUNDS vòng, không dừng sớm, nên phần đang chấm không tham gia chọn số vòng.

Làm SAU khi đã xem kết quả test, chỉ để kiểm tra độ ổn định; không đổi cấu hình cuối.

Kết quả: runs/cv/<thời gian>_cv_<commit>/ gồm meta.json, fold_class_counts.csv, cv_results.json và
fold_<i>/<mô hình>/ (metrics.json, confusion matrix).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score
from sklearn.model_selection import StratifiedKFold

from src.analysis_run import analysis_run
from src.data import load_split
from src.evaluate import _mean_std, evaluate, save_confusion_matrix
from src.experiment import (
    DirtyWorktreeError,
    ExperimentConfig,
    ExperimentConfigError,
    _require_committed_config,
    _write_json,
    load_experiment_config,
    require_clean_commit,
    resolve_config_argument,
)
from src.models import Model, build_model
from src.models.class_weight import balanced_sqrt_weights
from src.models.lgbm import LightGBMModel
from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, load_protocol, use_utf8_console

RUN_NAME = "cv"
EVALUATED_ON = "cv_train_val"
MODEL_NAMES = ("rf", "lgbm")
N_SPLITS = 5
SPLIT_SEED = 42
MODEL_SEED = 0
# Trung bình best_iteration của 5 seed B07 (139, 96, 146, 122, 138), làm tròn
LGBM_ROUNDS = 128
NOTE = "Làm sau khi xem kết quả test; chỉ kiểm tra độ ổn định theo cách chia, không đổi cấu hình cuối."
_PER_CLASS_KEYS = ("precision", "recall", "f1")
_TIME_KEYS = ("train_seconds", "infer_seconds")

Fold = tuple[np.ndarray, np.ndarray]  # (dòng để train, dòng để chấm)


@dataclass(frozen=True)
class Pool:
    """Train + val gộp lại; chỉ mục của X là số thứ tự dòng 0..n-1."""

    X: pd.DataFrame
    y: np.ndarray
    class_names: tuple[str, ...]


# ---------------------------------------------------------------------------
# Dữ liệu và cách chia
# ---------------------------------------------------------------------------


def load_pool(protocol: Protocol) -> Pool:
    """Gộp train và val. Test có thể đã mở (Cổng 3) nên phải chặn ở đây, không dựa vào khóa của giao thức."""
    split = load_split(protocol, include_test=False)
    if split.X_test is not None or split.y_test is not None:
        raise RuntimeError("load_split trả về dữ liệu test; cross-validation chỉ được dùng train và val.")
    return Pool(
        X=pd.concat([split.X_train, split.X_val], ignore_index=True),
        y=np.concatenate([split.y_train, split.y_val]),
        class_names=split.class_names,
    )


def make_folds(y: np.ndarray) -> tuple[Fold, ...]:
    """Các phần dùng chung cho mọi mô hình."""
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SPLIT_SEED)
    return tuple(splitter.split(np.zeros(len(y)), y))


def fold_class_counts(y: np.ndarray, folds: Sequence[Fold], class_names: Sequence[str]) -> pd.DataFrame:
    """Số dòng từng lớp trong phần được chấm của mỗi lượt."""
    counts = [np.bincount(y[scored], minlength=len(class_names)) for _, scored in folds]
    table = pd.DataFrame(counts, columns=list(class_names))
    table.insert(0, "fold", range(1, len(folds) + 1))
    return table.assign(total=[int(row.sum()) for row in counts])


# ---------------------------------------------------------------------------
# Mô hình
# ---------------------------------------------------------------------------


class FixedRoundsLightGBM(LightGBMModel):
    """LightGBMModel chạy đủ LGBM_ROUNDS vòng, không dừng sớm.

    Không dùng lại fit() của lớp cha: callback early_stopping luôn cắt mô hình về vòng tốt nhất trên dữ
    liệu đánh giá, kể cả khi early_stopping_rounds lớn hơn số vòng.
    """

    backlog_item = "B16"

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        kept = {name: value for name, value in params.items() if name != "early_stopping_rounds"}
        super().__init__({**kept, "n_estimators": LGBM_ROUNDS}, seed)

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: None, y_val: None) -> None:
        if X_val is not None or y_val is not None:
            raise ValueError("FixedRoundsLightGBM không nhận dữ liệu đánh giá trong fit().")
        if self._balanced_sqrt:
            self._classifier.set_params(class_weight=balanced_sqrt_weights(y_train))
        self._classifier.fit(X_train, y_train)
        rounds = self._classifier.booster_.current_iteration()
        if rounds != LGBM_ROUNDS:
            raise RuntimeError(f"LightGBM chỉ chạy {rounds} vòng, không đủ {LGBM_ROUNDS} vòng đã định.")


def build_cv_model(name: str, params: Mapping[str, Any]) -> Model:
    """Mô hình mới, chưa fit, với seed cố định."""
    if name == "lgbm":
        return FixedRoundsLightGBM(params, MODEL_SEED)
    return build_model(name, params, MODEL_SEED)


# ---------------------------------------------------------------------------
# Chấm điểm và tổng hợp
# ---------------------------------------------------------------------------


def score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    *,
    train_seconds: float,
    infer_seconds: float,
) -> dict[str, Any]:
    """Thước đo chung của src.evaluate, thêm precision và F1 từng lớp."""
    result = evaluate(y_true, y_pred, class_names, train_seconds=train_seconds, infer_seconds=infer_seconds)
    matrix = np.asarray(result["confusion_matrix"])
    precisions = precision_score(
        y_true, y_pred, labels=np.arange(len(class_names)), average=None, zero_division=0
    )
    # F1 = 2·TP / (số dòng thật + số dòng đoán); lớp không có dòng nào thì F1 = 0, giống src.evaluate
    totals = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * np.diag(matrix), totals, out=np.zeros(len(totals)), where=totals > 0)
    return {
        **result,
        "precision": {name: float(value) for name, value in zip(class_names, precisions)},
        "f1": {name: float(value) for name, value in zip(class_names, f1)},
    }


def _summarize_model(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    per_class = {
        key: {name: _mean_std([r[key][name] for r in results]) for name in results[0][key]}
        for key in _PER_CLASS_KEYS
    }
    scalars = {key: _mean_std([r[key] for r in results]) for key in ("macro_f1", *_TIME_KEYS)}
    return {**scalars, **per_class}


def summarize_folds(results: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Trung bình ± std (ddof=1) qua các lượt, và hiệu macro-F1 LightGBM − RF ghép theo từng lượt."""
    differences = [
        lgbm["macro_f1"] - rf["macro_f1"] for rf, lgbm in zip(results["rf"], results["lgbm"], strict=True)
    ]
    return {
        "models": {name: _summarize_model(per_fold) for name, per_fold in results.items()},
        "macro_f1_lgbm_minus_rf": {
            "per_fold": differences,
            **_mean_std(differences),
            "lgbm_wins": sum(value > 0 for value in differences),
            "n_folds": len(differences),
        },
    }


# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------


def _run_model(
    name: str, params: Mapping[str, Any], pool: Pool, fold: Fold, out_dir: Path, title: str
) -> dict[str, Any]:
    """Train mô hình mới trên 4 phần rồi chấm phần còn lại. fit() không nhận phần được chấm."""
    train_rows, scored_rows = fold
    model = build_cv_model(name, params)
    X_train, y_train = pool.X.iloc[train_rows], pool.y[train_rows]

    start = perf_counter()
    model.fit(X_train, y_train, None, None)
    train_seconds = perf_counter() - start

    X_scored = pool.X.iloc[scored_rows]
    start = perf_counter()
    y_pred = model.predict(X_scored)
    infer_seconds = perf_counter() - start

    result = score(
        pool.y[scored_rows], y_pred, pool.class_names, train_seconds=train_seconds, infer_seconds=infer_seconds
    )
    out_dir.mkdir(parents=True)
    _write_json(out_dir / "metrics.json", result)
    save_confusion_matrix(result["confusion_matrix"], pool.class_names, out_dir, title=title)
    return result


def _load_configs(root: Path) -> dict[str, ExperimentConfig]:
    configs = {name: load_experiment_config(resolve_config_argument(name, root)) for name in MODEL_NAMES}
    for name, config in configs.items():
        _require_committed_config(root, config.path)
        if config.model != name or config.features is not None:
            raise ExperimentConfigError(f"{config.path} phải có model: {name} và features: all.")
    return configs


def run_cross_validation(*, project_root: str | Path | None = None) -> Path:
    """Chạy đủ 5 lượt cho cả hai mô hình; trả về thư mục run."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    commit = require_clean_commit(root)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    configs = _load_configs(root)
    used_params = {name: build_cv_model(name, config.params).params for name, config in configs.items()}
    pool = load_pool(protocol)
    folds = make_folds(pool.y)
    counts = fold_class_counts(pool.y, folds, pool.class_names)

    details = {
        "evaluated_on": EVALUATED_ON,
        "note": NOTE,
        "config_files": {name: c.path.resolve().relative_to(root).as_posix() for name, c in configs.items()},
        "params": used_params,
        "features": list(pool.X.columns),
        "model_seed": MODEL_SEED,
        "cv": {
            "method": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": SPLIT_SEED,
        },
        "n_rows": len(pool.y),
    }
    with analysis_run(root, RUN_NAME, commit, protocol, details) as run_dir:
        counts.to_csv(run_dir / "fold_class_counts.csv", index=False)
        per_fold: list[dict[str, Any]] = []
        for number, fold in enumerate(folds, start=1):
            scores = {
                name: _run_model(
                    name,
                    configs[name].params,
                    pool,
                    fold,
                    run_dir / f"fold_{number}" / name,
                    title=f"{name} · lượt {number}/{N_SPLITS} (cross-validation trên train + val)",
                )
                for name in MODEL_NAMES
            }
            per_fold.append({"fold": number, "n_train": len(fold[0]), "n_scored": len(fold[1]), **scores})
            print(
                f"Lượt {number}/{N_SPLITS}: "
                + " · ".join(
                    f"{name} {scores[name]['macro_f1']:.4f} ({scores[name]['train_seconds']:.0f} s)"
                    for name in MODEL_NAMES
                ),
                flush=True,
            )
        summary = summarize_folds({name: [entry[name] for entry in per_fold] for name in MODEL_NAMES})
        _write_json(run_dir / "cv_results.json", {"note": NOTE, "summary": summary, "per_fold": per_fold})
    _print_report(summary, run_dir)
    return run_dir


def _print_report(summary: Mapping[str, Any], run_dir: Path) -> None:
    print("\n=== Macro-F1 qua các lượt (trung bình ± độ lệch chuẩn, ddof=1)")
    for name in MODEL_NAMES:
        stat = summary["models"][name]["macro_f1"]
        print(f"{name}: {stat['mean']:.4f} ± {stat['std']:.4f}")
    difference = summary["macro_f1_lgbm_minus_rf"]
    print(
        f"LightGBM − RF: {', '.join(f'{value:+.4f}' for value in difference['per_fold'])} · "
        f"trung bình {difference['mean']:+.4f} ± {difference['std']:.4f} · "
        f"LightGBM cao hơn ở {difference['lgbm_wins']}/{difference['n_folds']} lượt\n"
        f"Kết quả: {run_dir}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(prog="python -m src.cross_validate", description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    try:
        run_cross_validation()
    except (DirtyWorktreeError, ExperimentConfigError, ProtocolError, FileNotFoundError, ValueError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

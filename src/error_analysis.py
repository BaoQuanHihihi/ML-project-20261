"""Phân tích lỗi của LightGBM trên val: những cặp lớp nào hay bị nhầm, và vì sao (B13).

    python -m src.error_analysis --lgbm-run runs/lgbm/<run val> [--compare-run runs/rf/<run val> …]

Không train mô hình nào: nạp lại 5 booster đã lưu, dự đoán lại trên val và bắt buộc ra đúng confusion matrix
đã ghi. Không đọc test, từ chối run chấm trên test (D18). Bốn phần:
1. Cặp lớp (thật → đoán) nào bị nhầm nhiều nhất, tính theo tỷ lệ của lớp thật vì macro-F1 coi các lớp ngang
   nhau? Các mô hình khác (--compare-run) có nhầm giống vậy không?
2. Lỗi do dữ liệu hay do ranh giới? Dòng bị nhầm có dòng train trùng hệt mọi đặc trưng nhưng mang nhãn bị
   đoán không ("bản trùng", D15)? Nhãn thật có đứng thứ hai không?
3. Dấu vết lỗi nProbe và phép sửa D15 (src.leakage) có làm recall khác đi không?
4. `mitm` có bị nhận ra nhờ dấu vết throughput không (D11)? Quy tắc throughput = IN_BYTES × 8000 có hai vế, nên
   khôi phục theo cả hai chiều (sửa throughput theo IN_BYTES, sửa IN_BYTES theo throughput) rồi dự đoán lại.
   Đối chứng: lần lượt thay từng cột bằng trung vị của các dòng `Benign` mang cùng dấu vết.

Số đếm cộng dồn qua các seed rồi mới chia, giống confusion matrix của run.
Kết quả: runs/errors/<thời gian>_errors_<commit>/ gồm meta.json, classes.csv, pairs.csv, markers.csv,
runs_classes.csv, runs_pairs.csv, throughput_trace.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.analysis_run import SourceRunError, analysis_run, require_val_run
from src.data import Split, load_split
from src.evaluate import CONFUSION_CSV
from src.experiment import (
    DirtyWorktreeError,
    ExperimentConfigError,
    _seeds,
    _write_json,
    load_experiment_config,
    require_clean_commit,
    resolve_config_argument,
)
from src.leakage import repair_marker_masks
from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, load_protocol, use_utf8_console
from src.repair import THROUGHPUT_STEP_BPS
from src.shap_select import DEFAULT_CONFIG_NAME, load_lgbm_boosters

RUN_NAME = "errors"
THROUGHPUT_MARKER = "throughput_rule_broken"
TRACE_CLASS = "mitm"
TRACE_REFERENCE_CLASS = "Benign"
MIN_ERRORS_PER_SEED = 10  # bảng in ra bỏ các cặp quá ít dòng (ví dụ backdoor: 25 dòng val); CSV giữ đủ
PRINTED_PAIRS = 12

SeedPrediction = tuple[np.ndarray, np.ndarray]  # (lớp đoán, lớp đứng thứ hai)


def _ratio(numerator: float, denominator: float) -> float:
    """NaN khi mẫu số bằng 0: không có dòng nào thì không có tỷ lệ, khác với tỷ lệ 0%."""
    return float(numerator / denominator) if denominator else float("nan")


# ---------------------------------------------------------------------------
# Bản trùng và bảng lỗi
# ---------------------------------------------------------------------------


def top_two(probabilities: np.ndarray) -> SeedPrediction:
    order = np.argsort(-np.asarray(probabilities), axis=1, kind="stable")
    return order[:, 0], order[:, 1]


def label_presence(
    X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Với mỗi dòng val, xét các dòng trùng hệt mọi đặc trưng.

    Trả về (twins, conflict): twins[i, c] = train có dòng trùng mang nhãn c (thứ mô hình đã thấy khi học);
    conflict[i] = trong train + val, nhóm trùng này có nhiều hơn một nhãn (đúng cách đếm của D15).
    """
    X = pd.concat([X_train, X_val], ignore_index=True)
    groups = X.groupby(list(X.columns), sort=False).ngroup().to_numpy()
    train_groups, val_groups = groups[: len(X_train)], groups[len(X_train) :]
    in_train = np.zeros((groups.max() + 1, n_classes), dtype=bool)
    in_train[train_groups, y_train] = True
    in_both = in_train.copy()
    in_both[val_groups, y_val] = True
    return in_train[val_groups], in_both[val_groups].sum(axis=1) > 1


def class_table(
    y: np.ndarray, seeds: Sequence[SeedPrediction], conflict: np.ndarray, class_names: Sequence[str]
) -> pd.DataFrame:
    """Mỗi lớp: recall, precision, recall trên dòng xung đột/không xung đột, và lỗi rơi vào đâu."""
    rows = []
    for code, name in enumerate(class_names):
        is_class = y == code
        n = int(is_class.sum())
        n_conflict = int((is_class & conflict).sum())
        correct = correct_conflict = predicted = second = 0
        for pred, runner_up in seeds:
            hit = is_class & (pred == code)
            correct += int(hit.sum())
            correct_conflict += int((hit & conflict).sum())
            predicted += int((pred == code).sum())
            second += int((is_class & ~hit & (runner_up == code)).sum())
        total, total_conflict = n * len(seeds), n_conflict * len(seeds)
        rows.append(
            {
                "class": name,
                "rows_val": n,
                "recall": _ratio(correct, total),
                "precision": _ratio(correct, predicted),
                "conflict_share": _ratio(n_conflict, n),
                "recall_conflict": _ratio(correct_conflict, total_conflict),
                "recall_clean": _ratio(correct - correct_conflict, total - total_conflict),
                "errors_in_conflict": _ratio(total_conflict - correct_conflict, total - correct),
                "errors_true_second": _ratio(second, total - correct),
            }
        )
    return pd.DataFrame(rows)


def pair_table(
    y: np.ndarray, seeds: Sequence[SeedPrediction], twins: np.ndarray, class_names: Sequence[str]
) -> pd.DataFrame:
    """Mỗi cặp (thật → đoán) có lỗi, xếp theo tỷ lệ của lớp thật.

    twin_in_pred_errors / twin_in_pred_correct: tỷ lệ dòng có bản trùng trong train mang nhãn bị đoán, ở các
    dòng nhầm và ở các dòng cùng lớp thật được đoán đúng. true_second: nhãn thật đứng thứ hai.
    """
    rows = []
    for true, true_name in enumerate(class_names):
        is_true = y == true
        for wrong, wrong_name in enumerate(class_names):
            if wrong == true:
                continue
            errors = twin_errors = second = correct = twin_correct = 0
            for pred, runner_up in seeds:
                missed, hit = is_true & (pred == wrong), is_true & (pred == true)
                errors += int(missed.sum())
                twin_errors += int((missed & twins[:, wrong]).sum())
                second += int((missed & (runner_up == true)).sum())
                correct += int(hit.sum())
                twin_correct += int((hit & twins[:, wrong]).sum())
            if errors:
                rows.append(
                    {
                        "true": true_name,
                        "pred": wrong_name,
                        "errors_per_seed": errors / len(seeds),
                        "share_of_true": _ratio(errors, int(is_true.sum()) * len(seeds)),
                        "twin_in_pred_errors": _ratio(twin_errors, errors),
                        "twin_in_pred_correct": _ratio(twin_correct, correct),
                        "true_second": _ratio(second, errors),
                    }
                )
    table = pd.DataFrame(rows)
    return table.sort_values("share_of_true", ascending=False, ignore_index=True) if rows else table


def marker_table(
    y: np.ndarray,
    seeds: Sequence[SeedPrediction],
    markers: Mapping[str, np.ndarray],
    conflict: np.ndarray,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Recall từng lớp ở dòng có và không có mỗi dấu vết nProbe / D15.

    Hai cột *_clean bỏ các dòng xung đột nhãn: dòng xung đột phân bố lệch giữa hai nhóm (ở `mitm` chúng đều
    không mang dấu vết throughput), nên so thẳng hai nhóm sẽ gán nhầm ảnh hưởng của xung đột cho dấu vết.
    """

    def recall(rows: np.ndarray, code: int) -> float:
        hits = sum(int((pred[rows] == code).sum()) for pred, _ in seeds)
        return _ratio(hits, int(rows.sum()) * len(seeds))

    return pd.DataFrame(
        [
            {
                "marker": marker,
                "class": name,
                "rows": int((mask & (y == code)).sum()),
                "share_of_class": _ratio(int((mask & (y == code)).sum()), int((y == code).sum())),
                "recall_marked": recall(mask & (y == code), code),
                "recall_unmarked": recall(~mask & (y == code), code),
                "recall_marked_clean": recall(mask & (y == code) & ~conflict, code),
                "recall_unmarked_clean": recall(~mask & (y == code) & ~conflict, code),
            }
            for marker, mask in markers.items()
            for code, name in enumerate(class_names)
        ]
    )


# ---------------------------------------------------------------------------
# mitm và dấu vết throughput
# ---------------------------------------------------------------------------


def _recall_of(booster: lgb.Booster, rows: pd.DataFrame, code: int) -> float:
    return float((np.asarray(booster.predict(rows)).argmax(axis=1) == code).mean())


def swap_recalls(
    booster: lgb.Booster, rows: pd.DataFrame, code: int, reference: Mapping[str, float]
) -> dict[str, float]:
    """Recall của lớp `code` khi lần lượt thay từng cột bằng giá trị tham chiếu (các cột khác giữ nguyên)."""
    return {name: _recall_of(booster, rows.assign(**{name: value}), code) for name, value in reference.items()}


def throughput_trace(
    boosters: Sequence[lgb.Booster], X: pd.DataFrame, y: np.ndarray, class_names: Sequence[str]
) -> dict[str, Any]:
    """Trên các dòng TRACE_CLASS lệch quy tắc throughput: recall gốc, khi khôi phục quy tắc, khi thay từng cột."""
    marked = repair_marker_masks(X)[THROUGHPUT_MARKER]
    code = list(class_names).index(TRACE_CLASS)
    rows = X[marked & (y == code)]
    others = X[marked & (y == list(class_names).index(TRACE_REFERENCE_CLASS))]
    result: dict[str, Any] = {"class": TRACE_CLASS, "rows": len(rows), "reference_rows": len(others)}
    if rows.empty or others.empty:
        return result
    in_bytes, throughput = (
        rows[name].to_numpy(dtype=np.int64) for name in ("IN_BYTES", "SRC_TO_DST_AVG_THROUGHPUT")
    )
    fixed_throughput = rows.assign(SRC_TO_DST_AVG_THROUGHPUT=in_bytes * THROUGHPUT_STEP_BPS)
    fixed_in_bytes = rows.assign(IN_BYTES=throughput // THROUGHPUT_STEP_BPS)
    swaps = pd.DataFrame([swap_recalls(b, rows, code, others.median().to_dict()) for b in boosters]).mean()
    return {
        **result,
        "recall_original": float(np.mean([_recall_of(b, rows, code) for b in boosters])),
        "recall_throughput_from_in_bytes": float(
            np.mean([_recall_of(b, fixed_throughput, code) for b in boosters])
        ),
        "recall_in_bytes_from_throughput": float(
            np.mean([_recall_of(b, fixed_in_bytes, code) for b in boosters])
        ),
        "recall_when_swapped": {name: float(value) for name, value in swaps.sort_values().items()},
    }


# ---------------------------------------------------------------------------
# So với các run khác (chỉ từ confusion matrix đã lưu)
# ---------------------------------------------------------------------------


def _read_matrix(run_dir: Path, class_names: Sequence[str]) -> np.ndarray:
    frame = pd.read_csv(run_dir / CONFUSION_CSV, index_col=0)
    if list(frame.index) != list(class_names) or list(frame.columns) != list(class_names):
        raise SourceRunError(f"Confusion matrix của run {run_dir.name} khác thứ tự lớp của giao thức.")
    return frame.to_numpy()


def class_scores(matrix: np.ndarray) -> dict[str, list[float]]:
    diagonal = np.diag(matrix)
    return {
        "recall": [_ratio(hit, total) for hit, total in zip(diagonal, matrix.sum(axis=1))],
        "precision": [_ratio(hit, total) for hit, total in zip(diagonal, matrix.sum(axis=0))],
    }


def compare_runs(
    matrices: Mapping[str, tuple[str, np.ndarray]], class_names: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(recall/precision từng lớp, tỷ lệ nhầm từng cặp) của mọi run; matrices = {run: (config, matrix)}."""
    classes, pairs = [], []
    for run, (config, matrix) in matrices.items():
        scores = class_scores(matrix)
        totals = matrix.sum(axis=1)
        for i, true in enumerate(class_names):
            identity = {"run": run, "config": config}
            classes.append(
                {**identity, "class": true, "recall": scores["recall"][i], "precision": scores["precision"][i]}
            )
            pairs += [
                {**identity, "true": true, "pred": pred, "share_of_true": _ratio(matrix[i, j], totals[i])}
                for j, pred in enumerate(class_names)
                if i != j
            ]
    return pd.DataFrame(classes), pd.DataFrame(pairs)


# ---------------------------------------------------------------------------
# Quy trình
# ---------------------------------------------------------------------------


def _predict_seeds(
    boosters: Sequence[lgb.Booster], split: Split, saved: np.ndarray, run_name: str
) -> list[SeedPrediction]:
    """Dự đoán lại val; báo lỗi nếu không ra đúng confusion matrix đã lưu của run."""
    seeds = [top_two(booster.predict(split.X_val)) for booster in boosters]
    rebuilt = np.zeros_like(saved)
    for pred, _ in seeds:
        np.add.at(rebuilt, (split.y_val, pred), 1)
    if not np.array_equal(rebuilt, saved):
        raise SourceRunError(
            f"Mô hình đã lưu của {run_name} không ra đúng confusion matrix của run "
            f"(lệch {int(np.abs(rebuilt - saved).sum())} ô đếm)."
        )
    return seeds


def _load_matrices(
    run_dirs: Sequence[Path], protocol: Protocol, class_names: Sequence[str]
) -> dict[str, tuple[str, np.ndarray]]:
    matrices = {}
    for run_dir in run_dirs:
        meta = require_val_run(run_dir, protocol)
        matrices[run_dir.name] = (meta["config_file"], _read_matrix(run_dir, class_names))
    return matrices


def run_error_analysis(
    lgbm_run_dir: str | Path,
    *,
    compare_run_dirs: Sequence[str | Path] = (),
    project_root: str | Path | None = None,
) -> Path:
    """Phân tích lỗi của một run LightGBM val; trả về thư mục run."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    commit = require_clean_commit(root)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    lgbm_dir = Path(lgbm_run_dir).resolve()
    run_dirs = list(dict.fromkeys([lgbm_dir, *(Path(path).resolve() for path in compare_run_dirs)]))
    config = load_experiment_config(resolve_config_argument(DEFAULT_CONFIG_NAME, root))
    split = load_split(protocol, include_test=False, columns=config.features)
    names = split.class_names
    matrices = _load_matrices(run_dirs, protocol, names)
    boosters = load_lgbm_boosters(
        lgbm_dir, protocol=protocol, config=config, seeds=_seeds(protocol), feature_names=split.feature_names
    )
    seeds = _predict_seeds(boosters, split, matrices[lgbm_dir.name][1], lgbm_dir.name)
    twins, conflict = label_presence(split.X_train, split.y_train, split.X_val, split.y_val, len(names))

    details = {"lgbm_run": lgbm_dir.name, "compare_runs": [path.name for path in run_dirs[1:]]}
    with analysis_run(root, RUN_NAME, commit, protocol, details) as run_dir:
        classes = class_table(split.y_val, seeds, conflict, names)
        pairs = pair_table(split.y_val, seeds, twins, names)
        markers = marker_table(split.y_val, seeds, repair_marker_masks(split.X_val), conflict, names)
        trace = throughput_trace(boosters, split.X_val, split.y_val, names)
        run_classes, run_pairs = compare_runs(matrices, names)
        for name, table in (
            ("classes", classes), ("pairs", pairs), ("markers", markers),
            ("runs_classes", run_classes), ("runs_pairs", run_pairs),
        ):
            table.to_csv(run_dir / f"{name}.csv", index=False)
        _write_json(run_dir / "throughput_trace.json", trace)
    _print_report(classes, pairs, markers, run_pairs, trace, run_dir)
    return run_dir


def printed_pairs(run_pairs: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Bảng cặp × run để in; config trùng nhau thì thêm run ID, không gộp trung bình các run."""
    per_config = run_pairs.groupby("config")["run"].transform("nunique")
    label = run_pairs["config"].where(per_config == 1, run_pairs["config"] + " (" + run_pairs["run"] + ")")
    wide = run_pairs.assign(label=label).pivot(index=["true", "pred"], columns="label", values="share_of_true")
    return wide.loc[list(pairs)]


def _print_report(
    classes: pd.DataFrame,
    pairs: pd.DataFrame,
    markers: pd.DataFrame,
    run_pairs: pd.DataFrame,
    trace: Mapping[str, Any],
    run_dir: Path,
) -> None:
    top = pairs[pairs["errors_per_seed"] >= MIN_ERRORS_PER_SEED].head(PRINTED_PAIRS) if len(pairs) else pairs
    print("\n=== Từng lớp trên val")
    print(classes.round(3).to_string(index=False))
    print(f"\n=== Cặp lớp bị nhầm nhiều nhất (≥ {MIN_ERRORS_PER_SEED} dòng mỗi seed)")
    print(top.round(3).to_string(index=False))
    if len(top):
        print("\n=== Cùng các cặp đó ở các run khác (tỷ lệ của lớp thật)")
        print(printed_pairs(run_pairs, list(zip(top["true"], top["pred"]))).round(3).to_string())
    print("\n=== Recall theo dấu vết nProbe / D15")
    print(markers[markers["rows"] > 0].round(3).to_string(index=False))
    print(f"\n=== `{trace['class']}` lệch quy tắc throughput: {trace['rows']} dòng val")
    if "recall_original" in trace:
        print(
            f"recall gốc {trace['recall_original']:.1%} · "
            f"sửa throughput theo IN_BYTES {trace['recall_throughput_from_in_bytes']:.1%} · "
            f"sửa IN_BYTES theo throughput {trace['recall_in_bytes_from_throughput']:.1%}"
        )
        lowest = list(trace["recall_when_swapped"].items())[:5]
        print("thay từng cột, recall thấp nhất: " + ", ".join(f"{k} {v:.1%}" for k, v in lowest))
    print(f"\nKết quả: {run_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(prog="python -m src.error_analysis", description=__doc__.splitlines()[0])
    parser.add_argument("--lgbm-run", required=True, help="run val của configs/lgbm.yaml")
    parser.add_argument(
        "--compare-run", action="append", default=[], help="run val khác để so confusion matrix; lặp lại được"
    )
    args = parser.parse_args(argv)
    try:
        run_error_analysis(args.lgbm_run, compare_run_dirs=args.compare_run)
    except (
        DirtyWorktreeError, ExperimentConfigError, ProtocolError, SourceRunError, FileNotFoundError, ValueError,
    ) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

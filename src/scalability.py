"""Điểm số và thời gian train thay đổi thế nào theo cỡ tập train (B17, D20)?

    python -m src.scalability

- RF, LightGBM, MLP với đủ 33 đặc trưng, siêu tham số trong configs/, các seed của giao thức.
- Train với 10%, 25%, 50%, 100% tập train, luôn chấm trên cùng tập val đầy đủ và trên chính phần đã học.
- Mẫu phân tầng theo lớp, riêng cho từng seed; trong một seed các cỡ lồng nhau, ba mô hình dùng cùng dòng.
- LightGBM và MLP vẫn dừng sớm theo val, nên điểm val của hai mô hình này hơi lạc quan.
- Không lấy tập test. Làm sau khi xem kết quả test, không dùng để đổi cấu hình cuối.

Kết quả: runs/scalability/<thời gian>_scalability_<commit>/ gồm meta.json, results.csv (từng seed),
summary.csv (trung bình ± std), train_val_gap_100.csv, class_counts.csv, reference_check.csv và hai hình.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.analysis_run import SourceRunError, analysis_run
from src.data import Split
from src.experiment import (
    DirtyWorktreeError,
    ExperimentConfigError,
    _isolated,
    _seeds,
    require_clean_commit,
)
from src.model_worker import (
    MODEL_LABELS,
    MODEL_NAMES,
    Launcher,
    WorkerError,
    f1_scores,
    launch_worker,
    load_model_config,
    load_train_val,
    mean_std_table,
    read_results,
    require_same_commit,
    save_line_figure,
    write_results,
)
from src.models import Model, build_model
from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, load_protocol, use_utf8_console
from src.saved_models import SOURCE_RUNS, early_stopping_val_scores, old_val_scores

RUN_NAME = "scalability"
MODULE = "src.scalability"
FRACTIONS = (0.10, 0.25, 0.50, 1.0)
SAMPLE_STREAM = 17  # tách dòng ngẫu nhiên của phép lấy mẫu khỏi seed của mô hình
RARE_CLASSES = ("dos", "backdoor")
# Mốc val của D18 (run B11, máy Windows)
OLD_VAL_RUNS: Mapping[str, str] = {
    "rf": "rf/20261221-1747_rf_c683a59",
    "lgbm": "lgbm/20261221-1751_lgbm_c683a59",
    "mlp": "mlp/20261221-1800_mlp_c683a59",
}
# Mô hình đã train trên máy này (B15); chỉ LightGBM và MLP có ghi điểm val lúc dừng sớm
SAME_MACHINE_RUNS: Mapping[str, str] = {name: SOURCE_RUNS[name] for name in ("lgbm", "mlp")}
NOTE = (
    "Làm sau khi xem kết quả test; không dùng để đổi cấu hình cuối. Chỉ dùng train và val. "
    "LightGBM và MLP dừng sớm theo val nên điểm val của hai mô hình này hơi lạc quan."
)


# ---------------------------------------------------------------------------
# Lấy mẫu
# ---------------------------------------------------------------------------


def nested_samples(y: np.ndarray, seed: int) -> dict[float, np.ndarray]:
    """Dòng train của từng cỡ: phân tầng theo lớp, cỡ nhỏ nằm trong cỡ lớn, xếp theo thứ tự gốc.

    Mỗi lớp được xáo trộn một lần rồi lấy phần đầu. Giữ thứ tự gốc để cỡ 100% đúng bằng tập train cũ.
    """
    rng = np.random.default_rng([SAMPLE_STREAM, seed])
    shuffled = [rng.permutation(np.flatnonzero(y == label)) for label in np.unique(y)]
    return {
        fraction: np.sort(np.concatenate([rows[: max(1, round(len(rows) * fraction))] for rows in shuffled]))
        for fraction in FRACTIONS
    }


# ---------------------------------------------------------------------------
# Tiến trình của một mô hình
# ---------------------------------------------------------------------------


def _training_info(model: Model) -> dict[str, Any]:
    """Số vòng / epoch tốt nhất và việc có chạm trần không (RF không có)."""
    info = getattr(model, "trial_info", {})
    if "best_iteration" in info:
        return {"best_step": info["best_iteration"], "hit_cap": bool(info["hit_n_estimators"])}
    if "best_epoch" in info:
        return {
            "best_step": info["best_epoch"],
            "steps_run": model.epochs_trained,
            "hit_cap": model.epochs_trained >= model.params["max_epochs"],
        }
    return {}


def _run_one(name: str, params: Mapping[str, Any], seed: int, split: Split, rows: np.ndarray) -> dict[str, Any]:
    X_train, y_train = split.X_train.iloc[rows], split.y_train[rows]
    model = build_model(name, params, seed)
    start = perf_counter()
    model.fit(_isolated(X_train), y_train.copy(), _isolated(split.X_val), split.y_val.copy())
    train_seconds = perf_counter() - start
    train = f1_scores(y_train, model.predict(_isolated(X_train)), split.class_names)
    val = f1_scores(split.y_val, model.predict(_isolated(split.X_val)), split.class_names)
    return {
        "n_train": len(rows),
        "n_val": len(split.y_val),
        "sample_sha256": hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest(),
        "train_seconds": train_seconds,
        **{f"train_{key}": value for key, value in train.items()},
        **{f"val_{key}": value for key, value in val.items()},
        **_training_info(model),
    }


def run_worker(name: str, root: Path, out_dir: Path) -> None:
    """Train một mô hình với mọi seed và mọi cỡ."""
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    params = load_model_config(root, name).params
    split = load_train_val(protocol)
    results: list[dict[str, Any]] = []
    for seed in _seeds(protocol):
        for fraction, rows in nested_samples(split.y_train, seed).items():
            result = _run_one(name, params, seed, split, rows)
            results.append({"model": name, "seed": seed, "fraction": fraction, **result})
            print(
                f"{name} · seed {seed} · {fraction:.0%}: train {result['train_macro_f1']:.4f} · "
                f"val {result['val_macro_f1']:.4f} · {result['train_seconds']:.1f} s",
                flush=True,
            )
            write_results(out_dir, name, results)


# ---------------------------------------------------------------------------
# Tổng hợp
# ---------------------------------------------------------------------------


def _collect(run_dir: Path, seeds: Sequence[int]) -> pd.DataFrame:
    table = pd.DataFrame([row for name in MODEL_NAMES for row in read_results(run_dir, name)])
    if len(table) != len(MODEL_NAMES) * len(seeds) * len(FRACTIONS):
        raise RuntimeError(f"Thiếu kết quả: chỉ có {len(table)} lượt.")
    if (table.groupby(["seed", "fraction"])["sample_sha256"].nunique() != 1).any():
        raise RuntimeError("Ba mô hình không dùng cùng bộ dòng train ở cùng seed và cỡ.")
    return table


def class_counts(y: np.ndarray, seeds: Sequence[int], class_names: Sequence[str]) -> pd.DataFrame:
    rows = [
        {"seed": seed, "fraction": fraction, "total": len(selected)}
        | dict(zip(class_names, np.bincount(y[selected], minlength=len(class_names)).tolist()))
        for seed in seeds
        for fraction, selected in nested_samples(y, seed).items()
    ]
    return pd.DataFrame(rows)


def train_val_gap(results: pd.DataFrame) -> pd.DataFrame:
    """Macro-F1 train, val và chênh lệch (ghép theo seed) ở cỡ 100%."""
    full = results[results["fraction"] == 1.0]
    table = full.assign(
        train=full["train_macro_f1"], val=full["val_macro_f1"], gap=full["train_macro_f1"] - full["val_macro_f1"]
    )
    return mean_std_table(table, ["model"], ["train", "val", "gap"])


def reference_check(results: pd.DataFrame, references: Mapping[str, Mapping[str, Mapping[int, float]]]) -> pd.DataFrame:
    """So điểm val ở cỡ 100% với các mốc cũ: {tên mốc: {mô hình: {seed: macro-F1 val}}}."""
    full = results[results["fraction"] == 1.0].set_index(["model", "seed"])["val_macro_f1"]
    rows = [
        {"reference": label, "model": model, "seed": seed, "old": old, "new": full[(model, seed)]}
        for label, by_model in references.items()
        for model, by_seed in by_model.items()
        for seed, old in by_seed.items()
    ]
    table = pd.DataFrame(rows, columns=["reference", "model", "seed", "old", "new"])
    return table.assign(difference=table["new"] - table["old"])


def _load_references(root: Path, protocol: Protocol) -> dict[str, dict[str, dict[int, float]]]:
    runs = root / "runs"
    return {
        "val cũ (D18)": {name: old_val_scores(runs / path, protocol) for name, path in OLD_VAL_RUNS.items()},
        "cùng máy (B15)": {
            name: early_stopping_val_scores(root, name, protocol) for name in SAME_MACHINE_RUNS
        },
    }


def _save_figures(summary: pd.DataFrame, class_names: Sequence[str], run_dir: Path) -> None:
    common = {"x_label": "Phần tập train được dùng"}
    save_line_figure(
        summary,
        "fraction",
        {"val_macro_f1": "Trung bình ± std qua các seed"},
        run_dir / "macro_f1_by_train_size.png",
        title="Macro-F1 trên val theo cỡ tập train",
        y_label="Macro-F1 (val)",
        **common,
    )
    rare = [name for name in RARE_CLASSES if name in class_names] or list(class_names[-1:])
    save_line_figure(
        summary,
        "fraction",
        {f"val_f1_{name}": name for name in rare},
        run_dir / "rare_class_f1_by_train_size.png",
        title="F1 từng lớp trên val theo cỡ tập train (trung bình ± std qua các seed)",
        y_label="F1 (val)",
        **common,
    )


# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------


def run_scalability(*, project_root: str | Path | None = None, launch: Launcher = launch_worker) -> Path:
    """Chạy lần lượt ba mô hình (để đo thời gian công bằng) rồi tổng hợp; trả về thư mục run."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    commit = require_clean_commit(root)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    seeds = _seeds(protocol)
    configs = {name: load_model_config(root, name) for name in MODEL_NAMES}
    references = _load_references(root, protocol)  # thiếu run mốc thì dừng trước khi train
    split = load_train_val(protocol)
    counts = class_counts(split.y_train, seeds, split.class_names)
    class_names = split.class_names
    details = {
        "note": NOTE,
        "config_files": {name: c.path.resolve().relative_to(root).as_posix() for name, c in configs.items()},
        "params": {name: c.params for name, c in configs.items()},
        "features": list(split.feature_names),
        "seeds": list(seeds),
        "fractions": list(FRACTIONS),
        "n_train_full": len(split.y_train),
        "n_val": len(split.y_val),
        "reference_runs": {"old_val": dict(OLD_VAL_RUNS), "same_machine": dict(SAME_MACHINE_RUNS)},
    }
    del split
    with analysis_run(root, RUN_NAME, commit, protocol, details) as run_dir:
        counts.to_csv(run_dir / "class_counts.csv", index=False)
        for name in MODEL_NAMES:
            launch(MODULE, name, root, run_dir, commit)
        results = _collect(run_dir, seeds)
        results.to_csv(run_dir / "results.csv", index=False)
        values = [c for c in results if "_f1" in c or c == "train_seconds"]
        summary = mean_std_table(results, ["model", "fraction"], values)
        summary.to_csv(run_dir / "summary.csv", index=False)
        gap = train_val_gap(results)
        gap.to_csv(run_dir / "train_val_gap_100.csv", index=False)
        check = reference_check(results, references)
        check.to_csv(run_dir / "reference_check.csv", index=False)
        _save_figures(summary, class_names, run_dir)
    _print_report(summary, gap, check, run_dir)
    return run_dir


def _print_report(summary: pd.DataFrame, gap: pd.DataFrame, check: pd.DataFrame, run_dir: Path) -> None:
    print("\n=== Macro-F1 val theo cỡ train (trung bình ± std qua các seed)")
    for row in summary.itertuples():
        print(
            f"{MODEL_LABELS[row.model]} · {row.fraction:.0%}: {row.val_macro_f1_mean:.4f} ± {row.val_macro_f1_std:.4f} "
            f"· train {row.train_seconds_mean:.1f} s"
        )
    print("\n=== Train, val và chênh lệch ở 100%")
    print(gap.to_string(index=False, float_format="%.4f"))
    print("\n=== So với mốc cũ ở 100%")
    print(check.to_string(index=False, float_format="%.6f"))
    print(f"\nKết quả: {run_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(prog="python -m src.scalability", description=__doc__.splitlines()[0])
    parser.add_argument("--worker", choices=MODEL_NAMES, help=argparse.SUPPRESS)
    for option in ("--root", "--out"):
        parser.add_argument(option, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--commit", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            require_same_commit(args.root, args.commit)
            run_worker(args.worker, args.root, args.out)
        else:
            run_scalability()
    except (
        DirtyWorktreeError, ExperimentConfigError, ProtocolError, SourceRunError, WorkerError, FileNotFoundError,
    ) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

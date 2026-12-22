"""Điểm val giảm bao nhiêu khi dữ liệu lúc dự đoán bị nhiễu hoặc bị thiếu (B18, D20)?

    python -m src.robustness --scalability-run runs/scalability/<run>

- Không train lại: dùng mô hình 33 cột đã lưu của 5 seed ở B15 (src.saved_models). Không lấy tập test.
- Chỉ làm hỏng bản sao của val trong bộ nhớ. Seed nhiễu = seed mô hình; ba mô hình cùng seed dùng cùng bản hỏng.
- Nhiễu 5%, 10%, 20%: nhân từng ô của các cột số đo với 1 + p·u, u đều trong [-1, 1], làm tròn về số nguyên
  không âm. Ba mức dùng chung u nên chỉ khác nhau ở độ lớn nhiễu.
- Thiếu 5%, 10%, 20%: chọn đúng p% số ô trên mọi cột, thay bằng trung vị của train. Mức nhỏ nằm trong mức lớn.
- Trước khi làm hỏng, điểm ở mức 0% phải khớp điểm val của chính mô hình đó; không khớp thì dừng. LightGBM và
  MLP có điểm ghi lúc dừng sớm; RF không có nên so với RF train lại ở cỡ 100% của B17 (cùng máy, cùng seed).

Làm sau khi xem kết quả test, không dùng để đổi cấu hình cuối.
Kết quả: runs/robustness/<thời gian>_robustness_<commit>/ gồm meta.json, clean_check.csv, results.csv,
summary.csv, changed_cells.csv (tỷ lệ ô thật sự đổi giá trị) và hai hình.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from src.analysis_run import SourceRunError, analysis_run, require_val_run
from src.experiment import DirtyWorktreeError, ExperimentConfigError, _isolated, _seeds, require_clean_commit
from src.model_worker import (
    MODEL_LABELS,
    MODEL_NAMES,
    Launcher,
    WorkerError,
    f1_scores,
    launch_worker,
    load_train_val,
    mean_std_table,
    read_results,
    require_same_commit,
    save_line_figure,
    write_results,
)
from src.protocol import PROJECT_ROOT, Protocol, ProtocolError, load_protocol, use_utf8_console
from src.saved_models import SOURCE_RUNS, early_stopping_val_scores, load_predictor, require_source_run

RUN_NAME = "robustness"
MODULE = "src.robustness"
LEVELS = (0.05, 0.10, 0.20)
CLEAN, NOISE, MISSING = "clean", "noise", "missing"
NOISE_STREAM, MISSING_STREAM = 181, 182  # hai dòng ngẫu nhiên độc lập cho cùng một seed
SCORE_TOLERANCE = 1e-12
CHANGED_FILE = "changed_cells.csv"

# Cột số đo: byte, số gói, thời lượng, kích thước gói, throughput
NOISE_COLUMNS = (
    "IN_BYTES", "OUT_BYTES", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_OUT_BYTES",
    "IN_PKTS", "OUT_PKTS", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_PKTS",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
)  # fmt: skip
# Cột mã, cờ TCP, TTL, cửa sổ TCP: không bị nhiễu
UNTOUCHED_COLUMNS = (
    "PROTOCOL", "L7_PROTO", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "MIN_TTL", "MAX_TTL",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE",
)  # fmt: skip
NOTE = (
    "Làm sau khi xem kết quả test; không dùng để đổi cấu hình cuối. Không train lại, chỉ làm hỏng bản sao của "
    "val trong bộ nhớ. Nhiễu độc lập từng ô là phép thử nhân tạo, không mô phỏng lỗi đo thật."
)


class CleanScoreMismatchError(RuntimeError):
    """Mức 0% không khớp điểm val đã có của chính mô hình đó."""


# ---------------------------------------------------------------------------
# Làm hỏng dữ liệu (luôn trả về bảng mới)
# ---------------------------------------------------------------------------


def check_columns(columns: Sequence[str]) -> None:
    """Mọi cột phải được xếp vào đúng một nhóm, để cột lạ không âm thầm bị bỏ qua."""
    if sorted(columns) != sorted([*NOISE_COLUMNS, *UNTOUCHED_COLUMNS]):
        raise ValueError("Danh sách cột nhiễu / không nhiễu không khớp các cột của dữ liệu.")


def noise_draws(n_rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([NOISE_STREAM, seed])
    return rng.uniform(-1.0, 1.0, size=(n_rows, len(NOISE_COLUMNS)))


def add_noise(X: pd.DataFrame, draws: np.ndarray, level: float) -> pd.DataFrame:
    noisy = {}
    for index, name in enumerate(NOISE_COLUMNS):
        values = X[name].to_numpy(dtype=np.float64) * (1.0 + level * draws[:, index])
        noisy[name] = np.maximum(np.rint(values), 0).astype(np.int64)
    return X.assign(**noisy)


def missing_order(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Thứ tự ngẫu nhiên của mọi ô; mức p lấy phần đầu nên các mức lồng nhau."""
    return np.random.default_rng([MISSING_STREAM, seed]).permutation(shape[0] * shape[1])


def fill_missing(X: pd.DataFrame, order: np.ndarray, level: float, medians: pd.Series) -> pd.DataFrame:
    mask = np.zeros(X.size, dtype=bool)
    mask[order[: round(level * X.size)]] = True
    mask = mask.reshape(X.shape)
    return pd.DataFrame(
        {name: np.where(mask[:, i], medians[name], X[name].to_numpy()) for i, name in enumerate(X.columns)},
        index=X.index,
    )


def corrupted_versions(
    X: pd.DataFrame, medians: pd.Series, seed: int
) -> Iterator[tuple[str, float, pd.DataFrame]]:
    draws = noise_draws(len(X), seed)
    for level in LEVELS:
        yield NOISE, level, add_noise(X, draws, level)
    order = missing_order(X.shape, seed)
    for level in LEVELS:
        yield MISSING, level, fill_missing(X, order, level, medians)


def fingerprint(X: pd.DataFrame) -> str:
    """Dấu vân tay của giá trị, không phụ thuộc kiểu số."""
    return hashlib.sha256(X.to_numpy(dtype=np.float64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Tiến trình của một mô hình
# ---------------------------------------------------------------------------


def clean_references(root: Path, model: str, protocol: Protocol, scalability_run: Path) -> dict[int, float]:
    """Điểm val đã có của từng mô hình đã lưu; RF lấy từ lượt train lại ở cỡ 100% của B17."""
    if model != "rf":
        return early_stopping_val_scores(root, model, protocol)
    require_val_run(scalability_run, protocol)
    table = pd.read_csv(scalability_run / "results.csv")
    full = table[(table["model"] == model) & (table["fraction"] == 1.0)]
    return dict(zip(full["seed"].astype(int), full["val_macro_f1"].astype(float)))


def _check_clean(model: str, seed: int, measured: float, expected: float | None) -> None:
    if expected is None or abs(measured - expected) > SCORE_TOLERANCE:
        raise CleanScoreMismatchError(
            f"{model} seed {seed}: mức 0% đạt {measured!r}, mốc val là {expected!r}. Dừng, không chạy tiếp."
        )


def run_worker(model: str, root: Path, out_dir: Path, scalability_run: Path) -> None:
    """Kiểm tra mức 0% của mọi seed trước, rồi mới chấm trên các bản val bị hỏng."""
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    split = load_train_val(protocol)
    check_columns(split.feature_names)
    X_val, y_val = split.X_val, split.y_val
    original = fingerprint(X_val)
    medians = split.X_train.median()
    seeds = _seeds(protocol)
    expected = clean_references(root, model, protocol, scalability_run)
    predictors = {seed: load_predictor(root, model, seed, protocol) for seed in seeds}

    def measure(seed: int, X: pd.DataFrame) -> dict[str, float]:
        return f1_scores(y_val, predictors[seed](_isolated(X)), split.class_names)

    clean = {seed: measure(seed, X_val) for seed in seeds}
    for seed in seeds:
        _check_clean(model, seed, clean[seed]["macro_f1"], expected.get(seed))
    print(f"{model}: mức 0% khớp mốc val ở {len(seeds)}/{len(seeds)} seed", flush=True)

    results: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    for seed in seeds:
        base = {"model": model, "seed": seed}
        results.append({**base, "kind": CLEAN, "level": 0.0, "val_sha256": original, "expected": expected[seed]}
                       | clean[seed])  # fmt: skip
        for kind, level, X in corrupted_versions(X_val, medians, seed):
            scores = measure(seed, X)
            results.append({**base, "kind": kind, "level": level, "val_sha256": fingerprint(X), **scores})
            changed.append({"seed": seed, "kind": kind, "level": level} | (X != X_val).mean().to_dict())
        print(f"{model} · seed {seed}: xong {len(LEVELS) * 2} bản val bị hỏng", flush=True)
    if fingerprint(X_val) != original:
        raise RuntimeError("Val gốc đã bị sửa trong lúc chạy.")
    write_results(out_dir, model, results)
    pd.DataFrame(changed).to_csv(out_dir / model / CHANGED_FILE, index=False)


# ---------------------------------------------------------------------------
# Tổng hợp
# ---------------------------------------------------------------------------


def add_drops(results: pd.DataFrame) -> pd.DataFrame:
    """Mức giảm so với 0% của chính mô hình và seed đó (dương = điểm giảm)."""
    scores = [name for name in results if name == "macro_f1" or name.startswith("f1_")]
    clean = results[results["kind"] == CLEAN].set_index(["model", "seed"])[scores]
    base = clean.loc[pd.MultiIndex.from_frame(results[["model", "seed"]])].to_numpy()
    drops = pd.DataFrame(base - results[scores].to_numpy(), columns=[f"drop_{n}" for n in scores], index=results.index)
    return pd.concat([results, drops], axis=1)


def _collect(run_dir: Path, seeds: Sequence[int]) -> pd.DataFrame:
    table = pd.DataFrame([row for name in MODEL_NAMES for row in read_results(run_dir, name)])
    if len(table) != len(MODEL_NAMES) * len(seeds) * (1 + 2 * len(LEVELS)):
        raise RuntimeError(f"Thiếu kết quả: chỉ có {len(table)} lượt.")
    if (table.groupby(["seed", "kind", "level"])["val_sha256"].nunique() != 1).any():
        raise RuntimeError("Ba mô hình không dùng cùng bản val bị hỏng ở cùng seed và mức.")
    return add_drops(table)


def _save_figures(summary: pd.DataFrame, run_dir: Path) -> None:
    for kind, name, label in ((NOISE, "nhiễu", "Mức nhiễu (±)"), (MISSING, "thiếu", "Tỷ lệ ô bị thiếu")):
        save_line_figure(
            summary[summary["kind"].isin([CLEAN, kind])],
            "level",
            {"macro_f1": "Trung bình ± std qua các seed"},
            run_dir / f"{kind}.png",
            title=f"Macro-F1 trên val khi dữ liệu bị {name}",
            x_label=label,
            y_label="Macro-F1 (val)",
        )


# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------


def run_robustness(
    scalability_run: str | Path, *, project_root: str | Path | None = None, launch: Launcher = launch_worker
) -> Path:
    root = Path(project_root or PROJECT_ROOT).resolve()
    commit = require_clean_commit(root)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    seeds = _seeds(protocol)
    scalability_run = Path(scalability_run).resolve()
    for model in MODEL_NAMES:  # thiếu run nguồn thì dừng trước khi tạo thư mục run
        require_source_run(root, model, protocol)
        clean_references(root, model, protocol, scalability_run)
    details = {
        "note": NOTE,
        "source_runs": dict(SOURCE_RUNS),
        "rf_clean_reference_run": scalability_run.name,
        "seeds": list(seeds),
        "levels": list(LEVELS),
        "noise_columns": list(NOISE_COLUMNS),
        "untouched_columns": list(UNTOUCHED_COLUMNS),
    }
    with analysis_run(root, RUN_NAME, commit, protocol, details) as run_dir:
        for model in MODEL_NAMES:
            launch(MODULE, model, root, run_dir, commit, ("--scalability-run", str(scalability_run)))
        results = _collect(run_dir, seeds)
        clean = results[results["kind"] == CLEAN]
        clean[["model", "seed", "expected", "macro_f1"]].to_csv(run_dir / "clean_check.csv", index=False)
        results.drop(columns="expected").to_csv(run_dir / "results.csv", index=False)
        values = [name for name in results if "f1" in name]
        summary = mean_std_table(results, ["model", "kind", "level"], values)
        summary.to_csv(run_dir / "summary.csv", index=False)
        pd.read_csv(run_dir / MODEL_NAMES[0] / CHANGED_FILE).to_csv(run_dir / CHANGED_FILE, index=False)
        _save_figures(summary, run_dir)
    _print_report(summary, run_dir)
    return run_dir


def _print_report(summary: pd.DataFrame, run_dir: Path) -> None:
    print("\n=== Macro-F1 val và mức giảm so với 0% (trung bình ± std qua các seed)")
    for row in summary.itertuples():
        print(
            f"{MODEL_LABELS[row.model]} · {row.kind} {row.level:.0%}: {row.macro_f1_mean:.4f} ± {row.macro_f1_std:.4f} "
            f"· giảm {row.drop_macro_f1_mean:.4f} ± {row.drop_macro_f1_std:.4f}"
        )
    print(f"\nKết quả: {run_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(prog="python -m src.robustness", description=__doc__.splitlines()[0])
    parser.add_argument("--scalability-run", type=Path, required=True, help="run B17, làm mốc 0%% cho RF")
    parser.add_argument("--worker", choices=MODEL_NAMES, help=argparse.SUPPRESS)
    for option in ("--root", "--out"):
        parser.add_argument(option, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--commit", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            require_same_commit(args.root, args.commit)
            run_worker(args.worker, args.root, args.out, args.scalability_run)
        else:
            run_robustness(args.scalability_run)
    except (
        CleanScoreMismatchError, DirtyWorktreeError, ExperimentConfigError, ProtocolError, SourceRunError,
        WorkerError, FileNotFoundError,
    ) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tổng hợp các run trong runs/ thành bảng Markdown mean ± std cho báo cáo (B14).

    python -m src.summarize --on test                    # mọi run đã chấm trên test
    python -m src.summarize --on val --commit c683a59    # run val của một commit
    python -m src.summarize <run ID> <run ID>            # đúng các run được nêu

Chỉ đọc `meta.json` và `metrics.json`; không đọc dữ liệu, không chạy mô hình. Bỏ qua run chưa
hoàn tất và run không do src.experiment tạo (tinh chỉnh, SHAP, chẩn đoán rò rỉ).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.protocol import PROJECT_ROOT, use_utf8_console

RUNS_DIR_NAME = "runs"
STATUS_COMPLETED = "completed"
EVALUATED_ON_CHOICES = ("val", "test")
PERCENT = 100.0


class RunRecordError(RuntimeError):
    """Hồ sơ run thiếu, hỏng hoặc không gộp chung một bảng được."""


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    commit: str
    model: str
    config_file: str
    n_features: int
    evaluated_on: str
    summary: Mapping[str, Any]  # đầu ra của src.evaluate.aggregate_seeds

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(self.summary["recall"])


# ---------------------------------------------------------------------------
# Đọc và chọn run
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RunRecordError(f"File JSON hỏng: {path} ({error})") from error


def _load_run(run_dir: Path) -> RunSummary | None:
    """Trả về None nếu thư mục không phải một run src.experiment đã hoàn tất."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    meta = _read_json(run_dir / "meta.json")
    if meta.get("status") != STATUS_COMPLETED:
        return None
    summary = _read_json(metrics_path).get("summary")
    if not isinstance(summary, Mapping) or "macro_f1" not in summary:
        return None
    try:
        return RunSummary(
            run_id=run_dir.name,
            commit=meta["commit"],
            model=meta["model"],
            config_file=meta["config_file"],
            n_features=len(meta["features"]),
            evaluated_on=meta["evaluated_on"],
            summary=summary,
        )
    except KeyError as error:
        raise RunRecordError(f"meta.json của run {run_dir.name} thiếu trường {error}.") from error


def load_runs(runs_dir: Path) -> tuple[RunSummary, ...]:
    if not runs_dir.is_dir():
        raise RunRecordError(f"Không có thư mục {runs_dir}.")
    loaded = (_load_run(meta_path.parent) for meta_path in sorted(runs_dir.glob("*/*/meta.json")))
    return tuple(run for run in loaded if run is not None)


def select_runs(
    runs: Sequence[RunSummary],
    *,
    evaluated_on: str | None = None,
    commits: Sequence[str] = (),
    run_ids: Sequence[str] = (),
) -> tuple[RunSummary, ...]:
    """Lọc run (bộ lọc rỗng = không lọc), xếp theo số đặc trưng rồi macro-F1, giảm dần."""
    unknown = sorted(set(run_ids) - {run.run_id for run in runs})
    if unknown:
        raise RunRecordError(f"Không có run đã hoàn tất: {', '.join(unknown)}")
    selected = [
        run
        for run in runs
        if (evaluated_on is None or run.evaluated_on == evaluated_on)
        and (not commits or run.commit.startswith(tuple(commits)))
        and (not run_ids or run.run_id in run_ids)
    ]
    return tuple(
        sorted(selected, key=lambda run: (-run.n_features, -run.summary["macro_f1"]["mean"], run.run_id))
    )


def repeated_test_configs(runs: Sequence[RunSummary]) -> tuple[str, ...]:
    """Config có nhiều hơn một run test — trái quy tắc mỗi cấu hình cuối chạy test một lần."""
    counts = Counter(run.config_file for run in runs if run.evaluated_on == "test")
    return tuple(sorted(config for config, count in counts.items() if count > 1))


# ---------------------------------------------------------------------------
# Bảng Markdown
# ---------------------------------------------------------------------------


def _number(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _mean_std(stat: Mapping[str, float | None], digits: int, scale: float = 1.0) -> str:
    std = stat["std"]
    std_text = "—" if std is None else _number(std * scale, digits)
    return f"{_number(stat['mean'] * scale, digits)} ± {std_text}"


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(cells)} |" for cells in lines)


def _identity(run: RunSummary) -> list[str]:
    return [run.evaluated_on, run.model, str(run.n_features), f"`{run.config_file}`"]


def render_tables(runs: Sequence[RunSummary]) -> str:
    """Hai bảng: điểm + thời gian, và recall từng lớp (%)."""
    if len({run.class_names for run in runs}) > 1:
        raise RunRecordError("Các run khác tập lớp nên không gộp chung một bảng được.")
    identity_header = ["Tập", "Mô hình", "Số đặc trưng", "Config"]
    scores = _markdown_table(
        [*identity_header, "Macro-F1", "Train (s/seed)", "Infer (s/seed)", "Số seed", "Run ID"],
        [
            [
                *_identity(run),
                _mean_std(run.summary["macro_f1"], 4),
                _mean_std(run.summary["train_seconds"], 1),
                _mean_std(run.summary["infer_seconds"], 2),
                str(run.summary["n_seeds"]),
                f"`{run.run_id}`",
            ]
            for run in runs
        ],
    )
    recalls = _markdown_table(
        [*identity_header, *(f"`{name}`" for name in runs[0].class_names)],
        [
            [*_identity(run), *(_mean_std(stat, 1, PERCENT) for stat in run.summary["recall"].values())]
            for run in runs
        ],
    )
    return f"**Macro-F1 và thời gian**\n\n{scores}\n\n**Recall từng lớp (%)**\n\n{recalls}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(
        prog="python -m src.summarize", description="Tổng hợp runs/ thành bảng mean ± std."
    )
    parser.add_argument("run_ids", nargs="*", metavar="RUN_ID", help="chỉ lấy các run này")
    parser.add_argument("--on", choices=EVALUATED_ON_CHOICES, help="chỉ lấy run chấm trên tập này")
    parser.add_argument("--commit", action="append", default=[], help="tiền tố commit; lặp lại được")
    args = parser.parse_args(argv)
    try:
        runs = load_runs(Path(PROJECT_ROOT) / RUNS_DIR_NAME)
        selected = select_runs(runs, evaluated_on=args.on, commits=args.commit, run_ids=args.run_ids)
        if not selected:
            raise RunRecordError("Không có run nào khớp bộ lọc.")
        print(render_tables(selected))
    except (RunRecordError, OSError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    repeated = repeated_test_configs(runs)
    if repeated:
        print(f"CẢNH BÁO: chạy test nhiều hơn một lần: {', '.join(repeated)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

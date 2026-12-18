"""run_experiment(): cách duy nhất để chạy một mô hình.

    python -m src.experiment lgbm          # đánh giá trên val (đọc configs/lgbm.yaml)
    python -m src.experiment lgbm --test   # chỉ sau Cổng 3

Tham số là tên config trong configs/ (lgbm, rf, …) hoặc đường dẫn tới một file config.

Bước 1: từ chối chạy nếu git còn thay đổi chưa commit.
Bước 2: kiểm tra checksum dữ liệu, rồi ghi kết quả vào runs/<model>/<thời gian>_<model>_<commit>/.
Bước 3 (người làm): ghi một dòng vào docs/experiment_log.md.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from src.data import Split, load_split
from src.evaluate import (
    aggregate_seeds,
    evaluate,
    majority_reference,
    save_confusion_matrix,
    sum_confusion_matrices,
)
from src.models import Model, build_model
from src.protocol import (
    PROJECT_ROOT,
    Protocol,
    ProtocolError,
    find_tbd,
    load_protocol,
    use_utf8_console,
)

RUN_TIME_FORMAT = "%Y%m%d-%H%M"
COMMIT_SHORT_LENGTH = 7
RUNS_DIR_NAME = "runs"
CONFIGS_DIR_NAME = "configs"
CONFIG_SUFFIX = ".yaml"
EXPERIMENT_LOG = "docs/experiment_log.md"
FEATURES_ALL = "all"
MODEL_NAME_PATTERN = re.compile(r"[a-z0-9_]+")
_PROCESSED_KEYS = ("dataset_file", "dataset_sha256", "split_file", "split_sha256")


class DirtyWorktreeError(RuntimeError):
    """Code đang chạy không trùng với commit nào (còn thay đổi chưa commit, hoặc chưa có commit)."""


class ExperimentConfigError(ValueError):
    """File config của mô hình thiếu trường, sai dạng, còn TBD hoặc chưa được commit."""


@dataclass(frozen=True)
class ExperimentConfig:
    model: str
    features: tuple[str, ...] | None  # None = mọi đặc trưng
    params: Mapping[str, Any]
    path: Path


# ---------------------------------------------------------------------------
# Bước 1: git phải sạch
# ---------------------------------------------------------------------------


def _git(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return completed.stdout.strip()


def require_clean_commit(repo_root: Path) -> str:
    """Trả về commit hash hiện tại; báo lỗi nếu còn thay đổi chưa commit."""
    try:
        _git(repo_root, "rev-parse", "--is-inside-work-tree")
    except FileNotFoundError as error:
        raise DirtyWorktreeError("Không tìm thấy lệnh git trên máy.") from error
    except subprocess.CalledProcessError as error:
        raise DirtyWorktreeError(
            f"{repo_root} không phải một repo git (hoặc git từ chối truy cập): {error.stderr.strip()}"
        ) from error
    try:
        commit = _git(repo_root, "rev-parse", "--verify", "HEAD")
    except subprocess.CalledProcessError as error:
        raise DirtyWorktreeError("Repo chưa có commit nào — commit trước đã.") from error

    status = _git(repo_root, "status", "--porcelain")
    if status:
        raise DirtyWorktreeError(
            "Còn thay đổi chưa commit — commit trước đã.\n"
            "Lý do: commit hash chỉ có ý nghĩa khi code đang chạy đúng là code trong commit đó.\n"
            f"Các file thay đổi:\n{status}"
        )
    return commit


def _require_committed_config(repo_root: Path, config_path: Path) -> None:
    """Config phải nằm trong repo và đã commit, nếu không thì không tái tạo được run."""
    resolved = config_path.resolve()
    if not resolved.is_relative_to(repo_root):
        raise ExperimentConfigError(f"Config phải nằm trong repo ({repo_root}): {config_path}")
    try:
        _git(repo_root, "ls-files", "--error-unmatch", "--", resolved.relative_to(repo_root).as_posix())
    except subprocess.CalledProcessError as error:
        raise ExperimentConfigError(
            f"Config {config_path} chưa được commit (hoặc nằm trong thư mục bị gitignore) — commit trước đã."
        ) from error


# ---------------------------------------------------------------------------
# Config mô hình
# ---------------------------------------------------------------------------


def load_experiment_config(path: Path) -> ExperimentConfig:
    if not path.exists():
        raise ExperimentConfigError(f"File config không tồn tại: {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, Mapping):
        raise ExperimentConfigError(f"Config {path} phải là một mapping YAML (model, features, params).")

    missing = [key for key in ("model", "params") if key not in content]
    tbd = find_tbd({key: content[key] for key in ("model", "features", "params") if key in content})
    if missing or tbd:
        problems = [f"thiếu: {', '.join(missing)}"] if missing else []
        problems += [f"còn TBD: {', '.join(tbd)}"] if tbd else []
        raise ExperimentConfigError(f"Config {path} chưa sẵn sàng ({'; '.join(problems)}).")

    model = content["model"]
    if not isinstance(model, str) or not MODEL_NAME_PATTERN.fullmatch(model):
        raise ExperimentConfigError("Trường 'model' phải là tên mô hình gồm chữ thường, số, '_'.")
    if not isinstance(content["params"], Mapping):
        raise ExperimentConfigError("Trường 'params' phải là một mapping.")
    return ExperimentConfig(
        model=model,
        features=_parse_features(content.get("features", FEATURES_ALL)),
        params=dict(content["params"]),
        path=path,
    )


def _parse_features(value: Any) -> tuple[str, ...] | None:
    if value == FEATURES_ALL:
        return None
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        if len(set(value)) != len(value):
            raise ExperimentConfigError("Trường 'features' có cột bị trùng.")
        return tuple(value)
    raise ExperimentConfigError("Trường 'features' phải là 'all' hoặc danh sách tên cột.")


def _seeds(protocol: Protocol) -> tuple[int, ...]:
    seeds = protocol.require("seeds")["seeds"]
    if (
        not isinstance(seeds, (list, tuple))
        or not seeds
        or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ProtocolError("seeds trong giao thức phải là danh sách số nguyên khác nhau, không rỗng.")
    return tuple(seeds)


# ---------------------------------------------------------------------------
# Bước 2: ghi thông tin lần chạy
# ---------------------------------------------------------------------------


def make_run_dir(
    runs_dir: Path, model: str, commit: str, now: datetime, *, tag: str | None = None
) -> Path:
    """Tạo runs/<model>/<YYYYMMDD-HHMM>_<model>[_<tag>]_<commit7>/; trùng tên thì thêm _2, _3, …

    Tên run vẫn giữ <model> để run ID trong experiment log tự đủ nghĩa. `tag` phân biệt loại run
    khác, ví dụ "tune" cho run tinh chỉnh (src/tune.py).
    """
    model_dir = runs_dir / model
    model_dir.mkdir(parents=True, exist_ok=True)
    label = f"{model}_{tag}" if tag else model
    base = f"{now.strftime(RUN_TIME_FORMAT)}_{label}_{commit[:COMMIT_SHORT_LENGTH]}"
    candidate, suffix = model_dir / base, 2
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate, suffix = model_dir / f"{base}_{suffix}", suffix + 1


def installed_packages() -> dict[str, str]:
    """Phiên bản mọi thư viện trong môi trường."""
    packages = {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    }
    return dict(sorted(packages.items(), key=lambda item: item[0].lower()))


def _ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None  # Windows không có sysconf


def _accelerators() -> dict[str, bool]:
    if importlib.util.find_spec("torch") is None:
        return {}
    import torch

    return {"mps": bool(torch.backends.mps.is_available()), "cuda": bool(torch.cuda.is_available())}


def machine_info() -> dict[str, Any]:
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": _ram_bytes(),
        "accelerators": _accelerators(),
    }


def _write_json(path: Path, content: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _isolated(frame: pd.DataFrame) -> pd.DataFrame:
    """Bản sao nông, để mô hình sửa dữ liệu không ảnh hưởng các seed sau."""
    return frame.copy(deep=False)


def _run_seed(
    model: Model,
    seed: int,
    split: Split,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    seed_dir: Path,
    title: str,
) -> dict[str, Any]:
    seed_dir.mkdir()

    start = perf_counter()
    model.fit(_isolated(split.X_train), split.y_train.copy(), _isolated(split.X_val), split.y_val.copy())
    train_seconds = perf_counter() - start

    start = perf_counter()
    y_pred = model.predict(_isolated(X_eval))
    infer_seconds = perf_counter() - start

    result = evaluate(
        y_eval, y_pred, split.class_names, train_seconds=train_seconds, infer_seconds=infer_seconds
    )
    save_confusion_matrix(result["confusion_matrix"], split.class_names, seed_dir, title=title)
    _write_json(seed_dir / "metrics.json", result)
    model.save(seed_dir)
    return result


def _build_seed_model(config: ExperimentConfig, seed: int) -> Model:
    """Mô hình chưa fit của một seed."""
    try:
        return build_model(config.model, config.params, seed)
    except (KeyError, ValueError) as error:
        raise ExperimentConfigError(f"Không tạo được mô hình '{config.model}': {error}") from error


def run_experiment(
    config_path: str | Path, *, use_test: bool = False, project_root: str | Path | None = None
) -> Path:
    """Chạy một cấu hình mô hình với mọi seed của giao thức; trả về thư mục run."""
    root = Path(project_root or PROJECT_ROOT).resolve()

    # Bước 1
    commit = require_clean_commit(root)

    # Bước 2: kiểm tra hết trước khi tạo thư mục run, để lỗi không để lại thư mục rác
    config = load_experiment_config(Path(config_path))
    _require_committed_config(root, config.path)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    seeds = _seeds(protocol)
    for seed in seeds:
        _build_seed_model(config, seed)  # chỉ để bắt params sai; mô hình chưa fit bỏ đi ngay
    split = load_split(protocol, include_test=use_test, columns=config.features)
    evaluated_on = "test" if use_test else "val"
    X_eval, y_eval = (split.X_test, split.y_test) if use_test else (split.X_val, split.y_val)
    base_meta = {
        "commit": commit,
        "model": config.model,
        "config_file": config.path.resolve().relative_to(root).as_posix(),
        "features": list(split.feature_names),
        "seeds": list(seeds),
        "evaluated_on": evaluated_on,
        "n_train": int(len(split.y_train)),
        "n_eval": int(len(y_eval)),
        "data": {key: protocol.get(f"processed.{key}") for key in _PROCESSED_KEYS},
        "packages": installed_packages(),
        "machine": machine_info(),
        "started_at": _now(),
        "finished_at": None,
    }

    run_dir = make_run_dir(root / RUNS_DIR_NAME, config.model, commit, datetime.now())
    meta = {"run_id": run_dir.name, "status": "running", **base_meta}
    meta_path = run_dir / "meta.json"
    try:
        _write_json(meta_path, meta)
        shutil.copyfile(config.path, run_dir / "config.yaml")
        # Mỗi seed tạo mô hình riêng và không giữ lại sau khi đã lưu, nên RAM chỉ chứa
        # một mô hình đã fit mỗi lúc.
        per_seed = {
            seed: _run_seed(
                _build_seed_model(config, seed),
                seed,
                split,
                X_eval,
                y_eval,
                run_dir / f"seed_{seed}",
                title=f"{config.model} · seed {seed} ({evaluated_on})",
            )
            for seed in seeds
        }
        results = list(per_seed.values())
        metrics = {
            "evaluated_on": evaluated_on,
            "primary_metric": "macro_f1",
            "summary": aggregate_seeds(results),
            "reference_majority_class": majority_reference(split.y_train, y_eval, split.class_names),
            "per_seed": {str(seed): result for seed, result in per_seed.items()},
        }
        _write_json(run_dir / "metrics.json", metrics)
        save_confusion_matrix(
            sum_confusion_matrices(results),
            split.class_names,
            run_dir,
            title=f"{config.model} · cộng dồn {len(seeds)} seed ({evaluated_on})",
        )
    except BaseException:
        _write_json(
            meta_path,
            {**meta, "status": "failed", "error": traceback.format_exc(), "finished_at": _now()},
        )
        raise

    _write_json(meta_path, {**meta, "status": "completed", "finished_at": _now()})
    _print_reminder(run_dir, metrics)
    return run_dir


def _print_reminder(run_dir: Path, metrics: Mapping[str, Any]) -> None:
    summary = metrics["summary"]["macro_f1"]
    std = "—" if summary["std"] is None else f"{summary['std']:.4f}"
    reference = metrics["reference_majority_class"]["macro_f1"]
    print(
        f"\n=== Run hoàn tất: {run_dir.name}\n"
        f"macro-F1 ({metrics['evaluated_on']}): {summary['mean']:.4f} ± {std} "
        f"qua {metrics['summary']['n_seeds']} seed · dòng tham chiếu lớp đa số: {reference:.4f}\n"
        f"Kết quả: {run_dir}\n"
        f"Bước 3 — ghi MỘT dòng vào {EXPERIMENT_LOG}: run ID, giả thuyết, kết quả, một câu diễn giải."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def resolve_config_argument(argument: str, project_root: Path) -> Path:
    """'lgbm' -> <project_root>/configs/lgbm.yaml; đường dẫn (có '/' hoặc đuôi .yaml) giữ nguyên."""
    if MODEL_NAME_PATTERN.fullmatch(argument):
        return project_root / CONFIGS_DIR_NAME / f"{argument}{CONFIG_SUFFIX}"
    return Path(argument)


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(
        prog="python -m src.experiment", description="Chạy một mô hình theo giao thức đánh giá."
    )
    parser.add_argument(
        "config",
        help="tên config trong configs/ (lgbm, rf, mlp, logreg, dtree) hoặc đường dẫn file config",
    )
    parser.add_argument("--test", action="store_true", help="đánh giá trên tập test (chỉ sau Cổng 3)")
    args = parser.parse_args(argv)
    try:
        run_experiment(resolve_config_argument(args.config, Path(PROJECT_ROOT)), use_test=args.test)
    except (DirtyWorktreeError, ExperimentConfigError, ProtocolError, FileNotFoundError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

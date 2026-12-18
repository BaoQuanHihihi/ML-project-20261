"""Công cụ tinh chỉnh siêu tham số dùng chung cho B05–B08 (backlog B04).

    python -m src.tune rf          # đọc configs/rf.yaml và tuning_budget.rf trong protocol.yaml

Mỗi lần thử train trên train với **một seed** (seed đầu tiên của giao thức, = 0 theo D12), chấm
macro-F1 trên **val**. Không bao giờ đụng tập test. Kết quả nằm trong
runs/<model>/<thời gian>_<model>_tune_<commit>/:
    trials.jsonl   mỗi lần thử một dòng (params, macro-F1, recall từng lớp, thời gian)
    best.json      lần thử tốt nhất và bộ params đầy đủ để chép vào config
    meta.json      commit, ngân sách, không gian tìm kiếm, checksum dữ liệu, máy chạy, trạng thái

Cách tinh chỉnh lấy từ `tuning_budget.<model>` (D12):
    {method: grid, <tham số>: [giá trị, …], …}   thử mọi tổ hợp của lưới trong protocol.yaml
    {method: random, n_trials: N}                 N lần thử ngẫu nhiên trong `search_space` của config

`search_space` trong config mô hình (chỉ dùng với random), mỗi tham số một dòng:
    width: [128, 256, 512]                 chọn một giá trị trong danh sách
    learning_rate: {log_uniform: [1.0e-4, 1.0e-2]}
    subsample: {uniform: [0.5, 1.0]}
    num_leaves: {int_uniform: [16, 256]}   số nguyên, gồm cả hai đầu

`params` của config là tham số cố định, ghép với tham số của từng lần thử (lần thử ghi đè).
`params: "TBD"` nghĩa là chưa có tham số cố định nào.

Mô hình có dừng sớm theo epoch (MLP) ghi `max_epochs` trong params và sau fit() phải đặt thuộc tính
`epochs_trained` (số epoch đã chạy). Lần thử nào chạy đủ `max_epochs` là chạm trần: có thể dừng sớm
chưa kịp kích hoạt, tức mô hình chưa train xong. Đủ MAX_EPOCH_HITS_TO_STOP lần chạm trần thì dừng cả
lượt (`status: stopped`, không có best.json), để nhóm xem lại max_epochs trước khi tốn hết ngân sách.

Mô hình có thể đặt thuộc tính `trial_info` (mapping) sau fit(), ví dụ số vòng boosting tốt nhất của
LightGBM; các trường này được ghi thêm vào dòng của lần thử trong trials.jsonl.

Bước 1 giống src.experiment: code và config phải đã commit.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from src.data import Split, load_split
from src.evaluate import evaluate
from src.experiment import (
    MODEL_NAME_PATTERN,
    RUNS_DIR_NAME,
    DirtyWorktreeError,
    ExperimentConfigError,
    _isolated,
    _now,
    _parse_features,
    _require_committed_config,
    _seeds,
    _write_json,
    installed_packages,
    machine_info,
    make_run_dir,
    require_clean_commit,
    resolve_config_argument,
)
from src.models import Model, build_model
from src.protocol import (
    PROJECT_ROOT,
    Protocol,
    ProtocolError,
    find_tbd,
    is_tbd,
    load_protocol,
    use_utf8_console,
)

RUN_TAG = "tune"
TRIALS_FILE = "trials.jsonl"
BEST_FILE = "best.json"
EVALUATED_ON = "val"
METHOD_GRID = "grid"
METHOD_RANDOM = "random"
SIGNIFICANT_DIGITS = 4
SAMPLE_ATTEMPTS_PER_TRIAL = 100
DISTRIBUTIONS = ("uniform", "log_uniform", "int_uniform")
MAX_EPOCHS_PARAM = "max_epochs"
EPOCHS_TRAINED_ATTR = "epochs_trained"
TRIAL_INFO_ATTR = "trial_info"
MAX_EPOCH_HITS_TO_STOP = 5  # đã duyệt: 5 lần thử chạm trần max_epochs thì dừng cả lượt
_PROCESSED_KEYS = ("dataset_file", "dataset_sha256", "split_file", "split_sha256")


class TuningConfigError(ExperimentConfigError):
    """Config mô hình, không gian tìm kiếm hoặc tuning_budget không dùng được để tinh chỉnh."""


class EpochCapReachedError(Exception):
    """Quá nhiều lần thử chạy đủ max_epochs: mô hình có thể chưa train xong, nên dừng tinh chỉnh."""

    def __init__(self, hits: int, message: str) -> None:
        super().__init__(message)
        self.hits = hits


@dataclass(frozen=True)
class TuningConfig:
    model: str
    features: tuple[str, ...] | None  # None = mọi đặc trưng
    base_params: Mapping[str, Any]  # tham số cố định, ghép với tham số của từng lần thử
    search_space: Mapping[str, Any] | None
    path: Path


@dataclass(frozen=True)
class TuningPlan:
    commit: str
    config: TuningConfig
    protocol: Protocol
    budget: Mapping[str, Any]
    seed: int
    trials: tuple[Mapping[str, Any], ...]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_tuning_config(path: Path) -> TuningConfig:
    """Đọc config mô hình cho việc tinh chỉnh; khác src.experiment ở chỗ chấp nhận `params: "TBD"`."""
    if not path.exists():
        raise TuningConfigError(f"File config không tồn tại: {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, Mapping):
        raise TuningConfigError(f"Config {path} phải là một mapping YAML (model, features, params).")
    if "model" not in content or "params" not in content:
        raise TuningConfigError(f"Config {path} thiếu trường 'model' hoặc 'params'.")
    model = content["model"]
    if not isinstance(model, str) or not MODEL_NAME_PATTERN.fullmatch(model):
        raise TuningConfigError("Trường 'model' phải là tên mô hình gồm chữ thường, số, '_'.")

    search_space = content.get("search_space")
    tbd = find_tbd({"features": content.get("features"), "search_space": search_space})
    if not is_tbd(content["params"]):
        tbd += find_tbd(content["params"], "params")
    if tbd:
        raise TuningConfigError(f"Config {path} chưa sẵn sàng để tinh chỉnh (còn TBD: {', '.join(tbd)}).")
    try:
        features = _parse_features(content.get("features", "all"))
    except ExperimentConfigError as error:
        raise TuningConfigError(str(error)) from error
    return TuningConfig(
        model=model,
        features=features,
        base_params=_base_params(content["params"]),
        search_space=search_space,
        path=path,
    )


def _base_params(params: Any) -> dict[str, Any]:
    if is_tbd(params):
        return {}
    if not isinstance(params, Mapping):
        raise TuningConfigError("Trường 'params' phải là một mapping hoặc \"TBD\".")
    return dict(params)


# ---------------------------------------------------------------------------
# Lập danh sách lần thử
# ---------------------------------------------------------------------------


def _thaw(value: Any) -> Any:
    """Giá trị đọc từ giao thức (đã đóng băng) → dict/list thường, để ghi JSON và sinh lần thử."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _is_choice_list(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) > 0


def grid_trials(grid: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Mọi tổ hợp của lưới, theo thứ tự khai báo (tham số cuối đổi nhanh nhất)."""
    if not grid:
        raise TuningConfigError("Lưới tinh chỉnh rỗng: cần ít nhất một tham số kèm danh sách giá trị.")
    bad = [name for name, values in grid.items() if not _is_choice_list(values)]
    if bad:
        raise TuningConfigError(f"Lưới tinh chỉnh: {', '.join(bad)} phải là danh sách giá trị không rỗng.")
    names = list(grid)
    return [dict(zip(names, combo)) for combo in itertools.product(*(list(grid[n]) for n in names))]


def _validate_distribution(name: str, spec: Any) -> tuple[str, float, float]:
    if not isinstance(spec, Mapping) or len(spec) != 1 or next(iter(spec)) not in DISTRIBUTIONS:
        raise TuningConfigError(
            f"search_space.{name}: phải là danh sách giá trị hoặc đúng một trong "
            f"{{{', '.join(DISTRIBUTIONS)}: [nhỏ nhất, lớn nhất]}}."
        )
    kind, bounds = next(iter(spec.items()))
    numbers = isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(
        isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds
    )
    if not numbers:
        raise TuningConfigError(f"search_space.{name}: {kind} cần đúng hai số [nhỏ nhất, lớn nhất].")
    low, high = bounds
    if kind == "int_uniform" and not (isinstance(low, int) and isinstance(high, int) and low <= high):
        raise TuningConfigError(f"search_space.{name}: int_uniform cần hai số nguyên, nhỏ nhất ≤ lớn nhất.")
    if kind != "int_uniform" and not low < high:
        raise TuningConfigError(f"search_space.{name}: {kind} cần nhỏ nhất < lớn nhất.")
    if kind == "log_uniform" and low <= 0:
        raise TuningConfigError(f"search_space.{name}: log_uniform cần cả hai đầu > 0.")
    return kind, low, high


def _round(value: float) -> float:
    """Làm tròn 4 chữ số có nghĩa, để giá trị dùng khi train trùng với giá trị in ra và chép vào config."""
    return float(f"{value:.{SIGNIFICANT_DIGITS}g}")


def _sampler(name: str, spec: Any) -> tuple[Any, int | None]:
    """Trả về (hàm lấy mẫu, số giá trị có thể nhận — None nếu liên tục)."""
    if _is_choice_list(spec):
        choices = list(spec)
        return (lambda rng: choices[int(rng.integers(len(choices)))]), len(choices)
    kind, low, high = _validate_distribution(name, spec)
    if kind == "int_uniform":
        return (lambda rng: int(rng.integers(low, high + 1))), high - low + 1
    if kind == "log_uniform":
        log_low, log_high = math.log(low), math.log(high)
        return (lambda rng: min(max(_round(math.exp(rng.uniform(log_low, log_high))), low), high)), None
    return (lambda rng: min(max(_round(rng.uniform(low, high)), low), high)), None


def sample_trials(space: Mapping[str, Any], n_trials: int, seed: int) -> list[dict[str, Any]]:
    """n_trials lần thử khác nhau, lấy mẫu tái lập được theo seed.

    Nếu không gian chỉ gồm giá trị rời rạc và có không quá n_trials tổ hợp thì thử mọi tổ hợp một lần.
    """
    if not isinstance(space, Mapping) or not space:
        raise TuningConfigError("search_space phải là một mapping không rỗng: tham số → cách lấy mẫu.")
    samplers = {name: _sampler(name, spec) for name, spec in space.items()}
    sizes = [size for _, size in samplers.values()]
    if all(size is not None for size in sizes) and math.prod(sizes) <= n_trials:
        return grid_trials({name: _discrete_values(spec) for name, spec in space.items()})

    rng = np.random.default_rng(seed)
    trials: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _ in range(n_trials * SAMPLE_ATTEMPTS_PER_TRIAL):
        trial = {name: draw(rng) for name, (draw, _) in samplers.items()}
        key = json.dumps(trial, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(trial)
        if len(trials) == n_trials:
            return trials
    raise TuningConfigError(f"Không lấy được {n_trials} lần thử khác nhau từ search_space.")


def _discrete_values(spec: Any) -> list[Any]:
    if _is_choice_list(spec):
        return list(spec)
    _, low, high = _validate_distribution("", spec)
    return list(range(int(low), int(high) + 1))


def plan_trials(
    budget: Mapping[str, Any], search_space: Mapping[str, Any] | None, seed: int
) -> list[dict[str, Any]]:
    """Danh sách lần thử theo tuning_budget của một mô hình (D12)."""
    if not isinstance(budget, Mapping) or "method" not in budget:
        raise TuningConfigError("tuning_budget của mô hình phải có trường 'method' (grid hoặc random).")
    method, rest = budget["method"], {k: v for k, v in budget.items() if k != "method"}
    if method == METHOD_GRID:
        if search_space is not None:
            raise TuningConfigError(
                "Mô hình tinh chỉnh bằng lưới trong protocol.yaml; bỏ search_space khỏi config để khỏi nhầm."
            )
        return grid_trials(rest)
    if method == METHOD_RANDOM:
        n_trials = rest.get("n_trials")
        if type(n_trials) is not int or n_trials < 1:
            raise TuningConfigError("tuning_budget: n_trials phải là số nguyên dương.")
        extra = [key for key in rest if key != "n_trials"]
        if extra:
            raise TuningConfigError(f"tuning_budget (random) có trường thừa: {', '.join(extra)}.")
        if search_space is None:
            raise TuningConfigError("Tinh chỉnh random cần search_space trong config mô hình.")
        return sample_trials(search_space, n_trials, seed)
    raise TuningConfigError(f"tuning_budget: method '{method}' không hợp lệ (grid hoặc random).")


# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------


def _prepare(config_path: Path, root: Path) -> TuningPlan:
    """Kiểm tra mọi thứ trước khi tạo thư mục run, để lỗi không để lại thư mục rác."""
    commit = require_clean_commit(root)
    config = load_tuning_config(config_path)
    _require_committed_config(root, config.path)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    budgets = _thaw(protocol.require("tuning_budget")["tuning_budget"])
    if not isinstance(budgets, Mapping) or config.model not in budgets:
        raise TuningConfigError(
            f"tuning_budget trong protocol.yaml chưa có mục cho mô hình '{config.model}'."
        )
    seed = _seeds(protocol)[0]
    trials = plan_trials(budgets[config.model], _thaw(config.search_space), seed)
    plan = TuningPlan(commit, config, protocol, budgets[config.model], seed, tuple(trials))
    for trial in plan.trials:
        _build_trial_model(plan, trial)  # chỉ để bắt params sai; mô hình chưa fit bỏ đi ngay
    return plan


def _build_trial_model(plan: TuningPlan, trial: Mapping[str, Any]) -> Model:
    """Mô hình chưa fit của một lần thử: params cố định của config, ghi đè bởi params của lần thử."""
    try:
        return build_model(plan.config.model, {**plan.config.base_params, **trial}, plan.seed)
    except (KeyError, ValueError) as error:
        raise TuningConfigError(f"Không tạo được mô hình '{plan.config.model}': {error}") from error


def _run_trial(model: Model, split: Split) -> dict[str, Any]:
    start = perf_counter()
    model.fit(_isolated(split.X_train), split.y_train.copy(), _isolated(split.X_val), split.y_val.copy())
    train_seconds = perf_counter() - start
    start = perf_counter()
    y_pred = model.predict(_isolated(split.X_val))
    infer_seconds = perf_counter() - start
    return evaluate(
        split.y_val, y_pred, split.class_names, train_seconds=train_seconds, infer_seconds=infer_seconds
    )


def _epoch_fields(plan: TuningPlan, trial: Mapping[str, Any], model: Model) -> dict[str, Any]:
    """epochs_trained và hit_max_epochs của một lần thử; rỗng nếu mô hình không có max_epochs."""
    max_epochs = {**plan.config.base_params, **trial}.get(MAX_EPOCHS_PARAM)
    if max_epochs is None:
        return {}
    epochs = getattr(model, EPOCHS_TRAINED_ATTR, None)
    if not isinstance(epochs, int):
        raise TuningConfigError(
            f"Params có {MAX_EPOCHS_PARAM} nhưng mô hình '{plan.config.model}' không đặt thuộc tính "
            f"{EPOCHS_TRAINED_ATTR} (số nguyên) sau fit(), nên không kiểm tra được lần thử có chạm trần không."
        )
    return {EPOCHS_TRAINED_ATTR: epochs, "hit_max_epochs": epochs >= max_epochs}


def _trial_info(model: Model) -> dict[str, Any]:
    """Thông tin thêm mô hình tự báo sau fit() (thuộc tính trial_info), rỗng nếu không có."""
    info = getattr(model, TRIAL_INFO_ATTR, None)
    if info is None:
        return {}
    if not isinstance(info, Mapping):
        raise TuningConfigError(f"Thuộc tính {TRIAL_INFO_ATTR} của mô hình phải là một mapping.")
    return dict(info)


def count_epoch_hits(rows: Sequence[Mapping[str, Any]]) -> int:
    return sum(1 for row in rows if row.get("hit_max_epochs"))


def _epoch_cap_message(plan: TuningPlan, hits: int, done: int) -> str:
    max_epochs = plan.config.base_params.get(MAX_EPOCHS_PARAM, MAX_EPOCHS_PARAM)
    return (
        f"{hits}/{done} lần thử đã chạy đủ max_epochs ({max_epochs}) mà dừng sớm chưa kích hoạt: "
        f"mô hình có thể chưa train xong. Đã dừng tinh chỉnh ở ngưỡng {MAX_EPOCH_HITS_TO_STOP} lần. "
        f"Xem epochs_trained trong {TRIALS_FILE}, rồi đưa nhóm duyệt việc nới max_epochs (D14) "
        f"hoặc thu hẹp không gian tìm kiếm."
    )


def _run_all(plan: TuningPlan, split: Split, run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    total = len(plan.trials)
    for index, trial in enumerate(plan.trials):
        # Tạo mô hình ngay trong lượt và không giữ lại: gán `model` sang lượt sau là mô hình đã fit
        # của lượt trước được giải phóng, nên RAM chỉ chứa một mô hình đã fit mỗi lúc.
        model = _build_trial_model(plan, trial)
        result = _run_trial(model, split)
        epoch_fields = _epoch_fields(plan, trial, model)
        row = {
            "trial": index,
            "params": dict(trial),
            "evaluated_on": EVALUATED_ON,
            **epoch_fields,
            **_trial_info(model),
            **result,
        }
        with (run_dir / TRIALS_FILE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        epochs_note = f" · {row[EPOCHS_TRAINED_ATTR]} epoch" if epoch_fields else ""
        print(
            f"[{index + 1}/{total}] macro-F1 {EVALUATED_ON} {row['macro_f1']:.4f} · "
            f"train {row['train_seconds']:.1f}s{epochs_note} · "
            f"{json.dumps(row['params'], ensure_ascii=False)}",
            flush=True,
        )
        hits = count_epoch_hits(rows)
        if hits >= MAX_EPOCH_HITS_TO_STOP:
            raise EpochCapReachedError(hits, _epoch_cap_message(plan, hits, len(rows)))
    return rows


def _best(plan: TuningPlan, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Lần thử có macro-F1 val cao nhất; hòa điểm thì lấy lần thử sớm hơn."""
    best = max(rows, key=lambda row: (row["macro_f1"], -row["trial"]))
    return {
        "trial": best["trial"],
        "macro_f1": best["macro_f1"],
        "evaluated_on": EVALUATED_ON,
        "seed": plan.seed,
        "tuned_params": best["params"],
        "params": {**plan.config.base_params, **best["params"]},
    }


def _meta(plan: TuningPlan, split: Split, run_id: str, root: Path) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "status": "running",
        "kind": "tuning",
        "commit": plan.commit,
        "model": plan.config.model,
        "config_file": plan.config.path.resolve().relative_to(root).as_posix(),
        "features": list(split.feature_names),
        "seed": plan.seed,
        "budget": plan.budget,
        "search_space": _thaw(plan.config.search_space),
        "fixed_params": dict(plan.config.base_params),
        "n_trials": len(plan.trials),
        "max_epoch_hits_to_stop": MAX_EPOCH_HITS_TO_STOP,
        "evaluated_on": EVALUATED_ON,
        "n_train": int(len(split.y_train)),
        "n_val": int(len(split.y_val)),
        "data": {key: plan.protocol.get(f"processed.{key}") for key in _PROCESSED_KEYS},
        "packages": installed_packages(),
        "machine": machine_info(),
        "started_at": _now(),
        "finished_at": None,
    }


def run_tuning(config_path: str | Path, *, project_root: str | Path | None = None) -> Path:
    """Chạy mọi lần thử theo tuning_budget, chấm trên val; trả về thư mục run tinh chỉnh."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    plan = _prepare(Path(config_path), root)
    split = load_split(plan.protocol, include_test=False, columns=plan.config.features)

    run_dir = make_run_dir(root / RUNS_DIR_NAME, plan.config.model, plan.commit, datetime.now(), tag=RUN_TAG)
    meta = _meta(plan, split, run_dir.name, root)
    meta_path = run_dir / "meta.json"
    try:
        _write_json(meta_path, meta)
        shutil.copyfile(plan.config.path, run_dir / "config.yaml")
        rows = _run_all(plan, split, run_dir)
        best = _best(plan, rows)
        _write_json(run_dir / BEST_FILE, best)
    except EpochCapReachedError as stop:
        _write_json(
            meta_path,
            {
                **meta,
                "status": "stopped",
                "stop_reason": str(stop),
                "max_epoch_hits": stop.hits,
                "finished_at": _now(),
            },
        )
        raise
    except BaseException:
        _write_json(
            meta_path,
            {**meta, "status": "failed", "error": traceback.format_exc(), "finished_at": _now()},
        )
        raise

    _write_json(
        meta_path,
        {**meta, "status": "completed", "max_epoch_hits": count_epoch_hits(rows), "finished_at": _now()},
    )
    _print_reminder(run_dir, plan, best)
    return run_dir


def _print_reminder(run_dir: Path, plan: TuningPlan, best: Mapping[str, Any]) -> None:
    model = plan.config.model
    params_block = yaml.safe_dump({"params": best["params"]}, allow_unicode=True, sort_keys=False)
    print(
        f"\n=== Tinh chỉnh xong: {run_dir.name}\n"
        f"Tốt nhất: lần thử #{best['trial']} / {len(plan.trials)}, "
        f"macro-F1 {EVALUATED_ON} {best['macro_f1']:.4f} (seed {plan.seed})\n"
        f"Chép khối sau vào configs/{model}.yaml, thay cho trường params hiện tại:\n\n"
        f"{params_block}\n"
        f"Sau đó commit rồi chạy `python -m src.experiment {model}` để có kết quả đủ mọi seed.\n"
        f"Ghi một dòng cho run tinh chỉnh này vào docs/experiment_log.md.\n"
        f"Kết quả từng lần thử: {run_dir / TRIALS_FILE}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(
        prog="python -m src.tune",
        description="Tinh chỉnh siêu tham số theo tuning_budget, chấm trên val với một seed.",
    )
    parser.add_argument(
        "config", help="tên config trong configs/ (rf, lgbm, mlp, logreg, dtree) hoặc đường dẫn"
    )
    args = parser.parse_args(argv)
    root = Path(PROJECT_ROOT)
    try:
        run_tuning(resolve_config_argument(args.config, root), project_root=root)
    except (DirtyWorktreeError, ExperimentConfigError, ProtocolError, FileNotFoundError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    except EpochCapReachedError as stop:
        print(f"DỪNG: {stop}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

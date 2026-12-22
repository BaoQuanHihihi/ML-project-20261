"""So sánh thứ hạng đặc trưng theo TreeSHAP với gain importance của LightGBM (B12).

    python -m src.gain_ranking --shap-run runs/shap/20261220-2319_shap_4236f5c

Không train mô hình nào: SHAP đọc từ run B10, gain đọc từ chính các booster mà run đó đã giải thích, nên
hai thứ hạng nói về cùng 5 mô hình. Chỉ dùng train/val (D18). Ba phần:
1. Hai thứ hạng khớp nhau tới đâu (Spearman, Kendall, số cột chung trong top-k)?
2. SHAP của B10 tính trên mẫu cân bằng lớp, còn gain cộng trên toàn bộ train. Tính lại SHAP theo tỷ lệ lớp
   thật của train để xem chênh lệch có phải do cách lấy mẫu không.
3. Gain dồn vào các vòng boosting đầu tới mức nào, và bỏ các vòng đó thì gain có gần SHAP hơn không?

Kết quả: runs/gain/<thời gian>_gain_<commit>/ gồm meta.json, ranking.csv, comparison.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.analysis_run import SourceRunError, analysis_run, require_val_run
from src.data import load_split
from src.evaluate import _mean_std
from src.experiment import (
    RUNS_DIR_NAME,
    DirtyWorktreeError,
    ExperimentConfigError,
    _seeds,
    _write_json,
    load_experiment_config,
    require_clean_commit,
    resolve_config_argument,
)
from src.protocol import PROJECT_ROOT, ProtocolError, load_protocol, use_utf8_console
from src.shap_select import DEFAULT_CONFIG_NAME, default_k_values, load_lgbm_boosters

RUN_NAME = "gain"
EARLY_ROUNDS = 10


def gain_shares(booster: lgb.Booster, *, skip_rounds: int = 0) -> dict[str, float]:
    """Tỷ trọng gain từng cột (tổng = 1); skip_rounds > 0 thì bỏ phần gain của các vòng đầu.

    Chuẩn hóa theo từng booster vì mỗi seed dừng sớm ở số vòng khác nhau.
    """
    gain = np.asarray(booster.feature_importance("gain"), dtype=float)
    if skip_rounds:
        gain = gain - np.asarray(booster.feature_importance("gain", iteration=skip_rounds), dtype=float)
    total = gain.sum()
    if total <= 0:
        raise ValueError(f"Booster không còn gain sau khi bỏ {skip_rounds} vòng đầu.")
    return {name: float(value) for name, value in zip(booster.feature_name(), gain / total)}


def _ranks(values: pd.Series) -> pd.Series:
    """Hạng 1 = lớn nhất; hòa thì xếp theo tên cột, giống src.shap_select."""
    order = sorted(values.index, key=lambda name: (-values[name], name))
    return pd.Series({name: rank for rank, name in enumerate(order, start=1)})


def build_ranking(
    shap_seeds: Sequence[Mapping[str, float]], gain_seeds: Sequence[Mapping[str, float]]
) -> pd.DataFrame:
    """Bảng hai thứ hạng (trung bình qua seed), xếp theo SHAP. rank_gap = hạng gain − hạng SHAP."""
    shap_mean = pd.DataFrame(shap_seeds).mean()
    gains = pd.DataFrame(gain_seeds)[list(shap_mean.index)]
    table = pd.DataFrame(
        {
            "shap_rank": _ranks(shap_mean),
            "gain_rank": _ranks(gains.mean()),
            "shap_share": shap_mean / shap_mean.sum(),
            "gain_share": gains.mean(),
            "gain_share_std": gains.std(ddof=1),
        }
    )
    table.insert(2, "rank_gap", table["gain_rank"] - table["shap_rank"])
    return table.sort_values("shap_rank").rename_axis("feature").reset_index()


def agreement(first: Mapping[str, float], second: Mapping[str, float]) -> dict[str, float]:
    """Tương quan hạng Spearman và Kendall giữa hai cách chấm điểm trên cùng tập cột."""
    names = list(first)
    a, b = [first[name] for name in names], [second[name] for name in names]
    return {"spearman": float(spearmanr(a, b).statistic), "kendall": float(kendalltau(a, b).statistic)}


def topk_overlap(table: pd.DataFrame, k_values: Sequence[int]) -> list[dict[str, Any]]:
    """Với mỗi k: số cột chung và các cột chỉ có ở một thứ hạng."""

    def top(column: str, k: int) -> list[str]:
        return list(table.loc[table[column] <= k].sort_values(column)["feature"])

    rows = []
    for k in k_values:
        by_shap, by_gain = top("shap_rank", k), top("gain_rank", k)
        rows.append(
            {
                "k": int(k),
                "n_common": len(set(by_shap) & set(by_gain)),
                "only_shap": [name for name in by_shap if name not in by_gain],
                "only_gain": [name for name in by_gain if name not in by_shap],
            }
        )
    return rows


def natural_shap(
    per_true_class: Mapping[str, Mapping[str, float]], class_counts: Mapping[str, int]
) -> dict[str, float]:
    """mean |SHAP| theo tỷ lệ lớp thật: trung bình theo lớp, trọng số là số dòng train của lớp."""
    total = sum(class_counts.values())
    features = next(iter(per_true_class.values()))
    return {
        name: float(sum(class_counts[c] * values[name] for c, values in per_true_class.items()) / total)
        for name in features
    }


def early_round_effect(
    boosters: Sequence[lgb.Booster], shap_seeds: Sequence[Mapping[str, float]], rounds: int
) -> dict[str, Any]:
    """Phần gain nằm ở `rounds` vòng đầu, và tương quan với SHAP trước/sau khi bỏ các vòng đó (từng seed)."""
    shares, before, after = [], [], []
    for booster, shap_values in zip(boosters, shap_seeds):
        early = np.sum(booster.feature_importance("gain", iteration=rounds))
        shares.append(float(early / np.sum(booster.feature_importance("gain"))))
        before.append(agreement(shap_values, gain_shares(booster))["spearman"])
        if booster.current_iteration() > rounds:
            after.append(agreement(shap_values, gain_shares(booster, skip_rounds=rounds))["spearman"])
    return {
        "rounds": rounds,
        "gain_share": _mean_std(shares),
        "spearman_all_rounds": _mean_std(before),
        "spearman_without_early_rounds": _mean_std(after) if after else None,
    }


def compare(
    shap_summary: Mapping[str, Any],
    boosters: Sequence[lgb.Booster],
    seeds: Sequence[int],
    class_counts: Mapping[str, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Bảng thứ hạng và báo cáo so sánh từ kết quả SHAP của B10 và các booster nguồn."""
    per_seed = [shap_summary["per_seed"][str(seed)] for seed in seeds]
    shap_seeds = [entry["mean_abs_shap"] for entry in per_seed]
    gain_seeds = [gain_shares(booster) for booster in boosters]
    table = build_ranking(shap_seeds, gain_seeds)
    indexed = table.set_index("feature")
    gain_mean = indexed["gain_share"].to_dict()
    natural = pd.DataFrame([natural_shap(e["per_true_class"], class_counts) for e in per_seed]).mean()
    report = {
        "agreement": agreement(indexed["shap_share"].to_dict(), gain_mean),
        "agreement_natural_class_mix": agreement(natural.to_dict(), gain_mean),
        "topk_overlap": topk_overlap(table, default_k_values(len(table))),
        "early_rounds": early_round_effect(boosters, shap_seeds, EARLY_ROUNDS),
    }
    return table, report


def run_gain_ranking(shap_run_dir: str | Path, *, project_root: str | Path | None = None) -> Path:
    """Chạy so sánh trên một run SHAP đã hoàn tất; trả về thư mục run."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    commit = require_clean_commit(root)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    seeds = _seeds(protocol)
    shap_dir = Path(shap_run_dir).resolve()
    shap_meta = require_val_run(shap_dir, protocol)
    if not shap_meta.get("lgbm_run"):
        raise SourceRunError(f"Run {shap_dir.name} không ghi run LightGBM nguồn (lgbm_run).")
    lgbm_dir = root / RUNS_DIR_NAME / "lgbm" / shap_meta["lgbm_run"]
    require_val_run(lgbm_dir, protocol)
    config = load_experiment_config(resolve_config_argument(DEFAULT_CONFIG_NAME, root))
    split = load_split(protocol, include_test=False, columns=config.features)
    boosters = load_lgbm_boosters(
        lgbm_dir, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
    )
    shap_summary = json.loads((shap_dir / "shap_summary.json").read_text(encoding="utf-8"))
    counts = np.bincount(split.y_train, minlength=len(split.class_names))
    class_counts = {name: int(count) for name, count in zip(split.class_names, counts)}

    details = {"shap_run": shap_dir.name, "lgbm_run": lgbm_dir.name, "seeds": list(seeds)}
    with analysis_run(root, RUN_NAME, commit, protocol, details) as run_dir:
        table, report = compare(shap_summary, boosters, seeds, class_counts)
        table.to_csv(run_dir / "ranking.csv", index=False)
        _write_json(run_dir / "comparison.json", report)
    _print_report(table, report, run_dir)
    return run_dir


def _print_report(table: pd.DataFrame, report: Mapping[str, Any], run_dir: Path) -> None:
    print("\n=== Thứ hạng TreeSHAP và gain (trung bình qua seed)")
    print(table.round(4).to_string(index=False))
    both, natural, early = (
        report["agreement"], report["agreement_natural_class_mix"], report["early_rounds"]
    )
    print(f"\nSpearman {both['spearman']:.4f} · Kendall {both['kendall']:.4f}")
    print(f"SHAP theo tỷ lệ lớp thật của train: Spearman với gain {natural['spearman']:.4f}")
    print(f"{early['rounds']} vòng đầu chiếm {early['gain_share']['mean']:.1%} tổng gain")
    if early["spearman_without_early_rounds"]:
        print(
            f"Spearman từng seed: {early['spearman_all_rounds']['mean']:.4f} khi tính mọi vòng, "
            f"{early['spearman_without_early_rounds']['mean']:.4f} khi bỏ các vòng đầu"
        )
    for row in report["topk_overlap"]:
        print(
            f"top-{row['k']}: chung {row['n_common']} · chỉ SHAP {', '.join(row['only_shap']) or '—'} "
            f"· chỉ gain {', '.join(row['only_gain']) or '—'}"
        )
    print(f"\nKết quả: {run_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(prog="python -m src.gain_ranking", description=__doc__.splitlines()[0])
    parser.add_argument("--shap-run", required=True, help="thư mục run của src.shap_select (B10)")
    args = parser.parse_args(argv)
    try:
        run_gain_ranking(args.shap_run)
    except (
        DirtyWorktreeError, ExperimentConfigError, ProtocolError, SourceRunError, FileNotFoundError, ValueError,
    ) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

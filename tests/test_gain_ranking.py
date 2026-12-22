"""Kiểm thử cho src/gain_ranking.py (B12) và phần dùng chung src/analysis_run.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import src.gain_ranking as gain_ranking
from src.analysis_run import SourceRunError, analysis_run, require_val_run
from src.experiment import DirtyWorktreeError, run_experiment
from src.gain_ranking import (
    agreement,
    build_ranking,
    gain_shares,
    natural_shap,
    run_gain_ranking,
    topk_overlap,
)
from src.protocol import load_protocol
from src.shap_select import run_shap_selection
from tests.conftest import git, write_yaml

FAST_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 20,
    "early_stopping_rounds": 5,
    "num_leaves": 7,
    "min_child_samples": 5,
    "learning_rate": 0.1,
    "n_jobs": 1,
}


class FakeBooster:
    """Booster giả: gain của A dồn vào vòng 1, gain của B đến ở các vòng sau."""

    def feature_name(self):
        return ["A", "B", "C"]

    def feature_importance(self, importance_type, iteration=None):
        assert importance_type == "gain"
        return [60.0, 0.0, 0.0] if iteration == 1 else [70.0, 30.0, 0.0]


# ---------- Hàm tính ----------


def test_gain_shares_sum_to_one_and_can_skip_early_rounds():
    assert gain_shares(FakeBooster()) == {"A": 0.7, "B": 0.3, "C": 0.0}
    assert gain_shares(FakeBooster(), skip_rounds=1) == {"A": 0.25, "B": 0.75, "C": 0.0}


def test_build_ranking_orders_by_shap_and_reports_signed_rank_gap():
    shap_seeds = [{"A": 5.0, "B": 3.0, "C": 2.0}, {"A": 5.0, "B": 3.0, "C": 2.0}]
    gain_seeds = [{"A": 0.1, "B": 0.6, "C": 0.3}, {"A": 0.1, "B": 0.8, "C": 0.1}]

    table = build_ranking(shap_seeds, gain_seeds).set_index("feature")

    assert list(table.index) == ["A", "B", "C"]
    assert list(table["shap_rank"]) == [1, 2, 3]
    assert list(table["gain_rank"]) == [3, 1, 2]
    assert list(table["rank_gap"]) == [2, -1, -1]  # dương: gain xếp thấp hơn SHAP
    assert table.loc["A", "shap_share"] == pytest.approx(0.5)
    assert table.loc["B", "gain_share"] == pytest.approx(0.7)
    assert table.loc["B", "gain_share_std"] == pytest.approx(0.1414, abs=1e-4)


def test_agreement_is_one_for_same_order_and_minus_one_for_reversed():
    values = {"A": 3.0, "B": 2.0, "C": 1.0}
    assert agreement(values, {"C": 1.0, "B": 5.0, "A": 9.0}) == pytest.approx(
        {"spearman": 1.0, "kendall": 1.0}
    )
    assert agreement(values, {"A": 1.0, "B": 2.0, "C": 3.0})["spearman"] == pytest.approx(-1.0)


def test_topk_overlap_lists_features_only_in_one_ranking():
    table = pd.DataFrame(
        {"feature": ["A", "B", "C"], "shap_rank": [1, 2, 3], "gain_rank": [3, 1, 2]}
    )
    assert topk_overlap(table, [2, 3]) == [
        {"k": 2, "n_common": 1, "only_shap": ["A"], "only_gain": ["C"]},
        {"k": 3, "n_common": 3, "only_shap": [], "only_gain": []},
    ]


def test_natural_shap_weights_true_classes_by_their_row_counts():
    per_true_class = {"Benign": {"A": 1.0, "B": 0.0}, "dos": {"A": 0.0, "B": 1.0}}
    assert natural_shap(per_true_class, {"Benign": 3, "dos": 1}) == {"A": 0.75, "B": 0.25}


# ---------- Run nguồn và hồ sơ run ----------


def _write_meta(run_dir: Path, **changes: Any) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"status": "completed", "evaluated_on": "val", "data": {}, **changes}
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run_dir


def test_require_val_run_rejects_test_failed_mismatched_and_missing_runs(git_project: Path, tmp_path: Path):
    protocol = load_protocol(git_project / "configs" / "protocol.yaml", root=git_project)
    data = {k: protocol.get(f"processed.{k}") for k in ("dataset_sha256", "split_sha256")}

    assert require_val_run(_write_meta(tmp_path / "ok", data=data), protocol)["status"] == "completed"
    with pytest.raises(SourceRunError, match="test"):
        require_val_run(_write_meta(tmp_path / "test", data=data, evaluated_on="test"), protocol)
    with pytest.raises(SourceRunError, match="failed"):
        require_val_run(_write_meta(tmp_path / "failed", data=data, status="failed"), protocol)
    with pytest.raises(SourceRunError, match="checksum"):
        require_val_run(_write_meta(tmp_path / "other", data={"dataset_sha256": "x"}), protocol)
    with pytest.raises(SourceRunError, match="meta.json"):
        require_val_run(tmp_path / "missing", protocol)


def test_analysis_run_records_failure_with_traceback(git_project: Path):
    protocol = load_protocol(git_project / "configs" / "protocol.yaml", root=git_project)
    with pytest.raises(RuntimeError, match="hỏng"):
        with analysis_run(git_project, "demo", "a" * 40, protocol, {}) as run_dir:
            raise RuntimeError("hỏng")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert "hỏng" in meta["error"]


# ---------- Đầu-cuối ----------


def test_run_gain_ranking_end_to_end(git_project: Path, capsys: pytest.CaptureFixture[str]):
    config = write_yaml(
        git_project / "configs" / "lgbm.yaml",
        {"model": "lgbm", "features": "all", "params": dict(FAST_LGBM_PARAMS)},
    )
    git(git_project, "add", "-A")
    git(git_project, "commit", "-q", "-m", "add lgbm config")
    lgbm_run = run_experiment(config, project_root=git_project)
    shap_run = run_shap_selection(
        config_path="lgbm", lgbm_run_dir=lgbm_run, max_per_class=25, k_values=[4], project_root=git_project
    )

    run_dir = run_gain_ranking(shap_run, project_root=git_project)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert (meta["status"], meta["evaluated_on"]) == ("completed", "val")
    assert (meta["shap_run"], meta["lgbm_run"]) == (shap_run.name, lgbm_run.name)
    table = pd.read_csv(run_dir / "ranking.csv")
    assert sorted(table["shap_rank"]) == sorted(table["gain_rank"]) == [1, 2, 3, 4]
    assert table["gain_share"].sum() == pytest.approx(1.0)
    report = json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
    assert -1.0 <= report["agreement"]["spearman"] <= 1.0
    assert report["topk_overlap"][-1]["n_common"] == 4
    assert 0.0 < report["early_rounds"]["gain_share"]["mean"] <= 1.0
    assert "Spearman" in capsys.readouterr().out

    (git_project / "uncommitted.txt").write_text("bẩn", encoding="utf-8")
    with pytest.raises(DirtyWorktreeError):
        run_gain_ranking(shap_run, project_root=git_project)


def test_cli_reports_missing_run_without_traceback(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise SourceRunError("không có run")

    monkeypatch.setattr(gain_ranking, "run_gain_ranking", fail)
    assert gain_ranking.main(["--shap-run", "runs/shap/x"]) == 1
    assert "không có run" in capsys.readouterr().err

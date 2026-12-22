import json

import pytest

import src.summarize as summarize
from src.evaluate import aggregate_seeds
from src.summarize import RunRecordError, load_runs, repeated_test_configs, render_tables, select_runs

CLASSES = ["Benign", "ransomware"]


def _seed_result(macro_f1, rare_recall):
    return {
        "macro_f1": macro_f1,
        "recall": {"Benign": 0.9, "ransomware": rare_recall},
        "train_seconds": 10.0,
        "infer_seconds": 0.5,
    }


def _write_run(root, run_id, *, model="lgbm", config=None, on="val", status="completed",
               n_features=33, scores=(0.78, 0.80), metrics=True):
    run_dir = root / "runs" / model / run_id
    run_dir.mkdir(parents=True)
    meta = {
        "run_id": run_id,
        "status": status,
        "commit": run_id.split("_")[2] + "0" * 33,
        "model": model,
        "config_file": config or f"configs/{model}.yaml",
        "features": [f"F{i}" for i in range(n_features)],
        "evaluated_on": on,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if metrics:
        summary = aggregate_seeds([_seed_result(score, score / 2) for score in scores])
        content = {"evaluated_on": on, "summary": summary}
        (run_dir / "metrics.json").write_text(json.dumps(content), encoding="utf-8")
    return run_dir


# ---------- Đọc runs/ ----------


def test_loads_only_completed_runs_with_metrics(tmp_path):
    _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa")
    _write_run(tmp_path, "20261221-1752_lgbm_aaaaaaa", status="failed", metrics=False)
    _write_run(tmp_path, "20261221-1753_lgbm_aaaaaaa", status="running")
    _write_run(tmp_path, "20261221-1754_lgbm_tune_aaaaaaa", metrics=False)  # run tinh chỉnh

    runs = load_runs(tmp_path / "runs")

    assert [run.run_id for run in runs] == ["20261221-1751_lgbm_aaaaaaa"]


def test_ignores_completed_runs_without_seed_summary(tmp_path):
    run_dir = _write_run(tmp_path, "20261220-2319_shap_aaaaaaa", model="shap", metrics=False)
    (run_dir / "metrics.json").write_text(json.dumps({"curve": []}), encoding="utf-8")

    assert load_runs(tmp_path / "runs") == ()


def test_corrupt_json_is_reported_with_its_path(tmp_path):
    run_dir = _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa")
    (run_dir / "metrics.json").write_text("{", encoding="utf-8")

    with pytest.raises(RunRecordError, match="metrics.json"):
        load_runs(tmp_path / "runs")


def test_missing_meta_field_is_reported(tmp_path):
    run_dir = _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa")
    (run_dir / "meta.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")

    with pytest.raises(RunRecordError, match="20261221-1751_lgbm_aaaaaaa"):
        load_runs(tmp_path / "runs")


def test_missing_runs_dir_is_reported(tmp_path):
    with pytest.raises(RunRecordError, match="Không có thư mục"):
        load_runs(tmp_path / "runs")


# ---------- Chọn và sắp xếp run ----------


@pytest.fixture
def mixed_runs(tmp_path):
    _write_run(tmp_path, "20261221-1747_rf_aaaaaaa", model="rf", scores=(0.77, 0.77))
    _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa", scores=(0.78, 0.80))
    _write_run(tmp_path, "20261221-1756_lgbm_aaaaaaa", n_features=8, config="configs/b11/lgbm_top8.yaml",
               scores=(0.99, 0.99))
    _write_run(tmp_path, "20261222-1000_lgbm_bbbbbbb", on="test", scores=(0.70, 0.72))
    return load_runs(tmp_path / "runs")


def test_filters_by_evaluated_set(mixed_runs):
    assert [run.run_id for run in select_runs(mixed_runs, evaluated_on="test")] == [
        "20261222-1000_lgbm_bbbbbbb"
    ]


def test_sorts_by_feature_count_then_macro_f1(mixed_runs):
    selected = select_runs(mixed_runs, commits=["aaaaaaa"])

    assert [run.run_id for run in selected] == [
        "20261221-1751_lgbm_aaaaaaa",
        "20261221-1747_rf_aaaaaaa",
        "20261221-1756_lgbm_aaaaaaa",
    ]


def test_filters_by_run_id(mixed_runs):
    selected = select_runs(mixed_runs, run_ids=["20261221-1747_rf_aaaaaaa"])

    assert [run.model for run in selected] == ["rf"]


def test_unknown_run_id_is_refused(mixed_runs):
    with pytest.raises(RunRecordError, match="khong_co"):
        select_runs(mixed_runs, run_ids=["khong_co"])


# ---------- Bảng Markdown ----------


def test_tables_show_mean_and_sample_std_with_decimal_comma(mixed_runs):
    text = render_tables(select_runs(mixed_runs, evaluated_on="test"))

    # 0,70 và 0,72: trung bình 0,71, độ lệch chuẩn mẫu (ddof=1) 0,0141
    assert "0,7100 ± 0,0141" in text
    assert "10,0 ± 0,0" in text and "0,50 ± 0,00" in text
    assert "35,5 ± 0,7" in text  # recall ransomware, đơn vị %
    assert "| test | lgbm | 33 | `configs/lgbm.yaml` |" in text
    assert "`20261222-1000_lgbm_bbbbbbb`" in text


def test_single_seed_has_no_std(tmp_path):
    _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa", scores=(0.78,))

    assert "0,7800 ± —" in render_tables(load_runs(tmp_path / "runs"))


def test_runs_with_different_classes_are_refused(tmp_path):
    _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa")
    run_dir = _write_run(tmp_path, "20261221-1752_rf_aaaaaaa", model="rf")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    recall = {"Benign": metrics["summary"]["recall"]["Benign"]}
    broken = {**metrics, "summary": {**metrics["summary"], "recall": recall}}
    (run_dir / "metrics.json").write_text(json.dumps(broken), encoding="utf-8")

    with pytest.raises(RunRecordError, match="khác tập lớp"):
        render_tables(load_runs(tmp_path / "runs"))


# ---------- Quy tắc test một lần ----------


def test_repeated_test_configs_are_detected(tmp_path):
    _write_run(tmp_path, "20261222-1000_lgbm_bbbbbbb", on="test")
    _write_run(tmp_path, "20261222-1100_lgbm_bbbbbbb", on="test")
    _write_run(tmp_path, "20261222-1200_rf_bbbbbbb", model="rf", on="test")
    _write_run(tmp_path, "20261221-1200_rf_bbbbbbb", model="rf")

    assert repeated_test_configs(load_runs(tmp_path / "runs")) == ("configs/lgbm.yaml",)


# ---------- CLI ----------


def test_cli_prints_tables(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(summarize, "PROJECT_ROOT", tmp_path)
    _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa")

    assert summarize.main(["--on", "val"]) == 0
    assert "20261221-1751_lgbm_aaaaaaa" in capsys.readouterr().out


def test_cli_warns_about_repeated_test_runs(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(summarize, "PROJECT_ROOT", tmp_path)
    _write_run(tmp_path, "20261222-1000_lgbm_bbbbbbb", on="test")
    _write_run(tmp_path, "20261222-1100_lgbm_bbbbbbb", on="test")

    assert summarize.main(["--on", "test"]) == 0
    assert "nhiều hơn một lần" in capsys.readouterr().err


def test_cli_fails_when_nothing_matches(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(summarize, "PROJECT_ROOT", tmp_path)
    _write_run(tmp_path, "20261221-1751_lgbm_aaaaaaa")

    assert summarize.main(["--on", "test"]) == 1
    assert "Không có run nào" in capsys.readouterr().err

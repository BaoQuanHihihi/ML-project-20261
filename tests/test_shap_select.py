"""Kiểm thử đơn vị và tích hợp cho src/shap_select.py (B10 — TreeSHAP & đường cong top-k)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import shap
from scipy.stats import spearmanr

import src.shap_select as shap_select
from src.data import load_split
from src.experiment import (
    DirtyWorktreeError,
    ExperimentConfigError,
    load_experiment_config,
    run_experiment,
)
from src.models.lgbm import MODEL_FILE, LightGBMModel
from src.protocol import PROJECT_ROOT, load_protocol
from src.shap_select import (
    FINGERPRINT_COLUMNS,
    TCP_FLAG_COLUMNS,
    aggregate_shap_rankings,
    compute_shap_for_booster,
    default_k_values,
    evaluate_k_curve,
    load_lgbm_boosters,
    normalize_shap_values,
    run_shap_selection,
    sample_balanced_train,
    validate_k_values,
)
from tests.conftest import git, update_protocol, write_yaml

FAST_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 20,
    "early_stopping_rounds": 5,
    "num_leaves": 7,
    "min_child_samples": 5,
    "learning_rate": 0.1,
    "n_jobs": 1,
}


def _shap_runs(root: Path) -> list[Path]:
    shap_dir = root / "runs" / "shap"
    return sorted(shap_dir.iterdir()) if shap_dir.exists() else []


def _add_committed_lgbm_configs(root: Path) -> tuple[Path, Path]:
    """Thêm config LightGBM đầy đủ (4 cột) và tập con (3 cột) rồi commit."""
    full_cfg = write_yaml(
        root / "configs" / "lgbm.yaml",
        {"model": "lgbm", "features": "all", "params": dict(FAST_LGBM_PARAMS)},
    )
    sub_cfg = write_yaml(
        root / "configs" / "lgbm_sub3.yaml",
        {
            "model": "lgbm",
            "features": ["IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS"],
            "params": dict(FAST_LGBM_PARAMS),
        },
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "add lgbm configs")
    return full_cfg, sub_cfg


# ---------- Test 1: Lấy mẫu cân bằng theo lớp trên train ----------


def test_sample_balanced_train_caps_large_classes_keeps_rare_and_is_reproducible():
    rng = np.random.default_rng(7)
    counts_in = {0: 100, 1: 60, 2: 15}
    y = np.concatenate([np.full(n, cls, dtype=np.int64) for cls, n in counts_in.items()])
    X = pd.DataFrame(
        {
            "row_key": np.arange(len(y), dtype=np.int64),
            "val": rng.normal(size=len(y)),
        }
    )

    X_s1, y_s1, counts1 = sample_balanced_train(X, y, max_per_class=30, seed=42)
    X_s2, y_s2, counts2 = sample_balanced_train(X, y, max_per_class=30, seed=42)

    # Lớp lớn bị chặn đúng 30, lớp hiếm giữ nguyên 100% (15 dòng)
    assert counts1 == {0: 30, 1: 30, 2: 15}
    assert counts2 == counts1
    assert len(X_s1) == 75
    assert len(y_s1) == 75
    assert np.bincount(y_s1, minlength=3).tolist() == [30, 30, 15]

    # Mọi dòng đều thuộc X_train gốc, không trùng lặp và khớp nhãn gốc
    sampled_keys = X_s1["row_key"].to_numpy()
    assert len(np.unique(sampled_keys)) == len(sampled_keys)
    assert np.array_equal(y_s1, y[sampled_keys])
    assert np.allclose(X_s1["val"].to_numpy(), X.loc[sampled_keys, "val"].to_numpy())

    # Cùng seed cho kết quả y hệt
    pd.testing.assert_frame_equal(X_s1, X_s2)
    assert np.array_equal(y_s1, y_s2)

    # Từ chối max_per_class và sample_seed không hợp lệ
    for bad in (0, -5, True):
        with pytest.raises(ValueError):
            sample_balanced_train(X, y, max_per_class=bad, seed=42)
    for bad_seed in (-1, True, False):
        with pytest.raises(ValueError, match="sample_seed"):
            sample_balanced_train(X, y, max_per_class=30, seed=bad_seed)


# ---------- Test 2: Chuẩn hóa mảng SHAP 3D / list và kiểm tra lỗi ----------


def test_normalize_shap_values_handles_3d_array_list_and_rejects_bad_shape_or_nan():
    n_samples, n_features, n_classes = 5, 4, 3
    rng = np.random.default_rng(1)
    arr3d = rng.normal(size=(n_samples, n_features, n_classes))
    list_format = [arr3d[:, :, c].copy() for c in range(n_classes)]

    out_from_3d = normalize_shap_values(
        arr3d, n_samples=n_samples, n_features=n_features, n_classes=n_classes
    )
    out_from_list = normalize_shap_values(
        list_format, n_samples=n_samples, n_features=n_features, n_classes=n_classes
    )

    assert out_from_3d.shape == (n_samples, n_features, n_classes)
    assert out_from_list.shape == (n_samples, n_features, n_classes)
    assert np.allclose(out_from_3d, arr3d)
    assert np.allclose(out_from_list, arr3d)

    # Sai kích thước (2D, hoán vị trục, thiếu lớp, phần tử list lệch shape)
    bad_inputs = [
        np.zeros((n_samples, n_features)),
        np.zeros((n_samples, n_classes, n_features)),
        np.zeros((n_samples + 1, n_features, n_classes)),
        list_format[:-1],
        [np.zeros((n_samples, n_features + 1)) for _ in range(n_classes)],
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            normalize_shap_values(
                bad, n_samples=n_samples, n_features=n_features, n_classes=n_classes
            )

    # Chứa NaN hoặc Inf
    with_nan = arr3d.copy()
    with_nan[0, 1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN|vô cực"):
        normalize_shap_values(
            with_nan, n_samples=n_samples, n_features=n_features, n_classes=n_classes
        )

    with_inf = [m.copy() for m in list_format]
    with_inf[1][2, 0] = np.inf
    with pytest.raises(ValueError, match="NaN|vô cực"):
        normalize_shap_values(
            with_inf, n_samples=n_samples, n_features=n_features, n_classes=n_classes
        )


# ---------- Test 3: TreeSHAP, cộng tính, tính tay per_true_class & macro ----------


def test_compute_shap_for_booster_checks_feature_names_additivity_and_ranks_signal_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rng = np.random.default_rng(123)
    n_train, n_val = 240, 90
    class_names = ("cls_a", "cls_b", "cls_c")
    y_train = np.repeat(np.arange(3, dtype=np.int64), n_train // 3)
    y_val = np.repeat(np.arange(3, dtype=np.int64), n_val // 3)

    X_train = pd.DataFrame(
        {
            "signal": y_train * 10.0 + rng.normal(0.0, 0.3, size=n_train),
            "noise_1": rng.normal(size=n_train),
            "noise_2": rng.normal(size=n_train),
        }
    )
    X_val = pd.DataFrame(
        {
            "signal": y_val * 10.0 + rng.normal(0.0, 0.3, size=n_val),
            "noise_1": rng.normal(size=n_val),
            "noise_2": rng.normal(size=n_val),
        }
    )

    model = LightGBMModel(FAST_LGBM_PARAMS, seed=0)
    model.fit(X_train, y_train, X_val, y_val)
    model.save(tmp_path)
    booster = lgb.Booster(model_file=str(tmp_path / MODEL_FILE))

    X_sample = X_train.iloc[:45].reset_index(drop=True)
    y_sample = y_train[:45]
    result = compute_shap_for_booster(booster, X_sample, y_sample, class_names)

    # Cột tín hiệu phải đứng hạng 1 theo mean_abs_shap
    scores = result["mean_abs_shap"]
    assert scores["signal"] > scores["noise_1"]
    assert scores["signal"] > scores["noise_2"]
    assert max(scores, key=scores.get) == "signal"

    # Kiểm tra cộng tính trực tiếp: sv.sum(axis=1) + pred_contrib_bias == raw_score (không dùng expected_value)
    explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")
    sv = normalize_shap_values(
        explainer.shap_values(X_sample),
        n_samples=len(X_sample),
        n_features=len(X_sample.columns),
        n_classes=len(class_names),
    )
    pred_contrib = np.asarray(booster.predict(X_sample, pred_contrib=True), dtype=np.float64)
    bias = pred_contrib.reshape(len(X_sample), len(class_names), len(X_sample.columns) + 1)[:, :, -1]
    raw_scores = np.asarray(booster.predict(X_sample, raw_score=True), dtype=np.float64)
    assert np.allclose(sv.sum(axis=1) + bias, raw_scores, atol=1e-6)
    assert result["additivity_max_abs_error"] < 1e-6

    # Đủ mọi lớp trong per_output_class và per_true_class
    assert set(result["per_output_class"]) == set(class_names)
    assert set(result["per_true_class"]) == set(class_names)

    # Từ chối tên/thứ tự cột của X_sample không khớp booster.feature_name()
    with pytest.raises(ValueError, match="cột|booster"):
        compute_shap_for_booster(
            booster, X_sample[["noise_1", "signal", "noise_2"]], y_sample, class_names
        )
    with pytest.raises(ValueError, match="cột|booster"):
        compute_shap_for_booster(
            booster, X_sample.rename(columns={"noise_2": "other"}), y_sample, class_names
        )

    # Kiểm tra tay giá trị per_true_class và macro_class_mean_abs_shap trên ví dụ nhỏ tính tay
    # N = 3 mẫu, F = 2 đặc trưng (f0, f1), K = 3 lớp (c0, c1, c2); lớp c2 có 0 mẫu trong y_tiny
    sv_tiny = np.array(
        [
            # mẫu 0 (y=0): f0=[1, -2, 3], f1=[0, 4, -2]
            [[1.0, -2.0, 3.0], [0.0, 4.0, -2.0]],
            # mẫu 1 (y=0): f0=[-3, 0, 3], f1=[6, -6, 0]
            [[-3.0, 0.0, 3.0], [6.0, -6.0, 0.0]],
            # mẫu 2 (y=1): f0=[9, -3, 0], f1=[-3, -3, -3]
            [[9.0, -3.0, 0.0], [-3.0, -3.0, -3.0]],
        ],
        dtype=np.float64,
    )
    y_tiny = np.array([0, 0, 1], dtype=np.int64)
    X_tiny = pd.DataFrame({"f0": [1.0, 2.0, 3.0], "f1": [4.0, 5.0, 6.0]})
    tiny_classes = ("c0", "c1", "c2")

    class _StubBooster:
        def feature_name(self) -> list[str]:
            return ["f0", "f1"]

        def predict(self, X: pd.DataFrame, *, pred_contrib: bool = False, raw_score: bool = False):
            n = len(X)
            if pred_contrib:
                # K=3, F+1=3; đặt bias = [0.5, -0.5, 1.0]
                out = np.zeros((n, 3, 3), dtype=np.float64)
                out[:, :, -1] = np.array([0.5, -0.5, 1.0])
                return out.reshape(n, -1)
            if raw_score:
                return sv_tiny[:n].sum(axis=1) + np.array([0.5, -0.5, 1.0])
            raise AssertionError("Không mong đợi gọi predict không có cờ")

    class _StubExplainer:
        def __init__(self, _booster, feature_perturbation: str = "tree_path_dependent"):
            assert feature_perturbation == "tree_path_dependent"

        def shap_values(self, _X: pd.DataFrame) -> np.ndarray:
            return sv_tiny

    monkeypatch.setattr(shap_select.shap, "TreeExplainer", _StubExplainer)
    tiny_res = compute_shap_for_booster(_StubBooster(), X_tiny, y_tiny, tiny_classes)

    # Tính tay:
    # |sv_tiny|:
    #   mẫu 0 (y=0): f0=[1, 2, 3] (tổng=6), f1=[0, 4, 2] (tổng=6)
    #   mẫu 1 (y=0): f0=[3, 0, 3] (tổng=6), f1=[6, 6, 0] (tổng=12)
    #   mẫu 2 (y=1): f0=[9, 3, 0] (tổng=12), f1=[3, 3, 3] (tổng=9)
    # mean_abs_shap:
    #   f0 = (6 + 6 + 12) / 9 = 24 / 9 = 8/3
    #   f1 = (6 + 12 + 9) / 9 = 27 / 9 = 3.0
    # per_true_class:
    #   c0 (mẫu 0, 1 -> 2*3=6 phần tử): f0 = (6+6)/6 = 2.0; f1 = (6+12)/6 = 3.0
    #   c1 (mẫu 2    -> 1*3=3 phần tử): f0 = 12/3 = 4.0;    f1 = 9/3 = 3.0
    #   c2 (0 mẫu): không NaN (= 0.0)
    # macro_class_mean_abs_shap (trung bình trên các lớp có mặt: c0 và c1):
    #   f0 = (2.0 + 4.0) / 2 = 3.0
    #   f1 = (3.0 + 3.0) / 2 = 3.0
    assert tiny_res["mean_abs_shap"]["f0"] == pytest.approx(24.0 / 9.0, abs=1e-12)
    assert tiny_res["mean_abs_shap"]["f1"] == pytest.approx(3.0, abs=1e-12)
    assert tiny_res["per_true_class"]["c0"]["f0"] == pytest.approx(2.0, abs=1e-12)
    assert tiny_res["per_true_class"]["c0"]["f1"] == pytest.approx(3.0, abs=1e-12)
    assert tiny_res["per_true_class"]["c1"]["f0"] == pytest.approx(4.0, abs=1e-12)
    assert tiny_res["per_true_class"]["c1"]["f1"] == pytest.approx(3.0, abs=1e-12)
    assert tiny_res["per_true_class"]["c2"]["f0"] == pytest.approx(0.0, abs=1e-12)
    assert tiny_res["per_true_class"]["c2"]["f1"] == pytest.approx(0.0, abs=1e-12)
    assert tiny_res["macro_class_mean_abs_shap"]["f0"] == pytest.approx(3.0, abs=1e-12)
    assert tiny_res["macro_class_mean_abs_shap"]["f1"] == pytest.approx(3.0, abs=1e-12)
    # per_output_class:
    #   c0: f0 = (1+3+9)/3 = 13/3, f1 = (0+6+3)/3 = 3.0
    assert tiny_res["per_output_class"]["c0"]["f0"] == pytest.approx(13.0 / 3.0, abs=1e-12)
    assert tiny_res["per_output_class"]["c0"]["f1"] == pytest.approx(3.0, abs=1e-12)


def test_compute_shap_for_booster_rejects_additivity_violation(monkeypatch: pytest.MonkeyPatch):
    """Từ chối khi sv.sum(axis=1) + pred_contrib_bias lệch raw_score vượt ngưỡng hoặc không hữu hạn."""
    sv_stub = np.array(
        [
            [[1.0, -1.0, 0.5], [0.5, 0.5, -0.5]],
            [[0.0, 2.0, -1.0], [1.0, -0.5, 0.25]],
        ],
        dtype=np.float64,
    )
    bias_vec = np.array([0.2, -0.1, 0.3], dtype=np.float64)
    X_tiny = pd.DataFrame({"f0": [1.0, 2.0], "f1": [3.0, 4.0]})
    y_tiny = np.array([0, 1], dtype=np.int64)
    tiny_classes = ("c0", "c1", "c2")

    class _StubExplainer:
        def __init__(self, _booster, feature_perturbation: str = "tree_path_dependent"):
            pass

        def shap_values(self, _X: pd.DataFrame) -> np.ndarray:
            return sv_stub

    monkeypatch.setattr(shap_select.shap, "TreeExplainer", _StubExplainer)

    def _make_booster(raw_offset: np.ndarray):
        class _BadBooster:
            def feature_name(self) -> list[str]:
                return ["f0", "f1"]

            def predict(self, X: pd.DataFrame, *, pred_contrib: bool = False, raw_score: bool = False):
                n = len(X)
                if pred_contrib:
                    out = np.zeros((n, 3, 3), dtype=np.float64)
                    out[:, :, -1] = bias_vec
                    return out.reshape(n, -1)
                if raw_score:
                    return sv_stub[:n].sum(axis=1) + bias_vec + raw_offset
                raise AssertionError("Không mong đợi gọi predict không có cờ")

        return _BadBooster()

    # Sai số vượt ngưỡng (0.05 > atol=1e-4)
    with pytest.raises(ValueError, match="cộng tính"):
        compute_shap_for_booster(_make_booster(np.array(0.05)), X_tiny, y_tiny, tiny_classes)

    # raw_score chứa NaN (không hữu hạn)
    with pytest.raises(ValueError, match="cộng tính"):
        compute_shap_for_booster(_make_booster(np.array(np.nan)), X_tiny, y_tiny, tiny_classes)


# ---------- Test 4: Tổng hợp bảng xếp hạng qua nhiều seed ----------


def test_aggregate_shap_rankings_reports_mean_std_spearman_and_special_groups():
    features = [*FINGERPRINT_COLUMNS, *TCP_FLAG_COLUMNS, "IN_BYTES", "OUT_BYTES"]
    classes = ("Benign", "ddos")

    seed_mean = [
        {f: float(len(features) - i) for i, f in enumerate(features)},
        {f: float(len(features) - i) + 0.2 for i, f in enumerate(features)},
        {
            **{f: float(len(features) - i) for i, f in enumerate(features)},
            "IN_BYTES": 1.0,
            "OUT_BYTES": 2.0,
        },
    ]
    seed_macro = [
        {f: float(i + 1) * 0.5 for i, f in enumerate(features)},
        {f: float(i + 1) * 0.5 + 0.1 for i, f in enumerate(features)},
        {f: float(i + 1) * 0.5 + 0.2 for i, f in enumerate(features)},
    ]
    per_seed = [
        {
            "mean_abs_shap": m,
            "macro_class_mean_abs_shap": mc,
            "per_output_class": {c: dict(m) for c in classes},
            "per_true_class": {c: dict(mc) for c in classes},
        }
        for m, mc in zip(seed_mean, seed_macro)
    ]

    agg = aggregate_shap_rankings(per_seed, features, classes)
    ranking = agg["ranking"]
    assert len(ranking) == len(features)
    assert ranking[0]["feature"] == FINGERPRINT_COLUMNS[0]
    assert ranking[0]["rank"] == 1

    # Kiểm tra mean ± std (ddof=1) cho một cột cụ thể
    by_feat = {row["feature"]: row for row in ranking}
    expected_in_vals = [seed_mean[s]["IN_BYTES"] for s in range(3)]
    assert by_feat["IN_BYTES"]["mean_abs_shap"] == pytest.approx(np.mean(expected_in_vals))
    assert by_feat["IN_BYTES"]["mean_abs_shap_std"] == pytest.approx(np.std(expected_in_vals, ddof=1))

    expected_macro_vals = [seed_macro[s]["MIN_TTL"] for s in range(3)]
    assert by_feat["MIN_TTL"]["macro_class_mean_abs_shap"] == pytest.approx(np.mean(expected_macro_vals))
    assert by_feat["MIN_TTL"]["macro_class_mean_abs_shap_std"] == pytest.approx(
        np.std(expected_macro_vals, ddof=1)
    )

    # Tương quan hạng Spearman giữa 3 cặp seed
    sp = agg["seed_rank_spearman"]
    assert sp["n_pairs"] == 3
    v0 = [seed_mean[0][f] for f in features]
    v1 = [seed_mean[1][f] for f in features]
    v2 = [seed_mean[2][f] for f in features]
    expected_rhos = [
        float(spearmanr(v0, v1).statistic),
        float(spearmanr(v0, v2).statistic),
        float(spearmanr(v1, v2).statistic),
    ]
    assert sp["mean"] == pytest.approx(np.mean(expected_rhos), abs=1e-12)
    assert sp["min"] == pytest.approx(np.min(expected_rhos), abs=1e-12)
    assert sp["max"] == pytest.approx(1.0, abs=1e-12)

    # Trích xuất thứ hạng 4 cột dấu vân tay & 3 cột cờ TCP
    fp_group = agg["special_groups"]["fingerprint"]
    tcp_group = agg["special_groups"]["tcp_flags"]
    assert set(fp_group["ranks"]) == set(FINGERPRINT_COLUMNS)
    assert fp_group["missing_columns"] == []
    assert set(tcp_group["ranks"]) == set(TCP_FLAG_COLUMNS)
    assert tcp_group["missing_columns"] == []
    for col in FINGERPRINT_COLUMNS:
        assert fp_group["ranks"][col] == by_feat[col]["rank"]
    for col in TCP_FLAG_COLUMNS:
        assert tcp_group["ranks"][col] == by_feat[col]["rank"]


# ---------- Test 5: default_k_values & validate_k_values ----------


def test_default_and_validate_k_values():
    assert default_k_values(33) == (3, 5, 8, 10, 12, 15, 18, 20, 25, 33)
    assert default_k_values(29) == (3, 5, 8, 10, 12, 15, 18, 20, 25, 29)
    assert default_k_values(4) == (3, 4)
    assert default_k_values(2) == (2,)

    assert validate_k_values([10, 3, 5], 29) == (3, 5, 10)
    assert validate_k_values([4], 4) == (4,)

    for bad in ([], [0], [-1], [True], [2, 2], [5]):
        with pytest.raises(ValueError):
            validate_k_values(bad, 4)


# ---------- Test 6: load_lgbm_boosters từ chối run lệch cấu hình / checksum ----------


def test_load_lgbm_boosters_rejects_mismatched_run(git_project: Path, tmp_path: Path):
    lgbm_cfg_path, _ = _add_committed_lgbm_configs(git_project)
    valid_run = run_experiment(lgbm_cfg_path, project_root=git_project)

    protocol = load_protocol(git_project / "configs" / "protocol.yaml", root=git_project)
    config = load_experiment_config(lgbm_cfg_path)
    split = load_split(protocol, include_test=False, columns=config.features)
    seeds = tuple(protocol.require("seeds")["seeds"])

    # Run hợp lệ nạp thành công
    boosters = load_lgbm_boosters(
        valid_run, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
    )
    assert len(boosters) == len(seeds)
    assert all(isinstance(b, lgb.Booster) for b in boosters)

    def _clone_run(name: str) -> Path:
        dest = tmp_path / name
        shutil.copytree(valid_run, dest)
        return dest

    def _mutate_meta(run_copy: Path, **changes: Any) -> None:
        meta_path = run_copy / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.update(changes)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. status != completed
    r_status = _clone_run("bad_status")
    _mutate_meta(r_status, status="failed")
    with pytest.raises(ValueError, match="hoàn tất|status"):
        load_lgbm_boosters(
            r_status, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
        )

    # 2. model != lgbm
    r_model = _clone_run("bad_model")
    _mutate_meta(r_model, model="rf")
    with pytest.raises(ValueError, match="lgbm"):
        load_lgbm_boosters(
            r_model, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
        )

    # 3. checksum data lệch
    r_data = _clone_run("bad_data")
    meta = json.loads((r_data / "meta.json").read_text(encoding="utf-8"))
    meta["data"]["dataset_sha256"] = "0" * 64
    (r_data / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_lgbm_boosters(
            r_data, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
        )

    # 4. seeds lệch
    r_seeds = _clone_run("bad_seeds")
    _mutate_meta(r_seeds, seeds=[0])
    with pytest.raises(ValueError, match="seed"):
        load_lgbm_boosters(
            r_seeds, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
        )

    # 5. features lệch (vd run 3 cột vs config 4 cột)
    r_feats = _clone_run("bad_features")
    _mutate_meta(r_feats, features=list(split.feature_names[:3]))
    with pytest.raises(ValueError, match="đặc trưng"):
        load_lgbm_boosters(
            r_feats, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
        )

    # 6. config.yaml params lệch
    r_params = _clone_run("bad_params")
    write_yaml(
        r_params / "config.yaml",
        {
            "model": "lgbm",
            "features": "all",
            "params": {**FAST_LGBM_PARAMS, "num_leaves": 15},
        },
    )
    with pytest.raises(ValueError, match="tham số|params"):
        load_lgbm_boosters(
            r_params, protocol=protocol, config=config, seeds=seeds, feature_names=split.feature_names
        )


# ---------- Test 7: evaluate_k_curve giữ thứ tự hạng & ghi thông tin vòng lặp ----------


def test_evaluate_k_curve_preserves_rank_order_and_records_iteration_info(
    ready_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    protocol = load_protocol(ready_project / "configs" / "protocol.yaml", root=ready_project)
    split = load_split(protocol, include_test=False)

    # Cố tình đảo thứ tự đặc trưng khác thứ tự gốc của split để kiểm chứng bảo toàn thứ tự hạng SHAP
    ranked_features = list(reversed(split.feature_names))
    assert ranked_features != list(split.feature_names)

    seen_columns: list[tuple[list[str], list[str]]] = []
    orig_fit = LightGBMModel.fit

    def _spy_fit(self, X_train, y_train, X_val, y_val):
        seen_columns.append((list(X_train.columns), list(X_val.columns)))
        return orig_fit(self, X_train, y_train, X_val, y_val)

    monkeypatch.setattr(LightGBMModel, "fit", _spy_fit)

    # n_estimators=2 với early_stopping_rounds=5 chắc chắn chạm trần trên mọi seed
    cap_params = {**FAST_LGBM_PARAMS, "n_estimators": 2, "early_stopping_rounds": 5}
    progress_path = tmp_path / "k_curve.jsonl"
    curve = evaluate_k_curve(
        split,
        ranked_features,
        [2, 4],
        cap_params,
        [0, 1],
        progress_path=progress_path,
    )

    assert [entry["k"] for entry in curve] == [2, 4]
    assert curve[0]["features"] == ranked_features[:2]
    assert curve[1]["features"] == ranked_features[:4]

    # Xác nhận cột truyền vào model.fit đúng thứ tự hạng TreeSHAP giảm dần
    assert seen_columns[0] == (ranked_features[:2], ranked_features[:2])
    assert seen_columns[1] == (ranked_features[:2], ranked_features[:2])
    assert seen_columns[2] == (ranked_features[:4], ranked_features[:4])
    assert seen_columns[3] == (ranked_features[:4], ranked_features[:4])

    for entry in curve:
        assert entry["summary"]["n_seeds_hit_cap"] == 2
        assert entry["summary"]["best_iteration"]["mean"] >= 1
        assert entry["summary"]["best_iteration"]["std"] is not None
        for seed_key in ("0", "1"):
            seed_res = entry["per_seed"][seed_key]
            assert isinstance(seed_res["best_iteration"], int) and seed_res["best_iteration"] >= 1
            assert seed_res["hit_n_estimators"] is True

    # Kiểm tra file tiến độ k_curve.jsonl
    lines = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines()]
    assert [line["k"] for line in lines] == [2, 4]


# ---------- Test 8: Tích hợp đầu-cuối run_shap_selection trên git_project ----------


def test_run_shap_selection_end_to_end_on_git_project(
    git_project: Path, monkeypatch: pytest.MonkeyPatch
):
    lgbm_cfg_path, sub3_cfg_path = _add_committed_lgbm_configs(git_project)

    # 8a. Từ chối khi git bẩn (không tạo thư mục rác)
    dirty_file = git_project / "uncommitted.txt"
    dirty_file.write_text("bẩn", encoding="utf-8")
    with pytest.raises(DirtyWorktreeError):
        run_shap_selection(config_path="lgbm", project_root=git_project)
    assert _shap_runs(git_project) == []
    dirty_file.unlink()

    # 8b. Từ chối khi --config chưa commit (nằm ngoài repo hoặc trong thư mục bị gitignore)
    untracked_cfg = write_yaml(
        git_project / "runs" / "uncommitted_lgbm.yaml",
        {"model": "lgbm", "features": "all", "params": dict(FAST_LGBM_PARAMS)},
    )
    with pytest.raises(ExperimentConfigError):
        run_shap_selection(config_path=untracked_cfg, project_root=git_project)
    assert _shap_runs(git_project) == []

    # 8c. Từ chối khi config không phải lgbm, k_values hoặc sample_seed không hợp lệ (không tạo thư mục rác)
    with pytest.raises(ExperimentConfigError, match="lgbm"):
        run_shap_selection(config_path="fake", project_root=git_project)
    with pytest.raises(ValueError):
        run_shap_selection(config_path="lgbm", k_values=[99], project_root=git_project)
    for bad_seed in (-1, True, False):
        with pytest.raises(ValueError, match="sample_seed"):
            run_shap_selection(config_path="lgbm", sample_seed=bad_seed, project_root=git_project)
    assert _shap_runs(git_project) == []

    # 8d. Chế độ tự train LightGBM (dùng default_k_values(4) == (3, 4))
    run_self = run_shap_selection(
        config_path="lgbm", max_per_class=25, sample_seed=42, project_root=git_project
    )
    meta_self = json.loads((run_self / "meta.json").read_text(encoding="utf-8"))
    assert meta_self["status"] == "completed"
    assert meta_self["evaluated_on"] == "val"
    assert meta_self["lgbm_run"] is None
    assert meta_self["k_values"] == [3, 4]
    assert meta_self["n_shap_samples"] == sum(meta_self["sample_counts_per_class"].values())
    assert set(meta_self["sample_counts_per_class"]) == {"Benign", "ddos", "ransomware"}
    assert meta_self["max_additivity_error"] < 1e-4

    expected_files = (
        "meta.json",
        "config.yaml",
        "shap_ranking.csv",
        "shap_summary.json",
        "shap_bar.png",
        "k_curve.csv",
        "k_curve.json",
        "k_curve.jsonl",
        "macro_f1_vs_k.png",
    )
    for filename in expected_files:
        file_path = run_self / filename
        assert file_path.exists() and file_path.stat().st_size > 0, f"Thiếu hoặc rỗng: {filename}"

    ranking_df = pd.read_csv(run_self / "shap_ranking.csv")
    assert len(ranking_df) == 4
    curve_df = pd.read_csv(run_self / "k_curve.csv")
    assert curve_df["k"].tolist() == [3, 4]

    # 8e. Chế độ nạp --lgbm-run từ run src.experiment lgbm có sẵn
    lgbm_run = run_experiment(lgbm_cfg_path, project_root=git_project)
    run_reused = run_shap_selection(
        config_path="lgbm",
        lgbm_run_dir=lgbm_run,
        max_per_class=25,
        k_values=[2, 4],
        project_root=git_project,
    )
    meta_reused = json.loads((run_reused / "meta.json").read_text(encoding="utf-8"))
    assert meta_reused["status"] == "completed"
    assert meta_reused["lgbm_run"] == lgbm_run.name
    assert meta_reused["k_values"] == [2, 4]

    # 8f. Chế độ --config chọn tập con 3 cột
    run_sub3 = run_shap_selection(
        config_path=sub3_cfg_path, max_per_class=25, project_root=git_project
    )
    meta_sub3 = json.loads((run_sub3 / "meta.json").read_text(encoding="utf-8"))
    assert meta_sub3["status"] == "completed"
    assert len(meta_sub3["features"]) == 3
    assert meta_sub3["k_values"] == [3]
    assert len(pd.read_csv(run_sub3 / "shap_ranking.csv")) == 3

    # 8g. Chống rò rỉ: kể cả khi test_set_open: true, load_split vẫn luôn gọi với include_test=False
    update_protocol(git_project, test_set_open=True)
    git(git_project, "add", "-A")
    git(git_project, "commit", "-q", "-m", "open test set")

    include_test_calls: list[bool] = []
    orig_load_split = shap_select.load_split

    def _spy_load_split(*args, **kwargs):
        include_test_calls.append(bool(kwargs.get("include_test", False)))
        return orig_load_split(*args, **kwargs)

    monkeypatch.setattr(shap_select, "load_split", _spy_load_split)
    run_open = run_shap_selection(
        config_path="lgbm", max_per_class=20, k_values=[4], project_root=git_project
    )
    meta_open = json.loads((run_open / "meta.json").read_text(encoding="utf-8"))
    assert include_test_calls == [False]
    assert meta_open["evaluated_on"] == "val"


# ---------- Test 9: Config cắt bỏ 4 cột dấu vân tay của B10 khớp params B07 ----------


def test_b10_without_fingerprint_config_matches_lgbm_params_without_data_dir():
    """Xác minh configs/b10/lgbm_without_fingerprint.yaml hợp lệ mà không cần data/.

    Lý do so khớp 100% trường `params` với `configs/lgbm.yaml`: thí nghiệm cắt bỏ B10 cần giữ cố định
    bộ siêu tham số đã chốt ở B07 để đo tác động thuần của 4 cột dấu vân tay (MIN_TTL, MAX_TTL,
    TCP_WIN_MAX_IN, TCP_WIN_MAX_OUT). Nếu sau này `configs/lgbm.yaml` thay đổi vì B11 thì cần cập nhật
    có chủ đích thay vì xóa bài kiểm thử này.
    """
    base_cfg = load_experiment_config(PROJECT_ROOT / "configs" / "lgbm.yaml")
    sub_cfg = load_experiment_config(PROJECT_ROOT / "configs" / "b10" / "lgbm_without_fingerprint.yaml")

    assert sub_cfg.model == "lgbm"
    assert sub_cfg.features is not None
    assert len(sub_cfg.features) == 29
    assert len(set(sub_cfg.features)) == 29
    assert set(sub_cfg.features).isdisjoint(FINGERPRINT_COLUMNS)
    assert dict(sub_cfg.params) == dict(base_cfg.params)


# ---------- Test 10: Ghi nhận status='failed' và traceback trong meta.json ----------


def test_run_shap_selection_records_failed_status_and_traceback(
    git_project: Path, monkeypatch: pytest.MonkeyPatch
):
    _add_committed_lgbm_configs(git_project)

    def _boom(*args, **kwargs):
        raise RuntimeError("lỗi giả lập")

    monkeypatch.setattr(shap_select, "evaluate_k_curve", _boom)

    with pytest.raises(RuntimeError, match="lỗi giả lập"):
        run_shap_selection(
            config_path="lgbm", max_per_class=20, k_values=[4], project_root=git_project
        )

    runs = _shap_runs(git_project)
    assert len(runs) == 1
    meta = json.loads((runs[0] / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert "lỗi giả lập" in meta["error"]
    assert "Traceback" in meta["error"]
    assert isinstance(meta["finished_at"], str) and meta["finished_at"].strip() != ""


# ---------- Test 11: Nhật ký tiến độ flush=True & sắp xếp đường cong khi vẽ ----------


def test_progress_logs_flushed_and_save_k_curve_plot_sorts_entries(
    ready_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    protocol = load_protocol(ready_project / "configs" / "protocol.yaml", root=ready_project)
    split = load_split(protocol, include_test=False)

    printed: list[tuple[str, bool]] = []

    def _capture_print(*args, **kwargs):
        text = " ".join(str(a) for a in args)
        printed.append((text, bool(kwargs.get("flush", False))))

    monkeypatch.setattr("builtins.print", _capture_print)

    cfg = load_experiment_config(
        write_yaml(
            tmp_path / "cfg.yaml",
            {"model": "lgbm", "features": "all", "params": dict(FAST_LGBM_PARAMS)},
        )
    )
    shap_select._compute_per_seed_shap(
        boosters=None,
        config=cfg,
        split=split,
        seeds=(0, 1),
        X_sample=split.X_train.iloc[:20].reset_index(drop=True),
        y_sample=split.y_train[:20],
    )
    shap_lines = [(t, f) for t, f in printed if t.startswith("[SHAP seed ")]
    assert len(shap_lines) == 2
    assert "(1/2)" in shap_lines[0][0] and "sai số cộng tính max" in shap_lines[0][0]
    assert "(2/2)" in shap_lines[1][0]
    assert all(flushed for _, flushed in shap_lines)

    printed.clear()
    curve = evaluate_k_curve(split, split.feature_names, [2, 4], FAST_LGBM_PARAMS, (0, 1))
    k_lines = [(t, f) for t, f in printed if t.startswith("[k=")]
    assert len(k_lines) == 2
    assert k_lines[0][0].startswith("[k=2 (1/2)]") and "chạm trần" in k_lines[0][0]
    assert k_lines[1][0].startswith("[k=4 (2/2)]") and "macro-F1 val" in k_lines[1][0]
    assert all(flushed for _, flushed in k_lines)

    # Truyền curve chưa sắp xếp cho save_k_curve_plot: vẫn vẽ đúng thứ tự tăng dần & nhãn chuẩn
    labels_seen: list[str] = []
    orig_axhline = shap_select.Figure.add_subplot

    class _AxesSpy:
        def __init__(self, real):
            self._real = real

        def axhline(self, *args, **kwargs):
            labels_seen.append(kwargs.get("label", ""))
            return self._real.axhline(*args, **kwargs)

        def __getattr__(self, name: str):
            return getattr(self._real, name)

    def _spy_add_subplot(self, *args, **kwargs):
        return _AxesSpy(orig_axhline(self, *args, **kwargs))

    monkeypatch.setattr(shap_select.Figure, "add_subplot", _spy_add_subplot)
    out_png = tmp_path / "curve_unsorted.png"
    shap_select.save_k_curve_plot(list(reversed(curve)), out_png)
    assert out_png.exists() and out_png.stat().st_size > 0
    assert any(label.startswith("Mức k lớn nhất (4):") for label in labels_seen)


# ---------- Test 12: CLI main() & phân tích tham số --k-values ----------


def test_cli_main_parses_k_values_and_exits_nonzero_on_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    assert shap_select._parse_k_values_arg("3, 5,10") == (3, 5, 10)
    assert shap_select._parse_k_values_arg("4") == (4,)

    for bad_raw in ("", "   ", "3,,5", "3,5,", ",3,5", "3,abc,5"):
        with pytest.raises(ValueError):
            shap_select._parse_k_values_arg(bad_raw)

    # Đoạn rỗng trong --k-values -> mã thoát 1
    assert shap_select.main(["--k-values", "3,,5"]) == 1
    err = capsys.readouterr().err
    assert "LỖI:" in err

    # Giá trị không phải số nguyên -> mã thoát 1
    assert shap_select.main(["--k-values", "3,xyz"]) == 1
    err = capsys.readouterr().err
    assert "LỖI:" in err

    # Worktree bẩn / đối số không hợp lệ -> mã thoát 1
    def _dirty(**kwargs):
        raise DirtyWorktreeError("Kho git chưa sạch.")

    monkeypatch.setattr(shap_select, "run_shap_selection", _dirty)
    assert shap_select.main(["--config", "lgbm"]) == 1
    err = capsys.readouterr().err
    assert "Kho git chưa sạch" in err

    # Tham số hợp lệ được truyền đúng vào run_shap_selection -> mã thoát 0
    captured: dict[str, Any] = {}

    def _ok(**kwargs):
        captured.update(kwargs)
        return Path("/tmp/fake_run")

    monkeypatch.setattr(shap_select, "run_shap_selection", _ok)
    assert shap_select.main(["--config", "lgbm", "--k-values", "3, 5, 8", "--max-per-class", "100"]) == 0
    assert captured["config_path"] == "lgbm"
    assert captured["k_values"] == (3, 5, 8)
    assert captured["max_per_class"] == 100

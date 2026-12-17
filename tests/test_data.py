import numpy as np
import pandas as pd
import pytest

from src.data import load_split, main, prepare_data
from src.protocol import (
    ChecksumMismatchError,
    ProtocolError,
    ProtocolNotReadyError,
    TestSetLockedError,
    load_protocol,
    sha256_file,
)
from tests.conftest import (
    CLASS_NAMES,
    DROP_COLUMNS,
    ROWS_PER_CLASS,
    make_raw_frame,
    refresh_processed_checksums,
    replace_raw,
    update_protocol,
)


def _protocol(root):
    return load_protocol(root / "configs" / "protocol.yaml")


def _read_outputs(root):
    dataset = pd.read_parquet(root / "data" / "processed" / "dataset.parquet")
    split = pd.read_parquet(root / "data" / "processed" / "split.parquet")
    return dataset, split


# ---------- prepare_data ----------


def test_prepare_refuses_when_required_field_is_tbd(raw_project):
    update_protocol(raw_project, deduplicate="TBD")

    with pytest.raises(ProtocolNotReadyError, match="deduplicate"):
        prepare_data(_protocol(raw_project))


def test_prepare_refuses_when_raw_checksum_mismatches(raw_project):
    protocol_dict = _protocol(raw_project)
    dataset = {**dict(protocol_dict.get("dataset")), "raw_sha256": "0" * 64}
    update_protocol(raw_project, dataset=dataset)

    with pytest.raises(ChecksumMismatchError):
        prepare_data(_protocol(raw_project))


def test_prepare_drops_columns_and_removes_duplicates(raw_project):
    result = prepare_data(_protocol(raw_project))
    dataset, _ = _read_outputs(raw_project)

    assert not set(DROP_COLUMNS) & set(dataset.columns)
    assert result["rows_before_dedup"] > result["rows_after_dedup"]
    assert result["rows_after_dedup"] == sum(ROWS_PER_CLASS.values())
    feature_cols = [c for c in dataset.columns if c not in ("row_id", "dup_count")]
    assert not dataset.duplicated(subset=feature_cols).any()


def test_prepare_dup_count_matches_number_of_raw_rows_merged_into_each_row(raw_project):
    raw = make_raw_frame()
    prepare_data(_protocol(raw_project))
    dataset, _ = _read_outputs(raw_project)

    kept = raw.drop(columns=DROP_COLUMNS)
    expected = kept.groupby(list(kept.columns), sort=False).size().to_numpy()

    assert list(dataset.columns).count("dup_count") == 1
    assert dataset["dup_count"].to_numpy().tolist() == expected.tolist()
    assert dataset["dup_count"].min() >= 1 and dataset["dup_count"].max() > 1


def test_prepare_dup_count_sums_to_raw_rows_and_class_counts_before_dedup(raw_project):
    raw = make_raw_frame()
    result = prepare_data(_protocol(raw_project))
    dataset, _ = _read_outputs(raw_project)

    assert int(dataset["dup_count"].sum()) == result["rows_before_dedup"] == len(raw)
    by_class = dataset.groupby("Attack", observed=True)["dup_count"].sum()
    assert result["class_counts_before_dedup"] == {
        name: int(by_class[name]) for name in CLASS_NAMES
    }
    assert result["class_counts_before_dedup"] == raw["Attack"].value_counts().to_dict()


def test_prepare_without_deduplicate_keeps_every_row_with_dup_count_one(raw_project):
    update_protocol(raw_project, deduplicate=False)

    result = prepare_data(_protocol(raw_project))
    dataset, _ = _read_outputs(raw_project)

    assert result["rows_after_dedup"] == result["rows_before_dedup"] == len(make_raw_frame())
    assert (dataset["dup_count"] == 1).all()


def test_prepare_folds_are_disjoint_and_cover_every_row(raw_project):
    prepare_data(_protocol(raw_project))
    dataset, split = _read_outputs(raw_project)

    assert split["row_id"].is_unique
    assert set(split["row_id"]) == set(dataset["row_id"])
    assert set(split["fold"]) <= {"train", "val", "test", "unused"}


def test_prepare_split_is_stratified(raw_project):
    prepare_data(_protocol(raw_project))
    dataset, split = _read_outputs(raw_project)
    merged = dataset.merge(split, on="row_id")

    shares = merged.groupby("Attack")["fold"].value_counts(normalize=True).unstack()
    for fold, ratio in {"train": 0.6, "val": 0.2, "test": 0.2}.items():
        assert np.allclose(shares[fold], ratio, atol=0.03), fold


def test_prepare_is_deterministic(raw_project):
    first = prepare_data(_protocol(raw_project))
    second = prepare_data(_protocol(raw_project), overwrite=True)

    assert first["checksums"] == second["checksums"]


def test_prepare_refuses_to_overwrite_without_flag(raw_project):
    prepare_data(_protocol(raw_project))

    with pytest.raises(FileExistsError):
        prepare_data(_protocol(raw_project))


def test_prepare_unknown_drop_column_raises(raw_project):
    update_protocol(raw_project, drop_columns=["Label", "NOT_A_COLUMN"])

    with pytest.raises(ProtocolError, match="NOT_A_COLUMN"):
        prepare_data(_protocol(raw_project))


def test_prepare_unknown_class_in_data_raises(raw_project):
    update_protocol(raw_project, class_names=["Benign", "ddos"])

    with pytest.raises(ProtocolError, match="ransomware"):
        prepare_data(_protocol(raw_project))


def test_prepare_rejects_unsupported_split_method(raw_project):
    update_protocol(
        raw_project,
        split={"method": "temporal", "ratios": {"train": 0.6, "val": 0.2, "test": 0.2}, "seed": 1},
    )

    with pytest.raises(ProtocolError, match="temporal"):
        prepare_data(_protocol(raw_project))


def test_prepare_rejects_ratios_not_summing_to_one(raw_project):
    update_protocol(
        raw_project,
        split={"method": "stratified_random", "ratios": {"train": 0.6, "val": 0.2, "test": 0.3}, "seed": 1},
    )

    with pytest.raises(ProtocolError, match="ratios"):
        prepare_data(_protocol(raw_project))


def test_train_sampling_keeps_small_classes_and_caps_total(raw_project):
    update_protocol(raw_project, train_sampling={"max_rows": 150, "keep_all_below": 50})

    result = prepare_data(_protocol(raw_project))
    dataset, split = _read_outputs(raw_project)
    merged = dataset.merge(split, on="row_id")
    train_counts = merged[merged["fold"] == "train"]["Attack"].value_counts()
    unused_counts = merged[merged["fold"] == "unused"]["Attack"].value_counts()

    assert unused_counts.get("ransomware", 0) == 0  # lớp nhỏ được giữ toàn bộ
    assert abs(train_counts.sum() - 150) <= len(CLASS_NAMES)
    assert result["fold_counts"]["unused"]["Benign"] > 0


def test_train_sampling_budget_too_small_raises(raw_project):
    update_protocol(raw_project, train_sampling={"max_rows": 10, "keep_all_below": 50})

    with pytest.raises(ProtocolError, match="max_rows"):
        prepare_data(_protocol(raw_project))


def test_prepare_rejects_column_derived_from_label(raw_project):
    update_protocol(raw_project, drop_columns=["IPV4_SRC_ADDR", "L4_SRC_PORT"])  # quên bỏ Label

    with pytest.raises(ProtocolError, match="Label"):
        prepare_data(_protocol(raw_project))


def test_prepare_reports_rows_with_conflicting_labels(raw_project):
    frame = make_raw_frame()
    conflict = frame[frame["Attack"] == "ddos"].head(1).assign(Attack="Benign", Label=0)
    replace_raw(raw_project, pd.concat([frame, conflict], ignore_index=True))

    result = prepare_data(_protocol(raw_project))

    assert result["rows_with_conflicting_labels"] == 2


def _frame_with_icmp_garbage() -> tuple[pd.DataFrame, int]:
    """Bảng gốc có thêm PROTOCOL/ICMP_TYPE; vài dòng chép lại chỉ khác rác ICMP_TYPE trên TCP."""
    frame = make_raw_frame().assign(PROTOCOL=6, ICMP_TYPE=0)
    garbage = frame.drop_duplicates().head(10).assign(ICMP_TYPE=768)
    return pd.concat([frame, garbage], ignore_index=True), len(garbage)


def test_prepare_without_repairs_keeps_raw_values(raw_project):
    frame, n_garbage = _frame_with_icmp_garbage()
    replace_raw(raw_project, frame)

    result = prepare_data(_protocol(raw_project))

    assert result["rows_after_dedup"] == sum(ROWS_PER_CLASS.values()) + n_garbage
    assert result["repairs"] == {}


def test_prepare_applies_repairs_before_deduplication(raw_project):
    frame, n_garbage = _frame_with_icmp_garbage()
    replace_raw(raw_project, frame)
    update_protocol(raw_project, repairs=["icmp_type_non_icmp"])

    result = prepare_data(_protocol(raw_project))
    dataset, _ = _read_outputs(raw_project)

    # Sửa trước khi khử trùng lặp nên các dòng chỉ khác rác được gộp lại
    assert result["rows_after_dedup"] == sum(ROWS_PER_CLASS.values())
    assert result["repairs"] == {"icmp_type_non_icmp": n_garbage}
    assert (dataset["ICMP_TYPE"] == 0).all()
    assert int(dataset["dup_count"].sum()) == len(frame)


def test_prepare_rejects_unknown_repair_before_reading_raw(raw_project):
    update_protocol(raw_project, repairs=["fix_everything"])

    with pytest.raises(ProtocolError, match="fix_everything"):
        prepare_data(_protocol(raw_project))


def test_prepare_rejects_repair_whose_column_is_dropped(raw_project):
    frame, _ = _frame_with_icmp_garbage()
    replace_raw(raw_project, frame)
    update_protocol(raw_project, repairs=["icmp_type_non_icmp"], drop_columns=[*DROP_COLUMNS, "ICMP_TYPE"])

    with pytest.raises(ProtocolError, match="ICMP_TYPE"):
        prepare_data(_protocol(raw_project))


def test_prepare_with_sampling_is_deterministic_and_seed_is_used(raw_project):
    update_protocol(raw_project, train_sampling={"max_rows": 150, "keep_all_below": 50})
    first = prepare_data(_protocol(raw_project))
    second = prepare_data(_protocol(raw_project), overwrite=True)
    update_protocol(
        raw_project,
        split={"method": "stratified_random", "ratios": {"train": 0.6, "val": 0.2, "test": 0.2}, "seed": 7},
    )
    other_seed = prepare_data(_protocol(raw_project), overwrite=True)

    assert first["checksums"] == second["checksums"]
    assert other_seed["checksums"]["split_sha256"] != first["checksums"]["split_sha256"]


def test_prepare_class_too_small_to_stratify_raises(raw_project):
    frame = make_raw_frame()
    tiny = pd.concat(
        [frame[frame["Attack"] != "ransomware"], frame[frame["Attack"] == "ransomware"].head(1)],
        ignore_index=True,
    )
    replace_raw(raw_project, tiny)

    with pytest.raises(ProtocolError, match="phân tầng"):
        prepare_data(_protocol(raw_project))


def test_prepare_rejects_duplicate_class_names(raw_project):
    update_protocol(raw_project, class_names=["Benign", "ddos", "ddos"])

    with pytest.raises(ProtocolError, match="trùng"):
        prepare_data(_protocol(raw_project))


# ---------- load_split ----------


def test_load_split_returns_train_val_and_hides_test(ready_project):
    split = load_split(_protocol(ready_project))

    assert split.class_names == tuple(CLASS_NAMES)
    assert split.X_test is None and split.y_test is None
    assert len(split.X_train) == len(split.y_train) > 0
    assert len(split.X_val) == len(split.y_val) > 0
    assert "Attack" not in split.X_train.columns and "row_id" not in split.X_train.columns
    assert set(np.unique(split.y_train)) == {0, 1, 2}


def test_load_split_never_exposes_dup_count_as_a_feature(ready_project):
    split = load_split(_protocol(ready_project), include_test=False)

    assert "dup_count" not in split.feature_names
    assert "dup_count" not in split.X_train.columns and "dup_count" not in split.X_val.columns
    with pytest.raises(ProtocolError, match="dup_count"):
        load_split(_protocol(ready_project), columns=["dup_count"])


def test_load_split_refuses_test_while_locked(ready_project):
    with pytest.raises(TestSetLockedError, match="Cổng 3"):
        load_split(_protocol(ready_project), include_test=True)


def test_load_split_returns_test_when_open(ready_project):
    update_protocol(ready_project, test_set_open=True)

    split = load_split(_protocol(ready_project), include_test=True)

    assert split.X_test is not None and len(split.X_test) == len(split.y_test) > 0


def test_load_split_encodes_labels_by_protocol_class_order(raw_project):
    permuted = ["ransomware", "Benign", "ddos"]
    update_protocol(raw_project, class_names=permuted, test_set_open=True)
    summary = prepare_data(_protocol(raw_project))
    refresh_processed_checksums(raw_project)

    split = load_split(_protocol(raw_project), include_test=True)

    assert split.class_names == tuple(permuted)
    for fold, y in (("train", split.y_train), ("val", split.y_val), ("test", split.y_test)):
        counts = np.bincount(y, minlength=3)
        assert counts.tolist() == [summary["fold_counts"][fold][name] for name in permuted], fold


def test_load_split_accounts_for_every_row_with_sampling(raw_project):
    update_protocol(
        raw_project, train_sampling={"max_rows": 150, "keep_all_below": 50}, test_set_open=True
    )
    summary = prepare_data(_protocol(raw_project))
    refresh_processed_checksums(raw_project)

    split = load_split(_protocol(raw_project), include_test=True)

    n_unused = sum(summary["fold_counts"]["unused"].values())
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) + n_unused == summary["rows_after_dedup"]
    assert len(split.X_train) == sum(summary["fold_counts"]["train"].values())


def test_load_split_detects_modified_split_file(ready_project):
    path = ready_project / "data" / "processed" / "split.parquet"
    path.write_bytes(path.read_bytes() + b"tampered")

    with pytest.raises(ChecksumMismatchError, match="chia tập"):
        load_split(_protocol(ready_project))


def test_load_split_rejects_row_id_mismatch(ready_project):
    path = ready_project / "data" / "processed" / "split.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
    refresh_processed_checksums(ready_project)

    with pytest.raises(ProtocolError, match="row_id"):
        load_split(_protocol(ready_project))


@pytest.mark.parametrize(
    ("mutate", "pattern"),
    [
        (lambda s: s.assign(fold=s["fold"].astype(str).replace("val", "valid")), "fold không hợp lệ"),
        (lambda s: s.assign(row_id=0), "row_id bị trùng"),
        (lambda s: s.assign(fold=s["fold"].astype(str).replace("val", "test")), "'val'"),
    ],
)
def test_load_split_validates_split_file(ready_project, mutate, pattern):
    path = ready_project / "data" / "processed" / "split.parquet"
    mutate(pd.read_parquet(path)).to_parquet(path, index=False)
    refresh_processed_checksums(ready_project)

    with pytest.raises(ProtocolError, match=pattern):
        load_split(_protocol(ready_project))


def test_load_split_detects_modified_dataset(ready_project):
    path = ready_project / "data" / "processed" / "dataset.parquet"
    path.write_bytes(path.read_bytes() + b"tampered")

    with pytest.raises(ChecksumMismatchError):
        load_split(_protocol(ready_project))


def test_load_split_requires_processed_checksums(raw_project):
    prepare_data(_protocol(raw_project))

    with pytest.raises(ProtocolNotReadyError, match="processed.dataset_sha256"):
        load_split(_protocol(raw_project))


def test_load_split_column_subset(ready_project):
    split = load_split(_protocol(ready_project), columns=["IN_BYTES", "OUT_BYTES"])

    assert split.feature_names == ("IN_BYTES", "OUT_BYTES")
    assert list(split.X_val.columns) == ["IN_BYTES", "OUT_BYTES"]


def test_load_split_unknown_column_raises(ready_project):
    with pytest.raises(ProtocolError, match="NOPE"):
        load_split(_protocol(ready_project), columns=["NOPE"])


# ---------- CLI ----------


def test_cli_checksum_prints_sha256(raw_project, capsys):
    raw = raw_project / "data" / "raw" / "raw.csv"

    exit_code = main(["checksum", str(raw)])

    assert exit_code == 0
    assert sha256_file(raw) in capsys.readouterr().out


def test_cli_prepare_reports_protocol_errors_without_traceback(raw_project, capsys):
    update_protocol(raw_project, deduplicate="TBD")

    exit_code = main(["prepare", "--protocol", str(raw_project / "configs" / "protocol.yaml")])

    assert exit_code == 1
    assert "deduplicate" in capsys.readouterr().err


def test_cli_prepare_success_prints_checksums(raw_project, capsys):
    exit_code = main(["prepare", "--protocol", str(raw_project / "configs" / "protocol.yaml")])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "dataset_sha256" in out and "split_sha256" in out

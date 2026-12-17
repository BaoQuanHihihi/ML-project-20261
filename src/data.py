"""Chuẩn bị dữ liệu, kiểm tra checksum và đọc dữ liệu (load_split).

    python -m src.data checksum data/raw/<file>.csv
    python -m src.data prepare [--overwrite]

Mọi mô hình lấy dữ liệu qua load_split(). Tập test chỉ được trả khi giao thức đã mở (Cổng 3).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from src.protocol import (
    Protocol,
    ProtocolError,
    TestSetLockedError,
    load_protocol,
    sha256_file,
    use_utf8_console,
    verify_checksum,
)
from src.repair import apply_repairs, validate_repairs

ROW_ID_COLUMN = "row_id"
# Số dòng gốc mà mỗi dòng đại diện (1 nếu không khử trùng lặp). KHÔNG phải đặc trưng: chỉ dùng làm trọng số.
DUP_COUNT_COLUMN = "dup_count"
METADATA_COLUMNS = (ROW_ID_COLUMN, DUP_COUNT_COLUMN)
FOLD_COLUMN = "fold"
FOLD_NAMES = ("train", "val", "test", "unused")
FOLDS = FOLD_NAMES[:3]
UNUSED_FOLD = "unused"
_FOLD_CODE = {name: code for code, name in enumerate(FOLD_NAMES)}
SUPPORTED_SPLIT_METHODS = ("stratified_random",)
SUMMARY_FILE_NAME = "prepare_summary.json"
_RATIO_TOLERANCE = 1e-6
_CSV_CHUNK_ROWS = 1_000_000  # số dòng mỗi lần đọc CSV

PREPARE_KEYS = (
    "dataset.raw_file",
    "dataset.raw_sha256",
    "target",
    "class_names",
    "drop_columns",
    "deduplicate",
    "split.method",
    "split.ratios",
    "split.seed",
    "train_sampling",
    "processed.dataset_file",
    "processed.split_file",
)
LOAD_KEYS = (
    "target",
    "class_names",
    "processed.dataset_file",
    "processed.dataset_sha256",
    "processed.split_file",
    "processed.split_sha256",
)


@dataclass(frozen=True)
class Split:
    """Dữ liệu đã chia. Nhãn y là số nguyên 0..K-1 theo thứ tự class_names.

    Cột số nguyên dùng kiểu nhỏ nhất để tiết kiệm RAM; ép kiểu trước khi tính toán để tránh tràn số.
    """

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    class_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    X_test: pd.DataFrame | None = None
    y_test: np.ndarray | None = None


# ---------------------------------------------------------------------------
# prepare: chạy một lần, sau đó chia sẻ qua Drive
# ---------------------------------------------------------------------------


def prepare_data(protocol: Protocol, *, overwrite: bool = False) -> dict[str, Any]:
    """Tạo dữ liệu đã xử lý và file chia tập từ CSV gốc."""
    cfg = protocol.require(*PREPARE_KEYS)
    raw_path = protocol.resolve(cfg["dataset.raw_file"])
    dataset_path = protocol.resolve(cfg["processed.dataset_file"])
    split_path = protocol.resolve(cfg["processed.split_file"])

    _check_split_method(cfg["split.method"])
    ratios = _validate_ratios(cfg["split.ratios"])
    class_names = validate_class_names(cfg["class_names"])
    # Không khai báo = không sửa dữ liệu (D15)
    repairs = validate_repairs(protocol.get("repairs", default=[]))
    if not isinstance(cfg["deduplicate"], bool):
        raise ProtocolError("deduplicate phải là true hoặc false.")
    if not overwrite and (dataset_path.exists() or split_path.exists()):
        raise FileExistsError(
            f"Dữ liệu đã xử lý đã tồn tại ({dataset_path.parent}). "
            "Dùng --overwrite nếu chắc chắn muốn tạo lại — checksum sẽ đổi và phải cập nhật giao thức."
        )
    verify_checksum(raw_path, cfg["dataset.raw_sha256"], label="dữ liệu gốc")

    target = cfg["target"]
    # Sửa tại chỗ có chủ ý để tiết kiệm RAM.
    frame = _read_raw(raw_path, drop_columns=cfg["drop_columns"], target=target, class_names=class_names)
    repaired = apply_repairs(frame, repairs)  # trước khử trùng lặp, để dòng chỉ khác phần lỗi được gộp
    features = [c for c in frame.columns if c != target]
    _check_label_leakage(frame, features, target, len(class_names))

    rows_before = len(frame)
    frame, dup_count = _collapse_duplicates(frame, deduplicate=cfg["deduplicate"])
    conflicting = int(frame.duplicated(subset=features, keep=False).sum())
    frame.insert(0, DUP_COUNT_COLUMN, dup_count)
    frame.insert(0, ROW_ID_COLUMN, np.arange(len(frame), dtype=np.int64))

    labels = frame[target].cat.codes.to_numpy()
    seed = int(cfg["split.seed"])
    folds = _assign_folds(labels, ratios, seed)
    folds = _apply_train_sampling(folds, labels, cfg["train_sampling"], seed)
    split = pd.DataFrame(
        {
            ROW_ID_COLUMN: frame[ROW_ID_COLUMN].to_numpy(),
            FOLD_COLUMN: pd.Categorical.from_codes(folds, categories=list(FOLD_NAMES)),
        }
    )

    rows_after = len(frame)
    _write_parquet_atomic(frame, dataset_path)
    del frame
    _write_parquet_atomic(split, split_path)  # ghi sau cùng; lỗi giữa chừng thì checksum sẽ lệch

    summary = {
        "rows_before_dedup": rows_before,
        "rows_after_dedup": rows_after,
        "rows_with_conflicting_labels": conflicting,
        "repairs": repaired,
        "class_counts_before_dedup": _weighted_class_counts(labels, dup_count, class_names),
        "fold_counts": _fold_counts(labels, folds, class_names),
        "checksums": {
            "dataset_sha256": sha256_file(dataset_path),
            "split_sha256": sha256_file(split_path),
        },
    }
    (dataset_path.parent / SUMMARY_FILE_NAME).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _collapse_duplicates(frame: pd.DataFrame, *, deduplicate: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Khử trùng lặp (giữ dòng xuất hiện đầu tiên, giữ nguyên thứ tự) và đếm số dòng gốc mỗi dòng đại diện.

    Trả về (bảng, dup_count). Không khử trùng lặp thì giữ mọi dòng và dup_count = 1.
    Tổng dup_count luôn bằng số dòng trước khi khử trùng lặp.
    """
    if not deduplicate:
        return frame, np.ones(len(frame), dtype=np.int64)
    group_ids = (
        frame.groupby(list(frame.columns), sort=False, observed=True, dropna=False).ngroup().to_numpy()
    )
    counts = np.bincount(group_ids)
    first_rows = np.sort(np.unique(group_ids, return_index=True)[1])
    dup_count = counts[group_ids[first_rows]].astype(np.int64)
    if int(dup_count.sum()) != len(frame):
        raise RuntimeError("Đếm dòng trùng bị sai: tổng dup_count khác số dòng trước khi khử trùng lặp.")
    return frame.iloc[first_rows].reset_index(drop=True), dup_count


def _weighted_class_counts(
    labels: np.ndarray, weights: np.ndarray, class_names: tuple[str, ...]
) -> dict[str, int]:
    """Số dòng của từng lớp trước khi khử trùng lặp (tổng dup_count theo lớp)."""
    totals = np.bincount(labels, weights=weights, minlength=len(class_names))
    return {name: int(round(total)) for name, total in zip(class_names, totals)}


def validate_class_names(class_names: Any) -> tuple[str, ...]:
    if (
        not isinstance(class_names, (list, tuple))
        or len(class_names) < 2
        or not all(isinstance(name, str) for name in class_names)
    ):
        raise ProtocolError("class_names phải là danh sách tên lớp (chuỗi), ít nhất 2 lớp.")
    if len(set(class_names)) != len(class_names):
        raise ProtocolError("class_names có tên lớp bị trùng.")
    return tuple(class_names)


def _check_split_method(method: str) -> None:
    if method not in SUPPORTED_SPLIT_METHODS:
        raise ProtocolError(
            f"split.method '{method}' chưa được hỗ trợ (hỗ trợ: {', '.join(SUPPORTED_SPLIT_METHODS)})."
        )


def _validate_ratios(ratios: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(ratios, Mapping) or set(ratios) != set(FOLDS):
        raise ProtocolError("split.ratios phải có đúng ba khóa train, val, test.")
    values = {fold: float(ratios[fold]) for fold in FOLDS}
    if any(value <= 0 for value in values.values()):
        raise ProtocolError("split.ratios: mọi tỷ lệ phải > 0.")
    if abs(sum(values.values()) - 1.0) > _RATIO_TOLERANCE:
        raise ProtocolError(f"split.ratios phải có tổng bằng 1 (hiện là {sum(values.values())}).")
    return values


def _read_raw(
    path: Path, *, drop_columns: Sequence[str], target: str, class_names: tuple[str, ...]
) -> pd.DataFrame:
    """Đọc CSV gốc theo khúc để tiết kiệm RAM."""
    header = list(pd.read_csv(path, nrows=0).columns)
    unknown = [c for c in drop_columns if c not in header]
    if unknown:
        raise ProtocolError(f"drop_columns có cột không tồn tại trong dữ liệu: {', '.join(unknown)}")
    if target not in header:
        raise ProtocolError(f"Không có cột nhãn '{target}' trong dữ liệu.")
    if target in drop_columns:
        raise ProtocolError(f"Không được bỏ cột nhãn '{target}'.")

    dropped = set(drop_columns)
    keep = [c for c in header if c not in dropped]
    label_dtype = pd.CategoricalDtype(categories=list(class_names))
    present: set[Any] = set()
    chunks: list[pd.DataFrame] = []
    with pd.read_csv(path, usecols=keep, chunksize=_CSV_CHUNK_ROWS) as reader:
        for chunk in reader:
            present.update(chunk[target].unique())
            _check_unknown_labels(present, class_names)  # phải kiểm tra trước khi ép Categorical
            # sửa tại chỗ để tiết kiệm RAM
            chunk[target] = chunk[target].astype(label_dtype)
            for column in chunk.select_dtypes(include="integer").columns:
                chunk[column] = pd.to_numeric(chunk[column], downcast="integer")
            chunks.append(chunk[keep])
    absent = sorted(set(class_names) - present)
    if absent:
        raise ProtocolError(f"class_names có lớp không xuất hiện trong dữ liệu: {', '.join(absent)}")
    frame = pd.concat(chunks, ignore_index=True)
    frame[target] = frame[target].astype(label_dtype)  # concat có thể làm mất dtype Categorical
    return frame


def _check_unknown_labels(present: set[Any], class_names: tuple[str, ...]) -> None:
    unknown = sorted(str(v) for v in present - set(class_names))
    if unknown:
        raise ProtocolError(f"Dữ liệu có nhãn không nằm trong class_names: {', '.join(unknown)}")


def _check_label_leakage(
    frame: pd.DataFrame, features: Sequence[str], target: str, n_classes: int
) -> None:
    """Chặn cột suy ra trực tiếp từ nhãn, ví dụ nhãn nhị phân `Label` bị quên trong drop_columns."""
    distinct = frame[list(features)].nunique()
    candidates = [c for c in features if 2 <= distinct[c] <= n_classes]
    if not candidates:
        return
    per_class = frame.groupby(target, observed=True)[candidates].nunique()
    leaked = [c for c in candidates if (per_class[c] <= 1).all()]
    if leaked:
        raise ProtocolError(
            f"Cột {', '.join(leaked)} được suy ra trực tiếp từ nhãn (mỗi lớp chỉ có một giá trị) — "
            "đây là rò rỉ nhãn. Thêm vào drop_columns trong giao thức."
        )


def _assign_folds(labels: np.ndarray, ratios: Mapping[str, float], seed: int) -> np.ndarray:
    """Chia ngẫu nhiên, phân tầng theo nhãn. Trả về mã fold (xem FOLD_NAMES)."""
    indices = np.arange(len(labels))
    val_share = ratios["val"] / (ratios["train"] + ratios["val"])
    try:
        rest, test = train_test_split(
            indices, test_size=ratios["test"], stratify=labels, random_state=seed
        )
        train, val = train_test_split(
            rest, test_size=val_share, stratify=labels[rest], random_state=seed
        )
    except ValueError as error:
        raise ProtocolError(f"Không chia phân tầng được (lớp quá ít mẫu?): {error}") from error
    folds = np.empty(len(labels), dtype=np.int8)
    folds[train], folds[val], folds[test] = _FOLD_CODE["train"], _FOLD_CODE["val"], _FOLD_CODE["test"]
    return folds


def _apply_train_sampling(
    folds: np.ndarray, labels: np.ndarray, sampling: Mapping[str, Any] | None, seed: int
) -> np.ndarray:
    """Chỉ lấy mẫu tập train; dòng không được chọn chuyển sang fold 'unused'. None = không lấy mẫu."""
    if sampling is None:
        return folds
    if not isinstance(sampling, Mapping) or set(sampling) != {"max_rows", "keep_all_below"}:
        raise ProtocolError("train_sampling phải là null hoặc có đúng hai khóa max_rows, keep_all_below.")
    max_rows, keep_all_below = int(sampling["max_rows"]), int(sampling["keep_all_below"])

    train_idx = np.flatnonzero(folds == _FOLD_CODE["train"])
    train_labels = labels[train_idx]
    classes, counts = np.unique(train_labels, return_counts=True)
    is_small = counts < keep_all_below
    budget = max_rows - int(counts[is_small].sum())
    large_total = int(counts[~is_small].sum())
    if large_total == 0:
        return folds
    if budget <= 0:
        raise ProtocolError(
            "train_sampling.max_rows nhỏ hơn tổng số dòng của các lớp được giữ toàn bộ "
            f"({int(counts[is_small].sum())} dòng)."
        )

    fraction = min(1.0, budget / large_total)
    rng = np.random.default_rng(seed)
    dropped = [
        rng.permutation(train_idx[train_labels == cls])[int(round(count * fraction)) :]
        for cls, count, small in zip(classes, counts, is_small)
        if not small
    ]
    sampled = folds.copy()
    sampled[np.concatenate(dropped)] = _FOLD_CODE[UNUSED_FOLD]
    return sampled


def _fold_counts(
    labels: np.ndarray, folds: np.ndarray, class_names: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    table = pd.crosstab(folds, labels)
    return {
        FOLD_NAMES[int(fold)]: {
            name: int(table.loc[fold].get(code, 0)) for code, name in enumerate(class_names)
        }
        for fold in table.index
    }


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Ghi qua file tạm rồi đổi tên, để không để lại file ghi dở."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


# ---------------------------------------------------------------------------
# load_split: cổng duy nhất để mô hình lấy dữ liệu
# ---------------------------------------------------------------------------


def verify_processed_data(protocol: Protocol) -> dict[str, str]:
    """Kiểm tra checksum dữ liệu đã xử lý và file chia tập; trả về thông tin để ghi vào meta."""
    cfg = protocol.require(*LOAD_KEYS)
    verify_checksum(
        protocol.resolve(cfg["processed.dataset_file"]), cfg["processed.dataset_sha256"], label="dữ liệu"
    )
    verify_checksum(
        protocol.resolve(cfg["processed.split_file"]), cfg["processed.split_sha256"], label="file chia tập"
    )
    return {
        "dataset_file": str(cfg["processed.dataset_file"]),
        "dataset_sha256": cfg["processed.dataset_sha256"],
        "split_file": str(cfg["processed.split_file"]),
        "split_sha256": cfg["processed.split_sha256"],
    }


def load_split(
    protocol: Protocol | None = None,
    *,
    include_test: bool = False,
    columns: Sequence[str] | None = None,
) -> Split:
    """Trả về train/val (và test nếu được phép) theo giao thức.

    - Checksum lệch thì báo ChecksumMismatchError.
    - include_test=True chỉ hợp lệ khi `test_set_open: true` (Cổng 3).
    - columns: chỉ lấy một tập con đặc trưng (ví dụ top-k từ SHAP); None = tất cả.
    """
    protocol = protocol or load_protocol()
    if include_test and protocol.get("test_set_open", default=False) is not True:
        raise TestSetLockedError(
            "Tập test đang khóa. Chỉ mở ở Cổng 3 bằng một commit đặt `test_set_open: true` "
            "trong configs/protocol.yaml (cả nhóm đồng ý)."
        )
    data = verify_processed_data(protocol)
    target = protocol.get("target")
    class_names = validate_class_names(protocol.get("class_names"))
    dataset_path = protocol.resolve(data["dataset_file"])

    split = pd.read_parquet(protocol.resolve(data["split_file"]))
    fold_codes = _validated_fold_codes(split)
    all_features = [c for c in pq.read_schema(dataset_path).names if c not in (*METADATA_COLUMNS, target)]
    features = _select_features(all_features, columns)

    table = pq.read_table(dataset_path, columns=[ROW_ID_COLUMN, *features, target], memory_map=True)
    if not np.array_equal(table.column(ROW_ID_COLUMN).to_numpy(), split[ROW_ID_COLUMN].to_numpy()):
        raise ProtocolError("dataset.parquet và split.parquet không khớp row_id — hãy tải lại cả hai file.")

    def part(fold: str) -> tuple[pd.DataFrame, np.ndarray]:
        rows = table.take(pa.array(np.flatnonzero(fold_codes == _FOLD_CODE[fold])))
        X = rows.select(features).to_pandas()
        return X, _encode_labels(rows.column(target).to_pandas(), class_names)

    X_train, y_train = part("train")
    X_val, y_val = part("val")
    X_test, y_test = part("test") if include_test else (None, None)
    return Split(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_names=class_names,
        feature_names=tuple(features),
        X_test=X_test,
        y_test=y_test,
    )


def _validated_fold_codes(split: pd.DataFrame) -> np.ndarray:
    """Kiểm tra file chia tập và trả về mã fold của từng dòng."""
    if not split[ROW_ID_COLUMN].is_unique:
        raise ProtocolError("split.parquet có row_id bị trùng.")
    folds = split[FOLD_COLUMN].astype("category")
    unknown = sorted(set(folds.cat.categories) - set(FOLD_NAMES))
    if unknown or folds.isna().any():
        raise ProtocolError(
            f"split.parquet có giá trị fold không hợp lệ: {unknown or ['<rỗng>']} "
            f"(hợp lệ: {', '.join(FOLD_NAMES)})."
        )
    lookup = np.array([_FOLD_CODE[name] for name in folds.cat.categories], dtype=np.int8)
    codes = lookup[folds.cat.codes.to_numpy()]
    for fold in ("train", "val"):
        if not (codes == _FOLD_CODE[fold]).any():
            raise ProtocolError(f"split.parquet không có dòng nào thuộc fold '{fold}'.")
    return codes


def _encode_labels(labels: pd.Series, class_names: tuple[str, ...]) -> np.ndarray:
    codes = pd.Categorical(labels, categories=list(class_names)).codes
    if (codes < 0).any():
        raise ProtocolError("Dữ liệu có nhãn không nằm trong class_names của giao thức.")
    return codes.astype(np.int64)


def _select_features(all_features: list[str], columns: Sequence[str] | None) -> list[str]:
    if columns is None:
        return all_features
    if len(set(columns)) != len(columns):
        raise ProtocolError("Danh sách đặc trưng có cột bị trùng.")
    unknown = [c for c in columns if c not in all_features]
    if unknown:
        raise ProtocolError(f"Đặc trưng không tồn tại trong dữ liệu đã xử lý: {', '.join(unknown)}")
    return list(columns)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser(prog="python -m src.data", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    checksum_cmd = sub.add_parser("checksum", help="in sha256 của một hoặc nhiều file")
    checksum_cmd.add_argument("files", nargs="+", type=Path)
    prepare_cmd = sub.add_parser("prepare", help="tạo data/processed/{dataset,split}.parquet")
    prepare_cmd.add_argument("--protocol", type=Path, default=None, help="đường dẫn protocol.yaml")
    prepare_cmd.add_argument("--overwrite", action="store_true", help="cho phép ghi đè file đã có")
    args = parser.parse_args(argv)

    try:
        if args.command == "checksum":
            for path in args.files:
                print(f"{sha256_file(path)}  {path}")
            return 0
        protocol = load_protocol(args.protocol) if args.protocol else load_protocol()
        summary = prepare_data(protocol, overwrite=args.overwrite)
    except (ProtocolError, FileNotFoundError, FileExistsError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        "\nDán hai checksum dưới đây vào mục `processed` của configs/protocol.yaml, commit,"
        " rồi tải dataset.parquet + split.parquet lên Drive chung (bước 4):"
    )
    print(f"  dataset_sha256: {summary['checksums']['dataset_sha256']}")
    print(f"  split_sha256: {summary['checksums']['split_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

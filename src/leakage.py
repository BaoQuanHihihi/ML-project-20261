"""Chẩn đoán rò rỉ bổ sung cho B03, chỉ dùng train/val (test vẫn khóa).

    python -m src.leakage

Cây nông (python -m src.experiment dtree, configs/b03/) trả lời "cả bảng có cột nào quá mạnh không".
File này trả lời thêm ba câu hỏi:
1. Từng cột riêng lẻ: một cây độ sâu ≤ 3 chỉ dùng cột đó đạt macro-F1 val bao nhiêu? Theil's U trên train?
2. Dấu vân tay: có giá trị nào của một cột gần như chỉ thuộc một lớp (purity ≥ 95%, ít nhất 20 dòng train)
   và phủ phần lớn lớp đó không? Ví dụ TTL = 71/234 chỉ có ở `dos` (B01).
3. Dấu vết sửa dữ liệu (D15): các dòng bị sửa hoặc lệch quy tắc nProbe có lệch theo lớp không?

Kết quả ghi vào runs/leakage/<thời gian>_leakage_<commit>/leakage.json, kèm meta.json để tái lập.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from src.data import load_split
from src.experiment import (
    RUNS_DIR_NAME,
    DirtyWorktreeError,
    installed_packages,
    machine_info,
    make_run_dir,
    require_clean_commit,
)
from src.protocol import PROJECT_ROOT, ProtocolError, load_protocol, use_utf8_console
from src.repair import MIN_IP_PACKET_BYTES, THROUGHPUT_STEP_BPS

SINGLE_FEATURE_DEPTH = 3
FINGERPRINT_MIN_ROWS = 20
FINGERPRINT_MIN_PURITY = 0.95
RARE_CLASSES = ("dos", "backdoor", "mitm", "ransomware")


def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def theils_u(x: pd.Series, y: np.ndarray, n_classes: int) -> float:
    """U(Y|X) = (H(Y) − H(Y|X)) / H(Y): tỷ lệ bất định về nhãn mà một cột (coi như rời rạc) giải thích được."""
    h_y = _entropy(np.bincount(y, minlength=n_classes).astype(float))
    if h_y == 0:
        return 0.0
    table = pd.crosstab(x.to_numpy(), y).to_numpy().astype(float)
    sizes = table.sum(axis=1)
    h_y_given_x = sum(size / len(y) * _entropy(row) for size, row in zip(sizes, table))
    return float((h_y - h_y_given_x) / h_y)


def single_feature_scores(split, *, seed: int = 0) -> list[dict[str, Any]]:
    """Mỗi cột: cây độ sâu ≤ 3 chỉ dùng cột đó (thường và class_weight=balanced), Theil's U trên train."""
    labels = np.arange(len(split.class_names))
    rows = []
    for feature in split.feature_names:
        row: dict[str, Any] = {
            "feature": feature,
            "n_unique_train": int(split.X_train[feature].nunique()),
            "theils_u_train": theils_u(split.X_train[feature], split.y_train, len(labels)),
        }
        for key, class_weight in (("macro_f1_val", None), ("macro_f1_val_balanced", "balanced")):
            tree = DecisionTreeClassifier(
                max_depth=SINGLE_FEATURE_DEPTH, class_weight=class_weight, random_state=seed
            )
            tree.fit(split.X_train[[feature]], split.y_train)
            pred = tree.predict(split.X_val[[feature]])
            row[key] = float(f1_score(split.y_val, pred, labels=labels, average="macro", zero_division=0))
        rows.append(row)
    return sorted(rows, key=lambda r: -r["macro_f1_val_balanced"])


def fingerprints(
    X: pd.DataFrame,
    y: np.ndarray,
    class_names: Sequence[str],
    *,
    classes: Sequence[str] = RARE_CLASSES,
    min_rows: int = FINGERPRINT_MIN_ROWS,
    min_purity: float = FINGERPRINT_MIN_PURITY,
) -> dict[str, list[dict[str, Any]]]:
    """Với mỗi lớp: các cột có giá trị 'thuần' (≥ min_rows dòng, ≥ min_purity thuộc lớp đó), xếp theo độ phủ.

    Độ phủ = tỷ lệ dòng của lớp rơi vào các giá trị thuần đó. Độ phủ cao nghĩa là chỉ một cột tra bảng đã
    nhận ra phần lớn lớp: cần xem giá trị đó là hành vi thật hay dấu vết của máy/công cụ trong testbed.
    """
    result: dict[str, list[dict[str, Any]]] = {}
    for name in classes:
        code = list(class_names).index(name)
        is_class = y == code
        n_class = int(is_class.sum())
        found = []
        for feature in X.columns:
            frame = pd.DataFrame({"v": X[feature].to_numpy(), "c": is_class})
            stats = frame.groupby("v", sort=False)["c"].agg(["size", "sum"])
            pure = stats[(stats["size"] >= min_rows) & (stats["sum"] / stats["size"] >= min_purity)]
            covered = int(pure["sum"].sum())
            if covered == 0:
                continue
            top = pure.sort_values("sum", ascending=False).head(3)
            found.append(
                {
                    "feature": feature,
                    "coverage": covered / n_class if n_class else 0.0,
                    "n_pure_values": int(len(pure)),
                    "top_values": [
                        {"value": float(v), "rows": int(r["size"]), "purity": float(r["sum"] / r["size"])}
                        for v, r in top.iterrows()
                    ],
                }
            )
        result[name] = sorted(found, key=lambda f: -f["coverage"])[:5]
    return result


def repair_marker_masks(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Dòng nào mang dấu vết của lỗi nProbe hoặc phép sửa D15 (xem 'Rủi ro còn lại' của D15).

    - in_bytes_at_lower_bound: IN_BYTES đúng bằng IN_PKTS × max(SHORTEST_FLOW_PKT, 20), giá trị mà phép sửa
      in_bytes_lower_bound gán vào. Đây chỉ là cận trên của số dòng bị sửa: flow 1 gói hoặc có mọi gói chiều vào
      cùng cỡ gói ngắn nhất cũng tự nhiên thỏa đẳng thức này (phần lớn `dos`, `mitm`, `Benign`), xem D11.
    - throughput_rule_broken: DURATION_IN = 0 nhưng SRC_TO_DST_AVG_THROUGHPUT ≠ IN_BYTES × 8000.
    - flow_duration_zero_but_dir_positive: FLOW_DURATION_MILLISECONDS = 0 trong khi DURATION_IN/OUT > 0.
    """

    def col(name: str) -> np.ndarray:
        return X[name].to_numpy(dtype=np.int64)

    return {
        "in_bytes_at_lower_bound": col("IN_BYTES")
        == col("IN_PKTS") * np.maximum(col("SHORTEST_FLOW_PKT"), MIN_IP_PACKET_BYTES),
        "throughput_rule_broken": (col("DURATION_IN") == 0)
        & (col("SRC_TO_DST_AVG_THROUGHPUT") != col("IN_BYTES") * THROUGHPUT_STEP_BPS),
        "flow_duration_zero_but_dir_positive": (col("FLOW_DURATION_MILLISECONDS") == 0)
        & (np.maximum(col("DURATION_IN"), col("DURATION_OUT")) > 0),
    }


def repair_markers(X: pd.DataFrame, y: np.ndarray, class_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Tỷ lệ dòng mỗi lớp mang từng dấu vết của repair_marker_masks."""
    return {
        marker: {
            name: float(mask[y == code].mean()) if (y == code).any() else 0.0
            for code, name in enumerate(class_names)
        }
        for marker, mask in repair_marker_masks(X).items()
    }


def run(project_root: Path = PROJECT_ROOT) -> Path:
    root = Path(project_root).resolve()
    commit = require_clean_commit(root)
    protocol = load_protocol(root / "configs" / "protocol.yaml", root=root)
    split = load_split(protocol)  # chỉ train/val
    report = {
        "n_train": int(len(split.y_train)),
        "n_val": int(len(split.y_val)),
        "single_feature": single_feature_scores(split),
        "fingerprints_train": fingerprints(split.X_train, split.y_train, split.class_names),
        "repair_markers_train": repair_markers(split.X_train, split.y_train, split.class_names),
    }
    run_dir = make_run_dir(root / RUNS_DIR_NAME, "leakage", commit, datetime.now())
    meta = {
        "run_id": run_dir.name,
        "commit": commit,
        "data": {k: protocol.get(f"processed.{k}") for k in ("dataset_sha256", "split_sha256")},
        "packages": installed_packages(),
        "machine": machine_info(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "leakage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_report(report, run_dir)
    return run_dir


def _print_report(report: dict[str, Any], run_dir: Path) -> None:
    print(f"\n=== Từng cột riêng lẻ (cây độ sâu ≤ {SINGLE_FEATURE_DEPTH}, macro-F1 val)")
    print(f"{'cột':32s} {'U train':>8s} {'F1':>7s} {'F1 bal':>7s} {'#giá trị':>9s}")
    for r in report["single_feature"]:
        print(
            f"{r['feature']:32s} {r['theils_u_train']:8.4f} {r['macro_f1_val']:7.4f} "
            f"{r['macro_f1_val_balanced']:7.4f} {r['n_unique_train']:9d}"
        )
    print("\n=== Dấu vân tay của lớp hiếm trên train (độ phủ của các giá trị thuần ≥ 95%)")
    for name, items in report["fingerprints_train"].items():
        text = ", ".join(f"{i['feature']} {i['coverage']:.1%}" for i in items) or "không có"
        print(f"{name:12s} {text}")
    print("\n=== Dấu vết lỗi nProbe / phép sửa D15 trên train (tỷ lệ dòng mỗi lớp)")
    for marker, shares in report["repair_markers_train"].items():
        print(f"{marker}: " + ", ".join(f"{k} {v:.1%}" for k, v in shares.items()))
    print(f"\nKết quả: {run_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_console()
    argparse.ArgumentParser(prog="python -m src.leakage", description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        run()
    except (DirtyWorktreeError, ProtocolError, FileNotFoundError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Fixture dùng chung: dữ liệu tổng hợp nhỏ mô phỏng NF-ToN-IoT-v2 và một dự án tạm đầy đủ."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import prepare_data
from src.protocol import load_protocol, sha256_file

CLASS_NAMES = ["Benign", "ddos", "ransomware"]
ROWS_PER_CLASS = {"Benign": 300, "ddos": 200, "ransomware": 40}
DUPLICATE_ROWS = 25
DROP_COLUMNS = ["Label", "IPV4_SRC_ADDR", "L4_SRC_PORT"]


def make_raw_frame(seed: int = 0) -> pd.DataFrame:
    """Tạo bảng giống CSV gốc: có cột định danh, nhãn nhị phân, nhãn đa lớp và vài dòng trùng."""
    rng = np.random.default_rng(seed)
    parts = []
    for class_index, (name, n_rows) in enumerate(ROWS_PER_CLASS.items()):
        parts.append(
            pd.DataFrame(
                {
                    "IPV4_SRC_ADDR": [f"192.168.1.{class_index}"] * n_rows,
                    "L4_SRC_PORT": rng.integers(1024, 65535, n_rows),
                    "IN_BYTES": rng.integers(0, 10_000, n_rows) + class_index * 10_000,
                    "OUT_BYTES": rng.integers(0, 5_000, n_rows),
                    "FLOW_DURATION_MILLISECONDS": rng.integers(0, 4_000_000, n_rows),
                    "SRC_TO_DST_SECOND_BYTES": rng.random(n_rows) * 1e6,
                    "Label": [0 if name == "Benign" else 1] * n_rows,
                    "Attack": [name] * n_rows,
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    duplicates = frame.sample(n=DUPLICATE_ROWS, random_state=seed)
    return pd.concat([frame, duplicates], ignore_index=True)


def base_protocol(raw_sha256: str) -> dict[str, Any]:
    return {
        "dataset": {
            "name": "synthetic",
            "source_url": "local",
            "raw_file": "data/raw/raw.csv",
            "raw_sha256": raw_sha256,
        },
        "shared_drive_url": None,
        "target": "Attack",
        "class_names": list(CLASS_NAMES),
        "drop_columns": list(DROP_COLUMNS),
        "deduplicate": True,
        "split": {
            "method": "stratified_random",
            "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
            "seed": 42,
        },
        "train_sampling": None,
        "processed": {
            "dataset_file": "data/processed/dataset.parquet",
            "dataset_sha256": "TBD — cần duyệt",
            "split_file": "data/processed/split.parquet",
            "split_sha256": "TBD — cần duyệt",
        },
        "seeds": [0, 1],
        "tuning_budget": None,
        "primary_metric": "macro_f1",
        "test_set_open": False,
    }


def write_yaml(path: Path, content: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def update_protocol(root: Path, **changes: Any) -> Path:
    """Ghi đè vài khóa cấp 1 của protocol.yaml (tạo dict mới, không sửa tại chỗ)."""
    path = root / "configs" / "protocol.yaml"
    current = yaml.safe_load(path.read_text(encoding="utf-8"))
    return write_yaml(path, {**current, **changes})


def replace_raw(root: Path, frame: pd.DataFrame) -> None:
    """Thay CSV gốc của dự án tạm và cập nhật checksum gốc trong giao thức."""
    raw_path = root / "data" / "raw" / "raw.csv"
    frame.to_csv(raw_path, index=False)
    protocol_path = root / "configs" / "protocol.yaml"
    current = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    update_protocol(root, dataset={**current["dataset"], "raw_sha256": sha256_file(raw_path)})


def refresh_processed_checksums(root: Path) -> None:
    """Ghi checksum hiện tại của dataset.parquet và split.parquet vào giao thức."""
    protocol_path = root / "configs" / "protocol.yaml"
    current = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    processed_dir = root / "data" / "processed"
    update_protocol(
        root,
        processed={
            **current["processed"],
            "dataset_sha256": sha256_file(processed_dir / "dataset.parquet"),
            "split_sha256": sha256_file(processed_dir / "split.parquet"),
        },
    )


@pytest.fixture
def raw_project(tmp_path: Path) -> Path:
    """Dự án tạm có CSV gốc và giao thức đã điền checksum gốc (chưa chạy prepare)."""
    raw_path = tmp_path / "data" / "raw" / "raw.csv"
    raw_path.parent.mkdir(parents=True)
    make_raw_frame().to_csv(raw_path, index=False)
    write_yaml(tmp_path / "configs" / "protocol.yaml", base_protocol(sha256_file(raw_path)))
    return tmp_path


@pytest.fixture
def ready_project(raw_project: Path) -> Path:
    """Dự án tạm đã chạy prepare và đã ghi checksum dữ liệu xử lý vào giao thức."""
    prepare_data(load_protocol(raw_project / "configs" / "protocol.yaml"))
    refresh_processed_checksums(raw_project)
    return raw_project


def git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


@pytest.fixture
def git_project(ready_project: Path) -> Path:
    """Dự án tạm là một repo git sạch: data/ và runs/ bị gitignore, có config mô hình 'fake'."""
    root = ready_project
    (root / ".gitignore").write_text("data/\nruns/\n", encoding="utf-8")
    write_yaml(root / "configs" / "fake.yaml", {"model": "fake", "features": "all", "params": {}})
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "user.name", "Test")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root

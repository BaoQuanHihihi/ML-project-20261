"""Phần dùng chung của các script làm sau Cổng 3 (B12, B13, B16–B18): kiểm tra run val, ghi hồ sơ run.

Các script này chỉ dùng train/val (D18–D20). B12, B13, B18 nạp mô hình đã lưu trong runs/; B16, B17 train mô hình
mới nhưng không đổi cấu hình cuối.
"""

from __future__ import annotations

import json
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping

from src.experiment import (
    RUNS_DIR_NAME,
    _now,
    _write_json,
    installed_packages,
    machine_info,
    make_run_dir,
)
from src.protocol import Protocol

EVALUATED_ON = "val"
CHECKSUM_KEYS = ("dataset_sha256", "split_sha256")


class SourceRunError(RuntimeError):
    """Run nguồn thiếu, chưa hoàn tất, chấm trên test hoặc chạy trên dữ liệu khác."""


def require_val_run(run_dir: Path, protocol: Protocol) -> dict[str, Any]:
    """Trả về meta.json của run nguồn; từ chối run chấm trên test để phân tích không nhìn vào test (D18)."""
    meta_path = Path(run_dir) / "meta.json"
    if not meta_path.exists():
        raise SourceRunError(f"Không tìm thấy meta.json trong run: {run_dir}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SourceRunError(f"File JSON hỏng: {meta_path} ({error})") from error
    name = Path(run_dir).name
    if meta.get("status") != "completed":
        raise SourceRunError(f"Run {name} chưa hoàn tất (status={meta.get('status')!r}).")
    if meta.get("evaluated_on") != EVALUATED_ON:
        raise SourceRunError(
            f"Run {name} chấm trên {meta.get('evaluated_on')!r}; phân tích này chỉ dùng run val (D18)."
        )
    data = meta.get("data") or {}
    if any(data.get(key) != protocol.get(f"processed.{key}") for key in CHECKSUM_KEYS):
        raise SourceRunError(f"Run {name} lệch checksum dữ liệu so với giao thức.")
    return meta


@contextmanager
def analysis_run(
    root: Path, name: str, commit: str, protocol: Protocol, details: Mapping[str, Any]
) -> Iterator[Path]:
    """Tạo runs/<name>/<thời gian>_<name>_<commit>/ và ghi meta.json (running → completed hoặc failed)."""
    run_dir = make_run_dir(root / RUNS_DIR_NAME, name, commit, datetime.now())
    meta = {
        "run_id": run_dir.name,
        "commit": commit,
        "evaluated_on": EVALUATED_ON,
        "after_test_opened": bool(protocol.get("test_set_open", default=False)),
        **details,
        "data": {key: protocol.get(f"processed.{key}") for key in CHECKSUM_KEYS},
        "packages": installed_packages(),
        "machine": machine_info(),
        "started_at": _now(),
    }
    meta_path = run_dir / "meta.json"
    _write_json(meta_path, {**meta, "status": "running", "finished_at": None})
    try:
        yield run_dir
    except BaseException:
        failure = {"status": "failed", "error": traceback.format_exc(), "finished_at": _now()}
        _write_json(meta_path, {**meta, **failure})
        raise
    _write_json(meta_path, {**meta, "status": "completed", "finished_at": _now()})

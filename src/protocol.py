"""Giao thức đánh giá: đọc configs/protocol.yaml, chặn giá trị TBD, kiểm tra checksum.

Giao thức là thỏa thuận chung của mọi mô hình và mọi thí nghiệm. File này chỉ ĐỌC và
KIỂM TRA giao thức; muốn đổi giá trị phải được cả nhóm đồng ý (xem docs/evaluation_protocol.md).
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOCOL_PATH = PROJECT_ROOT / "configs" / "protocol.yaml"
TBD_PREFIX = "TBD"
_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_MISSING = object()  # require(): trường không có trong giao thức
_NO_DEFAULT = object()  # get(): không truyền default → thiếu trường thì báo KeyError


class ProtocolError(Exception):
    """Lỗi chung khi giao thức không hợp lệ hoặc bị vi phạm."""


class ProtocolNotReadyError(ProtocolError):
    """Trường cần dùng còn TBD hoặc chưa có trong giao thức."""


class ChecksumMismatchError(ProtocolError):
    """Checksum của file không khớp giá trị ghi trong giao thức."""


class TestSetLockedError(ProtocolError):
    """Tập test đang bị khóa (chỉ mở ở Cổng 3)."""

    __test__ = False  # để pytest không coi đây là lớp test


def is_tbd(value: Any) -> bool:
    return isinstance(value, str) and value.strip().startswith(TBD_PREFIX)


def find_tbd(value: Any, prefix: str = "") -> list[str]:
    """Trả về đường dẫn (dạng 'a.b', 'c[1]') của mọi giá trị TBD bên trong value."""
    if is_tbd(value):
        return [prefix or "<gốc>"]
    if isinstance(value, Mapping):
        found: list[str] = []
        for key, item in value.items():
            found.extend(find_tbd(item, f"{prefix}.{key}" if prefix else str(key)))
        return found
    if isinstance(value, (list, tuple)):
        found = []
        for index, item in enumerate(value):
            found.extend(find_tbd(item, f"{prefix}[{index}]"))
        return found
    return []


def _freeze(value: Any) -> Any:
    """Đổi dict → MappingProxyType và list → tuple (đệ quy) để giao thức không bị sửa trong lúc chạy."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class Protocol:
    """Giao thức đã đọc. `values` chỉ đọc; `root` là thư mục gốc dự án để giải đường dẫn tương đối."""

    values: Mapping[str, Any]
    path: Path
    root: Path

    def get(self, key: str, default: Any = _NO_DEFAULT) -> Any:
        """Lấy giá trị theo khóa dạng 'split.seed'."""
        node: Any = self.values
        for part in key.split("."):
            if not isinstance(node, Mapping) or part not in node:
                if default is _NO_DEFAULT:
                    raise KeyError(f"Giao thức không có trường '{key}'")
                return default
            node = node[part]
        return node

    def require(self, *keys: str) -> dict[str, Any]:
        """Trả về {khóa: giá trị}; báo lỗi liệt kê MỌI trường còn TBD hoặc bị thiếu."""
        not_ready: list[str] = []
        values: dict[str, Any] = {}
        for key in keys:
            value = self.get(key, default=_MISSING)
            if value is _MISSING:
                not_ready.append(f"{key} (chưa có)")
                continue
            tbd_paths = find_tbd(value, key)
            if tbd_paths:
                not_ready.extend(tbd_paths)
                continue
            values[key] = value
        if not_ready:
            raise ProtocolNotReadyError(
                f"Giao thức ({self.path}) chưa sẵn sàng, các trường sau còn TBD hoặc thiếu: "
                + ", ".join(not_ready)
                + ". Chốt giá trị (cả nhóm đồng ý), ghi vào protocol.yaml và docs/decisions.md rồi chạy lại."
            )
        return values

    def resolve(self, relative_path: str | Path) -> Path:
        path = Path(relative_path)
        return path if path.is_absolute() else self.root / path


def load_protocol(path: str | Path = DEFAULT_PROTOCOL_PATH, root: str | Path | None = None) -> Protocol:
    """Đọc protocol.yaml. Mặc định thư mục gốc dự án là thư mục cha của configs/."""
    protocol_path = Path(path).resolve()
    if not protocol_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file giao thức: {protocol_path}")
    content = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(content, Mapping):
        raise ProtocolError(f"File giao thức {protocol_path} phải là một mapping YAML.")
    project_root = Path(root).resolve() if root is not None else protocol_path.parent.parent
    return Protocol(values=_freeze(content), path=protocol_path, root=project_root)


def sha256_file(path: str | Path) -> str:
    """SHA-256 của file, đọc theo khối để không phải nạp file vài GB vào RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: str | Path, expected: str, *, label: str) -> None:
    """Báo lỗi nếu file không tồn tại hoặc checksum khác giá trị trong giao thức."""
    expected = str(expected).strip().lower()
    if not _SHA256_PATTERN.fullmatch(expected):
        raise ProtocolError(
            f"Checksum {label} trong giao thức không đúng định dạng sha256 (64 ký tự hex, đặt trong dấu nháy)."
        )
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file {label}: {file_path}. "
            "Tải từ Drive chung (shared_drive_url trong protocol.yaml) hoặc chạy `python -m src.data prepare`."
        )
    actual = sha256_file(file_path)
    if actual != expected:
        raise ChecksumMismatchError(
            f"Checksum {label} không khớp giao thức — có thể bạn đang dùng sai dữ liệu.\n"
            f"  file:      {file_path}\n"
            f"  giao thức: {expected}\n"
            f"  thực tế:   {actual}\n"
            "Tải lại đúng file từ Drive chung; KHÔNG sửa checksum trong giao thức nếu nhóm chưa đồng ý."
        )


def use_utf8_console() -> None:
    """Ép stdout/stderr dùng UTF-8 để in tiếng Việt không lỗi trên Windows (console cp1252, …)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

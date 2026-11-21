import hashlib
from pathlib import Path

import pytest

from src.protocol import (
    ChecksumMismatchError,
    ProtocolError,
    ProtocolNotReadyError,
    find_tbd,
    load_protocol,
    sha256_file,
    verify_checksum,
)
from tests.conftest import base_protocol, write_yaml


def _write(tmp_path: Path, content: dict) -> Path:
    return write_yaml(tmp_path / "configs" / "protocol.yaml", content)


def test_load_protocol_reads_nested_values_and_resolves_root(tmp_path):
    path = _write(tmp_path, base_protocol("abc"))

    protocol = load_protocol(path)

    assert protocol.get("split.seed") == 42
    assert protocol.get("dataset.raw_sha256") == "abc"
    assert protocol.root == tmp_path
    assert protocol.resolve("data/raw/raw.csv") == tmp_path / "data" / "raw" / "raw.csv"


def test_protocol_values_are_read_only(tmp_path):
    protocol = load_protocol(_write(tmp_path, base_protocol("abc")))

    with pytest.raises(TypeError):
        protocol.get("split")["seed"] = 1
    with pytest.raises(TypeError):
        protocol.get("class_names")[0] = "x"


def test_find_tbd_reports_nested_paths():
    content = {"a": "TBD — cần duyệt", "b": {"c": 1, "d": "TBD"}, "e": ["x", "TBD"]}

    assert find_tbd(content) == ["a", "b.d", "e[1]"]


def test_require_returns_values_when_ready(tmp_path):
    protocol = load_protocol(_write(tmp_path, base_protocol("abc")))

    values = protocol.require("target", "split.seed")

    assert values == {"target": "Attack", "split.seed": 42}


def test_require_lists_every_tbd_or_missing_field(tmp_path):
    content = {**base_protocol("TBD — cần duyệt"), "seeds": "TBD — cần duyệt"}
    protocol = load_protocol(_write(tmp_path, content))

    with pytest.raises(ProtocolNotReadyError) as excinfo:
        protocol.require("dataset.raw_sha256", "seeds", "not.there", "target")

    message = str(excinfo.value)
    assert "dataset.raw_sha256" in message
    assert "seeds" in message
    assert "not.there" in message
    assert "target" not in message.split(":", 1)[1]


def test_load_protocol_missing_file_has_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="giao thức"):
        load_protocol(tmp_path / "configs" / "protocol.yaml")


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"nf-ton-iot" * 1000)

    assert sha256_file(path) == hashlib.sha256(b"nf-ton-iot" * 1000).hexdigest()


def test_verify_checksum_passes_and_fails(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"data")
    good = hashlib.sha256(b"data").hexdigest()

    verify_checksum(path, good, label="dữ liệu")
    with pytest.raises(ChecksumMismatchError, match="sai dữ liệu"):
        verify_checksum(path, "0" * 64, label="dữ liệu")


def test_verify_checksum_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Drive"):
        verify_checksum(tmp_path / "missing.parquet", "0" * 64, label="dữ liệu")


@pytest.mark.parametrize("expected", ["abc", 12345, "g" * 64])
def test_verify_checksum_rejects_malformed_expected_value(tmp_path, expected):
    path = tmp_path / "f.bin"
    path.write_bytes(b"data")

    with pytest.raises(ProtocolError, match="định dạng"):
        verify_checksum(path, expected, label="dữ liệu")


def test_verify_checksum_ignores_case_and_whitespace(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"data")

    verify_checksum(path, "  " + hashlib.sha256(b"data").hexdigest().upper() + "\n", label="dữ liệu")

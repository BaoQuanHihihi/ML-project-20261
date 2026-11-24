import pandas as pd
import pytest

import src.eda as eda
from src.protocol import load_protocol


def test_questions_cover_q1_to_q8_in_order():
    assert list(eda.QUESTIONS) == [f"q{i}" for i in range(1, 9)]


def test_list_prints_questions_without_loading_data(capsys, monkeypatch):
    def fail_load(*args, **kwargs):
        raise AssertionError("--list không được nạp dữ liệu")

    monkeypatch.setattr(eda, "load_raw", fail_load)

    assert eda.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "Q1" in out and "Q8" in out


def test_unknown_question_is_rejected():
    with pytest.raises(SystemExit):
        eda.main(["q9"])


def test_load_raw_creates_raw_table_with_every_csv_row(raw_project, tmp_path):
    protocol = load_protocol(raw_project / "configs" / "protocol.yaml")
    expected = pd.read_csv(raw_project / "data" / "raw" / "raw.csv")

    con = eda.load_raw(protocol, work_dir=tmp_path / "work", memory_limit="1GB")

    assert con.execute("SELECT count(*) FROM raw").fetchone()[0] == len(expected)
    columns = [row[0] for row in con.execute("DESCRIBE raw").fetchall()]
    assert columns == list(expected.columns)
    assert con.execute("SELECT current_setting('memory_limit')").fetchone()[0] != ""
    con.close()


def test_runs_selected_questions_only(raw_project, monkeypatch, capsys):
    monkeypatch.setattr(eda, "PROJECT_ROOT", raw_project)

    assert eda.main(["q2", "q3"]) == 0

    out = capsys.readouterr().out
    assert "Q2" in out and "Q3" in out and "Q1." not in out


def test_memory_limit_option_is_passed_to_duckdb(raw_project, monkeypatch):
    monkeypatch.setattr(eda, "PROJECT_ROOT", raw_project)
    seen = {}
    real_load = eda.load_raw

    def spy(protocol, *, work_dir, memory_limit):
        seen["memory_limit"] = memory_limit
        return real_load(protocol, work_dir=work_dir, memory_limit=memory_limit)

    monkeypatch.setattr(eda, "load_raw", spy)

    assert eda.main(["q1", "--memory-limit", "512MB"]) == 0
    assert seen["memory_limit"] == "512MB"


@pytest.mark.parametrize("value", ["1G", "abc", "1GB; DROP TABLE raw"])
def test_invalid_memory_limit_is_rejected(value):
    with pytest.raises(SystemExit):
        eda.main(["q1", "--memory-limit", value])


def test_missing_raw_file_reports_error(raw_project, monkeypatch, capsys):
    monkeypatch.setattr(eda, "PROJECT_ROOT", raw_project)
    (raw_project / "data" / "raw" / "raw.csv").unlink()

    assert eda.main(["q1"]) == 1
    assert "không tồn tại" in capsys.readouterr().err

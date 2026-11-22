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


def test_load_raw_reads_csv_from_protocol(raw_project):
    protocol = load_protocol(raw_project / "configs" / "protocol.yaml")

    frame = eda.load_raw(protocol)

    assert "Attack" in frame.columns and len(frame) > 0


def test_runs_selected_questions_only(raw_project, monkeypatch, capsys):
    monkeypatch.setattr(eda, "PROJECT_ROOT", raw_project)

    assert eda.main(["q2", "q3"]) == 0

    out = capsys.readouterr().out
    assert "Q2" in out and "Q3" in out and "Q1." not in out


def test_missing_raw_file_reports_error(raw_project, monkeypatch, capsys):
    monkeypatch.setattr(eda, "PROJECT_ROOT", raw_project)
    (raw_project / "data" / "raw" / "raw.csv").unlink()

    assert eda.main(["q1"]) == 1
    assert "không tồn tại" in capsys.readouterr().err

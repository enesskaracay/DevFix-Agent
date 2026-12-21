import json

from devfix_agent.cli import main


def test_cli_json_missing_dependency(tmp_path, capsys):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    code = main([
        str(tmp_path),
        "--error",
        "ModuleNotFoundError: No module named 'yaml'",
        "--json",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["project"] == str(tmp_path.resolve())
    assert payload["findings"]
    assert payload["project_metadata"]["requirement_files"] == ["requirements.txt"]
    assert payload["project_metadata"]["requirements.txt"] == {"dependency_count": 1}


def test_cli_fix_mode(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    code = main([
        str(tmp_path),
        "--error",
        "No module named 'yaml'",
        "--fix",
        "--attempts",
        "1",
        "--json",
    ])
    assert "PyYAML" in (tmp_path / "requirements.txt").read_text(encoding="utf-8")


def test_cli_rejects_log_outside_project(tmp_path, tmp_path_factory, capsys):
    outside_project = tmp_path_factory.mktemp("outside-log")
    log = outside_project / "error.log"
    log.write_text("password=do-not-print\n", encoding="utf-8")
    code = main([str(tmp_path), "--log", str(log)])
    output = capsys.readouterr()
    assert code == 2
    assert "Path escapes project root" in output.err
    assert "do-not-print" not in output.err


def test_cli_redacts_error_text_and_prints_change_preview(tmp_path, capsys):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    code = main([
        str(tmp_path),
        "--error",
        "password='sensitive value'; ModuleNotFoundError: No module named 'yaml'",
    ])
    output = capsys.readouterr().out
    assert code == 1
    assert "sensitive value" not in output
    assert "Change preview: PyYAML" in output

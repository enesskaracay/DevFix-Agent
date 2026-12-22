import json
import os
import subprocess
import sys
from pathlib import Path

from devfix_agent.cli import main


def test_cli_json_missing_dependency(tmp_path, capsys):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    code = main([
        str(tmp_path),
        "--error",
        "ModuleNotFoundError: No module named 'yaml'",
        "--json",
        "--provider",
        "deterministic",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["project"] == str(tmp_path.resolve())
    assert payload["findings"]
    assert payload["project_metadata"]["requirement_files"] == ["requirements.txt"]
    assert payload["project_metadata"]["requirements.txt"] == {"dependency_count": 1}


def test_cli_fix_mode(tmp_path, monkeypatch):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    source = tmp_path / "app.py"
    source.write_text("import yaml\n", encoding="utf-8")
    monkeypatch.setattr(
        "devfix_agent.tools.ToolManager.run",
        lambda _tools, _command: (
            1,
            "",
            f'Traceback: File "{source}", line 1, in <module>\n'
            "ModuleNotFoundError: No module named 'yaml'",
        ),
    )
    code = main([
        str(tmp_path),
        "--command",
        "python -m pytest",
        "--fix",
        "--attempts",
        "1",
        "--provider",
        "deterministic",
    ])
    assert "PyYAML" in (tmp_path / "requirements.txt").read_text(encoding="utf-8")


def test_cli_rejects_log_outside_project(tmp_path, tmp_path_factory, capsys):
    outside_project = tmp_path_factory.mktemp("outside-log")
    log = outside_project / "error.log"
    log.write_text("password=do-not-print\n", encoding="utf-8")
    code = main([str(tmp_path), "--log", str(log), "--provider", "deterministic"])
    output = capsys.readouterr()
    assert code == 2
    assert "Path escapes project root" in output.err
    assert "do-not-print" not in output.err


def test_cli_redacts_error_text_and_marks_unverified_module_errors(tmp_path, capsys):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    code = main([
        str(tmp_path),
        "--error",
        "password='sensitive value'; ModuleNotFoundError: No module named 'yaml'",
        "--provider",
        "deterministic",
    ])
    output = capsys.readouterr().out
    assert code == 1
    assert "sensitive value" not in output
    assert "Change preview: PyYAML" not in output
    assert "Unverified Python module error" in output


def test_no_evidence_cli_does_not_return_success(tmp_path, capsys):
    code = main([str(tmp_path), "--provider", "deterministic"])
    output = capsys.readouterr()
    assert code == 2
    assert "No error text, project log, or approved check command" in output.out


def test_installed_module_cli_runs_in_a_subprocess(tmp_path):
    environment = os.environ.copy()
    environment.pop("GEMINI_API_KEY", None)
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "devfix_agent",
            str(tmp_path),
            "--error",
            "ModuleNotFoundError: No module named 'yaml'",
            "--provider",
            "deterministic",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
        check=False,
    )
    payload = json.loads(process.stdout)
    assert process.returncode == 1
    assert payload["agent_status"] == "offline_rules_only"
    assert payload["ai_agent_used"] is False
    assert payload["findings"][0]["title"] == "Unverified Python module error: yaml"
    assert payload["project_metadata"]["python_executable"] == str(Path(sys.executable).absolute())


def test_cli_accepts_project_relative_python_interpreter(tmp_path, monkeypatch, capsys):
    interpreter = tmp_path / ".venv" / "Scripts" / "python.exe"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "devfix_agent.tools.ToolManager.run",
        lambda _tools, _command: (0, "1 test passed", ""),
    )
    code = main([
        str(tmp_path),
        "--python",
        ".venv/Scripts/python.exe",
        "--command",
        "python -m pytest",
        "--provider",
        "deterministic",
        "--json",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["project_metadata"]["python_executable"] == str(interpreter.absolute())

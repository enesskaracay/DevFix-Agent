from pathlib import Path
from unittest.mock import patch

import pytest

from devfix_agent.tools import ToolError, ToolManager, redact


def test_project_root_scope(tmp_path):
    tools = ToolManager(tmp_path)
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("no", encoding="utf-8")
    with pytest.raises(ToolError):
        tools.read_text("../outside.txt")


def test_generic_patch_never_replaces_user_file_without_expected_text(tmp_path):
    target = tmp_path / "config.txt"
    target.write_text("user content\n", encoding="utf-8")
    with pytest.raises(ToolError, match="Refusing to overwrite"):
        ToolManager(tmp_path).apply_text_patch("config.txt", None, "replacement\n")
    assert target.read_text(encoding="utf-8") == "user content\n"


def test_disallowed_command(tmp_path):
    tools = ToolManager(tmp_path)
    with pytest.raises(ToolError):
        tools.run("rm -rf /")
    with pytest.raises(ToolError, match="inline code"):
        tools.run("python -c \"print('unsafe')\"")


def test_pytest_path_cannot_escape_project(tmp_path):
    tools = ToolManager(tmp_path)
    with pytest.raises(ToolError, match="Path escapes"):
        tools.run("pytest ../outside")
    with pytest.raises(ToolError, match="Only Docker Compose"):
        tools.run("docker compose up")


def test_windows_command_parsing_preserves_backslashes_and_unquotes_paths():
    parts = ToolManager._split_command(
        'python -m pytest "tests\\my test.py" tests\\test_app.py',
        windows=True,
    )
    assert parts == ["python", "-m", "pytest", "tests\\my test.py", "tests\\test_app.py"]


def test_python_commands_use_explicit_interpreter_not_path_lookup(tmp_path):
    interpreter = tmp_path / "project-env" / "python.exe"
    interpreter.parent.mkdir()
    interpreter.write_text("", encoding="utf-8")
    calls = []

    def fake_run(arguments, **kwargs):
        calls.append((arguments, kwargs))
        return type("Process", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    with patch("devfix_agent.tools.subprocess.run", side_effect=fake_run):
        tools = ToolManager(tmp_path, python_executable="project-env/python.exe")
        assert tools.run("python -m pytest")[0] == 0
        assert tools.run("pytest")[0] == 0
        assert tools.run("pip check")[0] == 0

    expected = str(interpreter.resolve())
    assert calls[0][0] == [expected, "-m", "pytest"]
    assert calls[1][0] == [expected, "-m", "pytest"]
    assert calls[2][0] == [expected, "-m", "pip", "check"]
    assert all(call[1]["shell"] is False for call in calls)


def test_default_python_interpreter_is_devfix_process_interpreter(tmp_path):
    import sys

    tools = ToolManager(tmp_path)
    assert tools.python_executable == Path(sys.executable).absolute()


def test_missing_explicit_python_interpreter_is_rejected(tmp_path):
    with pytest.raises(ToolError, match="Python interpreter was not found"):
        ToolManager(tmp_path, python_executable="missing-env/python.exe")



def test_missing_allowed_executable_is_reported_clearly(tmp_path):
    tools = ToolManager(tmp_path)
    with patch("devfix_agent.tools.subprocess.run", side_effect=FileNotFoundError):
        with pytest.raises(ToolError, match="not installed or not on PATH"):
            tools.run("docker compose ps")


def test_redact_secrets():
    access_key = "AKIA" + "A" * 16
    provider_key = "sk-" + "a" * 30
    google_key = "AIza" + "G" * 35
    text = (
        "API_KEY=abc123 password: 'hunter 2' --token xyz "
        "Authorization: Bearer secret123 {\"access_key\": \"aws-secret\"} "
        f"{access_key} {provider_key} {google_key}"
    )
    redacted = redact(text)
    assert "abc123" not in redacted
    assert "hunter 2" not in redacted
    assert "secret123" not in redacted
    assert "aws-secret" not in redacted
    assert access_key not in redacted
    assert provider_key not in redacted
    assert google_key not in redacted
    assert "<redacted>" in redacted

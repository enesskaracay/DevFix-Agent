import json
import os
import subprocess
import sys
from pathlib import Path

from devfix_agent.cli import main
from devfix_agent.patching import PatchManager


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


def test_cli_fix_mode(tmp_path, monkeypatch, capsys):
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
    output = capsys.readouterr().out
    assert code == 1
    assert "Status: applied as a file edit only" in output
    assert "this does not install packages" in output
    assert "Overall outcome: UNRESOLVED / NOT VERIFIED" in output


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
    assert "None; no project checks were discovered or run." in output.out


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


def test_terminal_report_distinguishes_unrun_check_proposal_and_unverified_outcome(tmp_path, capsys):
    (tmp_path / "app.py").write_text("import yaml\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("", encoding="utf-8")
    (tmp_path / "test_example.py").write_text(
        "import unittest\n"
        "import app\n"
        "class ExampleTest(unittest.TestCase):\n"
        "    def test_example(self):\n"
        "        self.assertTrue(True)\n",
        encoding="utf-8",
    )
    code = main([
        str(tmp_path),
        "--error",
        f'Traceback: File "{tmp_path / "app.py"}", line 1, in <module>\n'
        "ModuleNotFoundError: No module named 'yaml'",
        "--command",
        "python -m unittest",
        "--provider",
        "deterministic",
    ])
    output = capsys.readouterr().out

    assert code == 1
    assert "User-approved checks:" in output
    assert 'run_check({"command": "python -m unittest"}) [failed (exit 1)]' in output
    assert "python -m unittest: failed (exit 1)." in output
    assert "Status: not applied; use --fix" in output
    assert "File changes applied" in output
    assert "Overall outcome: UNRESOLVED / NOT VERIFIED" in output


def test_terminal_report_marks_an_explicit_passing_check(tmp_path, capsys):
    (tmp_path / "test_example.py").write_text(
        "import unittest\n"
        "class ExampleTest(unittest.TestCase):\n"
        "    def test_example(self):\n"
        "        self.assertTrue(True)\n",
        encoding="utf-8",
    )
    code = main([
        str(tmp_path),
        "--command",
        "python -m unittest",
        "--provider",
        "deterministic",
    ])
    output = capsys.readouterr().out

    assert code == 0
    assert "python -m unittest: passed (exit 0)." in output
    assert "Overall outcome: APPROVED CHECKS PASSED; PROJECT NOT FULLY VERIFIED" in output
    assert "does not establish that every project issue is resolved" in output


def test_successful_compose_config_does_not_claim_service_health(tmp_path, monkeypatch, capsys):
    (tmp_path / "compose.yaml").write_text(
        "services:\n  api:\n    image: example/api\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "devfix_agent.tools.ToolManager.run",
        lambda _tools, _command: (0, "", ""),
    )
    code = main([
        str(tmp_path),
        "--command",
        "docker compose config --quiet",
        "--provider",
        "deterministic",
    ])
    output = capsys.readouterr().out

    assert code == 0
    assert "docker compose config --quiet: passed (exit 0)." in output
    assert "Overall outcome: COMPOSE CONFIG ACCEPTED; SERVICE HEALTH NOT VERIFIED" in output
    assert "does not start containers or verify service health" in output


def test_cli_undo_restores_latest_devfix_ai_patch(tmp_path, capsys):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    patch_manager = PatchManager(tmp_path)
    patch_manager.mark_inspected("app.py")
    patch_manager.prepare("app.py", "value = 1", "value = 2", "Focused correction.")
    patch_manager.apply()

    code = main([str(tmp_path), "--undo-ai-fixes"])
    output = capsys.readouterr().out

    assert code == 0
    assert target.read_text(encoding="utf-8") == "value = 1\n"
    assert "[rolled_back]" in output


def test_cli_undo_refuses_combined_project_command(tmp_path, capsys):
    code = main([
        str(tmp_path),
        "--undo-ai-fixes",
        "--command",
        "python -m pytest",
    ])
    output = capsys.readouterr()

    assert code == 2
    assert "--undo-ai-fixes cannot be combined" in output.err

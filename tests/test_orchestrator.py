from devfix_agent.orchestrator import Agent
from devfix_agent.providers import DeterministicProvider
from devfix_agent.tools import ToolManager


def test_readonly_does_not_write(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=False)
    report, _ = agent.run(error_text="ModuleNotFoundError: No module named 'yaml'")
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == "pytest\n"
    assert not report.fixes_applied


def test_no_command_means_no_test_discovery_or_execution(tmp_path, monkeypatch):
    (tmp_path / "test_example.py").write_text(
        "raise AssertionError('must not run automatically')\n",
        encoding="utf-8",
    )
    calls = []

    def run(_tools, command):
        calls.append(command)
        raise AssertionError("DevFix must not discover or run project tests")

    monkeypatch.setattr(ToolManager, "run", run)
    report, _ = Agent(
        str(tmp_path),
        DeterministicProvider(),
        fix_mode=True,
    ).run(error_text="Unexpected failure")

    assert calls == []
    assert report.approved_commands == []
    assert report.verifications == []
    assert any("does not discover or run project tests automatically" in item for item in report.limitations)


def test_fix_adds_missing_requirement_without_claiming_installation(tmp_path, monkeypatch):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("import yaml\n", encoding="utf-8")
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, _command: (
            1,
            "",
            f'Traceback: File "{tmp_path / "app.py"}", line 1, in <module>\n'
            "ModuleNotFoundError: No module named 'yaml'",
        ),
    )
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=True, max_attempts=1)
    report, _ = agent.run(commands=["python -m pytest"])
    requirements = (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    assert "PyYAML" in requirements
    assert report.fixes_applied
    assert report.verifications and not report.verifications[-1].resolved
    assert report.unresolved
    assert any("not installed automatically" in item for item in report.limitations)


def test_unresolved_failure_is_reported(tmp_path):
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=True, max_attempts=1)
    report, _ = agent.run(
        error_text="FAILED tests/test_api.py::test_response",
        commands=["python -c \"print('still failing'); raise SystemExit(1)\""],
    )
    assert report.verifications
    assert not report.verifications[0].resolved
    assert report.unresolved


def test_finding_only_resolves_after_same_failing_command_passes(tmp_path, monkeypatch):
    calls = 0

    def run(_tools, _command):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 1, "", "FAILED tests/test_api.py::test_response"
        return 0, "1 passed", ""

    monkeypatch.setattr(ToolManager, "run", run)
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=True, max_attempts=1)
    report, _ = agent.run(commands=["python -m pytest"])
    assert report.resolved_findings == ["Automated test failure"]
    assert not report.unresolved


def test_unrelated_success_does_not_resolve_error_text(tmp_path, monkeypatch):
    monkeypatch.setattr(ToolManager, "run", lambda _tools, _command: (0, "tests passed", ""))
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=True, max_attempts=1)
    report, _ = agent.run(
        error_text="ModuleNotFoundError: No module named 'yaml'",
        commands=["python -m pytest"],
    )
    assert not report.resolved_findings
    assert report.unresolved


def test_failed_verification_reinvestigates_with_updated_project_metadata(tmp_path, monkeypatch):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("import yaml\n", encoding="utf-8")
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, _command: (
            1,
            "",
            f'Traceback: File "{tmp_path / "app.py"}", line 1, in <module>\n'
            "ModuleNotFoundError: No module named 'yaml'",
        ),
    )
    report, _ = Agent(
        str(tmp_path),
        DeterministicProvider(),
        fix_mode=True,
        max_attempts=1,
    ).run(
        error_text=(
            f'Traceback: File "{tmp_path / "app.py"}", line 1, in <module>\n'
            "ModuleNotFoundError: No module named 'yaml'"
        ),
        commands=["python -m pytest"],
    )
    finding = next(item for item in report.findings if item.category == "dependency")
    assert "declared but unavailable" in finding.root_cause
    assert any(proposal.title == "Install declared dependency PyYAML" for proposal in report.proposals)
    assert any("re-analyzed" in item for item in report.limitations)


def test_finding_created_after_verification_is_added_to_unresolved(tmp_path, monkeypatch):
    outputs = iter([
        (0, "1 passed", ""),
        (1, "", "FAILED tests/test_after_fix.py::test_new_failure"),
    ])
    monkeypatch.setattr(ToolManager, "run", lambda _tools, _command: next(outputs))
    report, _ = Agent(
        str(tmp_path),
        DeterministicProvider(),
        fix_mode=True,
        max_attempts=1,
    ).run(
        error_text="KeyError: 'DATABASE_URL'",
        commands=["python -m pytest"],
    )
    assert any(finding.category == "test" for finding in report.findings)
    assert any("Automated test failure" in item for item in report.unresolved)


def test_project_only_run_reports_missing_error_evidence(tmp_path):
    report, _ = Agent(str(tmp_path), DeterministicProvider()).run()
    assert not report.findings
    assert any("No error text" in item for item in report.unresolved)


def test_env_template_fix_preserves_existing_user_content(tmp_path, monkeypatch):
    existing = "# user-maintained template\nEXISTING=value\n"
    (tmp_path / ".env.example").write_text(existing, encoding="utf-8")
    app_file = tmp_path / "app.py"
    app_file.write_text(
        'import os\ndatabase_url = os.environ["DATABASE_URL"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, _command: (
            1,
            "",
            f'Traceback: File "{app_file}", line 2, in <module>\n'
            "KeyError: 'DATABASE_URL'",
        ),
    )
    report, _ = Agent(
        str(tmp_path),
        DeterministicProvider(),
        fix_mode=True,
    ).run(
        error_text="KeyError: 'DATABASE_URL'",
        commands=["python -m unittest"],
    )
    updated = (tmp_path / ".env.example").read_text(encoding="utf-8")
    assert updated.startswith(existing)
    assert "DATABASE_URL=<required>" in updated
    assert report.fixes_applied
    assert report.unresolved


def test_traceback_file_inside_project_is_reported_as_related(tmp_path):
    source_file = tmp_path / "src" / "application.py"
    source_file.parent.mkdir()
    value = "do-not-" + "leak-this"
    key_name = "API" + "_KEY"
    source_file.write_text(
        f"first = 1\n{key_name} = '{value}'\nraise RuntimeError('failure')\n",
        encoding="utf-8",
    )
    error = f'Traceback: File "{source_file}", line 2, in <module>'
    report, _ = Agent(str(tmp_path), DeterministicProvider()).run(error_text=error)
    assert report.related_files == ["src/application.py"]
    assert "<redacted>" in report.related_file_evidence["src/application.py"]
    assert value not in report.related_file_evidence["src/application.py"]

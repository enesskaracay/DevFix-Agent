import os
import venv
from pathlib import Path

from devfix_agent.diagnostics import DiagnosticEngine, ProjectAnalyzer
from devfix_agent.models import AgentTurn, ToolCall
from devfix_agent.orchestrator import Agent
from devfix_agent.providers import DeterministicProvider, LLMProvider
from devfix_agent.tools import ToolManager

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ScriptedInvestigationProvider(LLMProvider):
    def __init__(self, turns):
        self.turns = iter(turns)
        self.histories = []

    def chat(self, messages, tools, timeout):
        self.histories.append((list(messages), list(tools), timeout))
        return next(self.turns)

    def summarize(self, context):
        return "summary"


def test_missing_dependency_example_needs_runtime_failure_evidence():
    tools = ToolManager(EXAMPLES / "python-missing-dependency")
    findings, proposals = DiagnosticEngine().diagnose(
        tools,
        "ModuleNotFoundError: No module named 'yaml'",
        [],
        ProjectAnalyzer(tools).metadata(),
        source_evidence={"app.py": "1: import yaml"},
    )
    assert any(f.category == "dependency" and f.confidence == "hypothesis" for f in findings)
    assert not proposals


def test_invalid_configuration_example_is_reported():
    project = EXAMPLES / "python-invalid-config"
    tools = ToolManager(project)
    findings, _ = DiagnosticEngine().diagnose(
        tools,
        "",
        [],
        ProjectAnalyzer(tools).metadata(),
    )
    assert any(f.title == "Invalid pyproject.toml" for f in findings)


def test_docker_connectivity_example_is_reported():
    project = EXAMPLES / "docker-service"
    tools = ToolManager(project)
    log = tools.read_text("connection-error.log")
    findings, _ = DiagnosticEngine().diagnose(tools, log, [], ProjectAnalyzer(tools).metadata())
    assert any(f.category == "docker" for f in findings)


def test_failing_test_example_is_investigated():
    project = EXAMPLES / "python-failing-test"
    tools = ToolManager(project)
    code, stdout, stderr = tools.run("python -m pytest")
    findings, _ = DiagnosticEngine().diagnose(tools, "", [("python -m pytest", code, stdout, stderr)])
    assert code != 0
    assert any(f.category == "test" for f in findings)


def test_successful_unrelated_check_does_not_fix_or_resolve_a_module_error_log(tmp_path, monkeypatch):
    example = EXAMPLES / "dependency-fix-verification"
    for path in example.iterdir():
        if path.is_file():
            (tmp_path / path.name).write_bytes(path.read_bytes())
    app_file = tmp_path / "app.py"
    app_file.write_text("import yaml\n", encoding="utf-8")
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, _command: (0, "1 passed", ""),
    )
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=True, max_attempts=1)
    report, _ = agent.run(
        error_text=(
            f'Traceback: File "{app_file}", line 1, in <module>\n'
            "ModuleNotFoundError: No module named 'yaml'"
        ),
        commands=["python -m pytest"],
    )
    assert "PyYAML" not in (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    assert not report.fixes_applied
    assert report.verifications[-1].resolved
    assert "Unverified Python module error: yaml" in report.unresolved[0]
    assert not report.resolved_findings


def test_real_missing_dependency_fix_remains_unverified_until_installed(tmp_path):
    example = EXAMPLES / "python-real-missing-dependency"
    for path in example.iterdir():
        if path.is_file():
            (tmp_path / path.name).write_bytes(path.read_bytes())
    environment = tmp_path / ".venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    python_executable = (
        environment / "Scripts" / "python.exe"
        if os.name == "nt"
        else environment / "bin" / "python"
    )
    report, _ = Agent(
        str(tmp_path),
        DeterministicProvider(),
        fix_mode=True,
        max_attempts=1,
        python_executable=str(python_executable),
    ).run(commands=["python -m unittest"])

    requirements = (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    assert "PyYAML" in requirements
    assert report.fixes_applied
    assert report.verifications
    assert not report.verifications[-1].resolved
    assert not report.resolved_findings
    assert report.unresolved
    assert any("not installed automatically" in item for item in report.limitations)
    assert report.project_metadata["python_executable"] == str(python_executable.absolute())


def test_live_tool_loop_investigates_real_missing_dependency_output(tmp_path):
    example = EXAMPLES / "python-real-missing-dependency"
    for path in example.iterdir():
        if path.is_file():
            (tmp_path / path.name).write_bytes(path.read_bytes())
    environment = tmp_path / ".venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    python_executable = (
        environment / "Scripts" / "python.exe"
        if os.name == "nt"
        else environment / "bin" / "python"
    )
    provider = ScriptedInvestigationProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(tool_calls=(ToolCall("run_check", {"command": "python -m unittest"}),)),
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(text="The approved unittest command failed while importing yaml."),
    ])

    report, _ = Agent(
        str(tmp_path),
        provider,
        python_executable=str(python_executable),
    ).run(
        error_text="Investigate the failing Python test.",
        commands=["python -m unittest"],
    )

    finding = next(item for item in report.findings if item.category == "dependency")
    check = next(item for item in report.tool_uses if item.name == "run_check")
    assert report.agent_status == "completed"
    assert report.ai_agent_used
    assert finding.confidence == "confirmed"
    assert finding.title == "Missing Python module: yaml"
    assert "ModuleNotFoundError" in check.result
    assert any(proposal.file_path == "requirements.txt" for proposal in report.proposals)
    assert not report.fixes_applied


def test_live_tool_loop_reads_real_failing_test_and_reports_only_verified_symptom():
    project = EXAMPLES / "python-failing-test"
    provider = ScriptedInvestigationProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(tool_calls=(ToolCall("run_check", {"command": "python -m pytest"}),)),
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "test_calculator.py"}),)),
        AgentTurn(text="The observed assertion expected 5 although adding 2 and 2 returns 4."),
    ])
    report, _ = Agent(str(project), provider).run(
        error_text="Investigate the failing calculator test.",
        commands=["python -m pytest"],
    )

    finding = next(item for item in report.findings if item.category == "test")
    check = next(item for item in report.tool_uses if item.name == "run_check")
    assert report.agent_status == "completed"
    assert finding.confidence == "confirmed"
    assert finding.title == "Automated test failure"
    assert "FAILED" in check.result
    assert "requires the assertion" in finding.root_cause
    assert "expected 5" in report.agent_summary


def test_unresolved_failure_example_remains_unresolved():
    project = EXAMPLES / "python-failing-test"
    report, _ = Agent(
        str(project),
        DeterministicProvider(),
        fix_mode=True,
        max_attempts=2,
    ).run(commands=["python -m pytest"])
    assert len(report.verifications) == 2
    assert all(not verification.resolved for verification in report.verifications)
    assert any("Automated test failure" in item for item in report.unresolved)


def test_missing_environment_example_requires_runtime_and_source_evidence(monkeypatch):
    project = EXAMPLES / "python-missing-env"
    tools = ToolManager(project)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    code, stdout, stderr = tools.run("python -m unittest")
    source_evidence = ProjectAnalyzer(tools).related_source_evidence(stdout + "\n" + stderr)
    findings, proposals = DiagnosticEngine().diagnose(
        tools,
        stderr,
        [("python -m unittest", code, stdout, stderr)],
        ProjectAnalyzer(tools).metadata(),
        source_evidence=source_evidence,
    )
    assert code != 0
    finding = next(item for item in findings if "DATABASE_URL" in item.title)
    assert finding.confidence == "confirmed"
    assert any(proposal.file_path == ".env.example" for proposal in proposals)

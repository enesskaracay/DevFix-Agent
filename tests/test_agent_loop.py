import pytest

from devfix_agent.cli import format_report
from devfix_agent.models import AgentTurn, ConversationMessage, ToolCall
from devfix_agent.orchestrator import Agent
from devfix_agent.patching import PatchManager
from devfix_agent.providers import LLMProvider, ProviderError
from devfix_agent.tools import ToolManager


class ScriptedLiveProvider(LLMProvider):
    def __init__(self, responses):
        self.responses = iter(responses)
        self.histories = []

    def chat(self, messages, tools, timeout):
        self.histories.append((list(messages), list(tools), timeout))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result

    def summarize(self, context):
        return "summary"


def test_live_agent_calls_tools_and_evaluates_results_before_next_tool(tmp_path, monkeypatch):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("import yaml\n", encoding="utf-8")
    from devfix_agent.tools import ToolManager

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
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(tool_calls=(ToolCall("run_check", {"command": "python -m pytest"}),)),
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "requirements.txt"}),)),
        AgentTurn(text="The error indicates PyYAML is missing; requirements.txt does not declare it."),
    ])
    report, _ = Agent(str(tmp_path), provider, max_steps=4).run(
        error_text="ModuleNotFoundError: No module named 'yaml'",
        commands=["python -m pytest"],
    )
    assert report.agent_status == "completed"
    assert report.ai_agent_used
    assert [item.name for item in report.tool_uses] == [
        "inspect_project", "run_check", "read_file", "read_file",
    ]
    second_history = provider.histories[2][0]
    assert second_history[-1].role == "tool"
    assert "exit_code" in second_history[-1].content
    final_history = provider.histories[4][0]
    assert "pytest" in final_history[-1].content
    assert "PyYAML" in report.agent_summary
    assert any(proposal.file_path == "requirements.txt" for proposal in report.proposals)


def test_ai_patch_is_preview_only_without_explicit_apply_flag(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 1",
                "new_text": "value = 2",
                "rationale": "Use the observed expected value.",
            },
        ),)),
        AgentTurn(text="The value assignment should be changed."),
    ])

    report, _ = Agent(str(tmp_path), provider).run(error_text="Incorrect value")

    assert target.read_text(encoding="utf-8") == "value = 1\n"
    assert report.ai_changes[0].status == "proposed"
    assert "-value = 1" in report.ai_changes[0].diff
    assert "+value = 2" in report.ai_changes[0].diff
    assert any("prepared but not applied" in item for item in report.unresolved)


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_ai_patch_unittest_verification_and_undo_preserve_line_endings(tmp_path, newline):
    original = f"def calculate(a, b):{newline}    return a - b{newline}"
    app = tmp_path / "app.py"
    app.write_bytes(original.encode("utf-8"))
    (tmp_path / "test_app.py").write_text(
        "import unittest\n"
        "from app import calculate\n\n"
        "class CalculateTests(unittest.TestCase):\n"
        "    def test_adds_values(self):\n"
        "        self.assertEqual(calculate(2, 3), 5)\n",
        encoding="utf-8",
    )
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall(
            "run_check",
            {"command": "python -m unittest"},
        ),)),
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "def calculate(a, b):\n    return a - b",
                "new_text": "def calculate(a, b):\n    return a + b  # verified fix",
                "rationale": "The explicitly approved unittest expects addition.",
            },
        ),)),
        AgentTurn(text="The focused change is ready for the approved unittest check."),
    ])

    report, _ = Agent(
        str(tmp_path),
        provider,
        apply_ai_fixes=True,
        max_attempts=1,
    ).run(commands=["python -m unittest"])

    assert report.tool_uses[0].succeeded
    assert '"exit_code": 1' in report.tool_uses[0].result
    assert report.ai_changes[0].status == "applied"
    assert report.verifications[0].exit_code == 0
    assert app.read_bytes() == original.replace(
        "a - b", "a + b  # verified fix"
    ).encode("utf-8")

    undo_results = PatchManager(tmp_path).undo_latest()

    assert undo_results[0].status == "rolled_back"
    assert app.read_bytes() == original.encode("utf-8")
    code, _stdout, _stderr = ToolManager(tmp_path).run("python -m unittest")
    assert code == 1


def test_failed_patch_argument_attempt_can_be_corrected_within_tool_limit(tmp_path):
    (tmp_path / "app.py").write_text("value = 1\n", encoding="utf-8")
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {"file_path": "app.py", "old_text": "value = 1", "new_text": "value = 2"},
        ),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 1",
                "new_text": "value = 2",
                "rationale": "Retry with the required rationale field.",
            },
        ),)),
        AgentTurn(text="The corrected patch is ready."),
    ])

    report, _ = Agent(str(tmp_path), provider, max_steps=3).run(error_text="Change the value.")

    assert len(report.tool_uses) == 3
    assert not report.tool_uses[1].succeeded
    assert "missing required argument(s): rationale" in report.tool_uses[1].result
    assert report.tool_uses[2].succeeded
    assert any(change.status == "proposed" for change in report.ai_changes)


def test_ai_patch_applies_only_with_explicit_opt_in_and_verifies_approved_command(tmp_path, monkeypatch):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, command: (calls.append(command) or 0, "1 passed", ""),
    )
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 1",
                "new_text": "value = 2",
                "rationale": "Fix the observed wrong value.",
            },
        ),)),
        AgentTurn(text="The one-line value change is ready for verification."),
    ])

    report, _ = Agent(
        str(tmp_path),
        provider,
        apply_ai_fixes=True,
    ).run(commands=["python -m pytest"])

    assert target.read_text(encoding="utf-8") == "value = 2\n"
    assert report.ai_changes[0].status == "applied"
    assert report.verifications and report.verifications[0].resolved
    assert calls == ["python -m pytest"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_verified_patch_report_separates_resolved_symptom_from_unverified_hypothesis(
    tmp_path, monkeypatch, newline
):
    source = tmp_path / "app.py"
    source.write_bytes(f"def calculate(a, b):{newline}    return a - b{newline}".encode())
    (tmp_path / "test_app.py").write_text(
        "import unittest\nfrom app import calculate\n\n"
        "class TestCalculate(unittest.TestCase):\n"
        "    def test_adds(self):\n"
        "        self.assertEqual(calculate(2, 3), 5)\n",
        encoding="utf-8",
    )
    outputs = iter([
        (1, "", "FAILED tests/test_app.py::TestCalculate::test_adds"),
        (0, "Ran 1 test; OK", ""),
    ])
    monkeypatch.setattr(ToolManager, "run", lambda _tools, _command: next(outputs))
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall("run_check", {"command": "python -m unittest"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "report_hypothesis",
            {
                "category": "test",
                "title": "Automated test failure",
                "explanation": "The subtraction operator may cause the observed test failure.",
                "root_cause": "The return operator is a likely root cause, but causality is not proven by the test result alone.",
                "evidence_tools": ["read_file", "run_check"],
            },
        ),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "def calculate(a, b):\n    return a - b",
                "new_text": "def calculate(a, b):\n    return a + b",
                "rationale": "The approved unittest expects addition.",
            },
        ),)),
        AgentTurn(text="The approved unittest passes after the focused change."),
    ])

    report, _ = Agent(
        str(tmp_path), provider, apply_ai_fixes=True, max_attempts=1
    ).run(commands=["python -m unittest"])
    output = format_report(report, "")

    assert "Automated test failure" in report.resolved_findings
    assert any(
        item == "Unverified model root-cause hypothesis: test: Automated test failure"
        for item in report.unresolved
    )
    assert "- test: Automated test failure" not in output
    assert "[verified symptom resolved] Automated test failure" in output
    assert "Verified resolved:\n- Observed symptom resolved: Automated test failure" in output
    assert (
        "AI patch remains applied: app.py "
        "(approved checks passed; relevance is shown per finding)"
    ) in output
    assert "None (read-only" not in output
    assert "Overall outcome: UNRESOLVED / NOT VERIFIED" in output
    assert source.read_bytes() == f"def calculate(a, b):{newline}    return a + b{newline}".encode()


def test_ai_patch_verification_failure_rolls_back_agent_change(tmp_path, monkeypatch):
    target = tmp_path / "app.py"
    original = "value = 1\n"
    target.write_text(original, encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, command: (calls.append(command) or 1, "", "still failing"),
    )
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 1",
                "new_text": "value = 2",
                "rationale": "Attempt the focused correction.",
            },
        ),)),
        AgentTurn(text="The correction needs a failing approved check to confirm it."),
    ])

    report, _ = Agent(
        str(tmp_path),
        provider,
        apply_ai_fixes=True,
    ).run(commands=["python -m pytest"])
    output = format_report(report, "")

    assert target.read_text(encoding="utf-8") == original
    assert report.ai_changes[0].status == "rolled_back"
    assert report.rollback_results[0].status == "rolled_back"
    assert report.verifications and not report.verifications[0].resolved
    assert not report.resolved_findings
    assert "AI patch applied, then rolled back: app.py" in output
    assert "None (read-only" not in output
    assert calls == ["python -m pytest", "python -m pytest"]


def test_rollback_clears_finding_resolution_when_any_latest_check_fails(tmp_path, monkeypatch):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    outputs = iter([
        (1, "", "FAILED tests/test_app.py::test_value"),
        (0, "1 passed", ""),
        (1, "", "dependency check still failing"),
        (0, "1 passed", ""),
        (1, "", "dependency check still failing"),
    ])
    monkeypatch.setattr(ToolManager, "run", lambda _tools, _command: next(outputs))
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall(
            "run_check", {"command": "python -m unittest"}
        ),)),
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 1",
                "new_text": "value = 2",
                "rationale": "Attempt the focused correction.",
            },
        ),)),
        AgentTurn(text="The approved test result will determine whether to retain the patch."),
    ])

    report, _ = Agent(
        str(tmp_path),
        provider,
        apply_ai_fixes=True,
        max_attempts=2,
    ).run(commands=["python -m unittest", "pip check"])

    assert "Automated test failure" not in report.resolved_findings
    assert report.ai_changes[0].status == "rolled_back"
    assert target.read_text(encoding="utf-8") == "value = 1\n"


def test_ai_patch_mode_without_command_never_runs_project_commands(tmp_path, monkeypatch):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda *_args: (_ for _ in ()).throw(AssertionError("no target command was approved")),
    )
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 1",
                "new_text": "value = 2",
                "rationale": "Prepare the reviewed change.",
            },
        ),)),
        AgentTurn(text="The patch is staged for preview."),
    ])

    report, _ = Agent(
        str(tmp_path),
        provider,
        apply_ai_fixes=True,
    ).run(error_text="Fix the incorrect value.")

    assert target.read_text(encoding="utf-8") == "value = 2\n"
    assert not report.verifications
    assert any("not verified because no command was supplied" in item for item in report.unresolved)
    assert any("No verification command was supplied" in item for item in report.limitations)


def test_invalid_ai_patch_is_reported_with_rejection_reason(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 99",
                "new_text": "value = 2",
                "rationale": "Attempt an invalid context.",
            },
        ),)),
        AgentTurn(text="A patch could not be prepared from the current content."),
    ])

    report, _ = Agent(str(tmp_path), provider, apply_ai_fixes=True).run(
        error_text="Change a value."
    )

    assert target.read_text(encoding="utf-8") == "value = 1\n"
    assert report.ai_changes[0].status == "rejected"
    assert "match exactly once" in report.ai_changes[0].message
    assert any("AI patch rejected" in item for item in report.unresolved)


def test_ai_patch_rejects_file_changed_after_model_preview(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")

    class ConcurrentEditProvider(ScriptedLiveProvider):
        def chat(self, messages, tools, timeout):
            if len(self.histories) == 2:
                target.write_text("user edit after preview\n", encoding="utf-8")
            return super().chat(messages, tools, timeout)

    provider = ConcurrentEditProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "prepare_code_change",
            {
                "file_path": "app.py",
                "old_text": "value = 1",
                "new_text": "value = 2",
                "rationale": "Prepare before checking the snapshot.",
            },
        ),)),
        AgentTurn(text="The patch is ready."),
    ])

    report, _ = Agent(str(tmp_path), provider, apply_ai_fixes=True).run(
        error_text="Change the value."
    )

    assert target.read_text(encoding="utf-8") == "user edit after preview\n"
    assert report.ai_changes[0].status == "rejected"
    assert "changed after" in report.ai_changes[0].message


def test_model_hypothesis_with_successful_compose_config_remains_unresolved(tmp_path, monkeypatch):
    (tmp_path / "compose.yaml").write_text(
        "services:\n"
        "  database:\n"
        "    image: example/database:latest\n"
        "  api:\n"
        "    depends_on:\n"
        "      database:\n"
        "        condition: service_healthy\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ToolManager, "run", lambda _tools, _command: (0, "", ""))
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_compose", {}),)),
        AgentTurn(tool_calls=(ToolCall(
            "run_check",
            {"command": "docker compose config --quiet"},
        ),)),
        AgentTurn(tool_calls=(ToolCall(
            "report_hypothesis",
            {
                "category": "docker",
                "title": "Database healthcheck may be unavailable",
                "explanation": (
                    "The Compose service does not declare a healthcheck, but the image may "
                    "provide one; runtime health is unknown."
                ),
                "root_cause": "The service health state cannot be established from config validation.",
                "evidence_tools": ["inspect_compose", "run_check"],
            },
        ),)),
        AgentTurn(text="A service healthcheck may be missing; verify the image or runtime."),
    ])

    report, _ = Agent(str(tmp_path), provider).run(
        commands=["docker compose config --quiet"],
    )
    model_finding = next(item for item in report.findings if item.origin == "model")
    output = format_report(report, "")

    assert model_finding.confidence == "hypothesis"
    assert [item.source for item in model_finding.evidence] == [
        "Successful tool result: inspect_compose",
        "Successful tool result: run_check",
    ]
    assert any(
        "Unverified model root-cause hypothesis: docker: Database healthcheck may be unavailable"
        == item
        for item in report.unresolved
    )
    assert any("does not start containers or verify service health" in item for item in report.limitations)
    assert "Model hypotheses (not independently verified)" in output
    assert "Overall outcome: UNRESOLVED / NOT VERIFIED" in output
    assert "COMPOSE CONFIG ACCEPTED; SERVICE HEALTH NOT VERIFIED" not in output


def test_unstructured_model_health_hypothesis_is_not_lost(tmp_path):
    (tmp_path / "compose.yaml").write_text(
        "services:\n  api:\n    image: example/api\n",
        encoding="utf-8",
    )
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_compose", {}),)),
        AgentTurn(text="The service may be unhealthy because a healthcheck is missing."),
    ])

    report, _ = Agent(str(tmp_path), provider).run(error_text="Investigate service health")
    model_finding = next(item for item in report.findings if item.origin == "model")

    assert model_finding.confidence == "hypothesis"
    assert "not recorded using the evidence-linked reporting tool" in model_finding.root_cause
    assert (
        "Unverified model root-cause hypothesis: other: Unstructured model hypothesis requires review"
        in report.unresolved
    )


def test_unstructured_model_summary_saying_no_issue_is_not_misclassified(tmp_path):
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(text="No issue was found; the healthcheck is configured."),
    ])

    report, _ = Agent(str(tmp_path), provider).run(error_text="Check service")

    assert not any(item.origin == "model" for item in report.findings)


def test_model_hypothesis_cannot_cite_unobserved_tool_evidence(tmp_path):
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall(
            "report_hypothesis",
            {
                "category": "docker",
                "title": "Unverified claim",
                "explanation": "The Compose service may be unhealthy.",
                "root_cause": "Unknown.",
                "evidence_tools": ["inspect_compose"],
            },
        ),)),
        AgentTurn(text="No evidence was gathered."),
    ])

    report, _ = Agent(str(tmp_path), provider).run(error_text="Check health")

    assert not any(item.origin == "model" for item in report.findings)
    assert not report.tool_uses[0].succeeded
    assert "successful evidence" in report.tool_uses[0].result


def test_verified_diagnostic_does_not_resolve_same_titled_model_hypothesis(tmp_path, monkeypatch):
    outputs = iter([
        (1, "", "FAILED tests/test_example.py::test_value"),
        (0, "1 passed", ""),
    ])
    monkeypatch.setattr(ToolManager, "run", lambda _tools, _command: next(outputs))
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(tool_calls=(ToolCall(
            "run_check",
            {"command": "python -m pytest"},
        ),)),
        AgentTurn(tool_calls=(ToolCall(
            "report_hypothesis",
            {
                "category": "test",
                "title": "Automated test failure",
                "explanation": "The failure may have another cause.",
                "root_cause": "The model's hypothesis is not independently verified.",
                "evidence_tools": ["run_check"],
            },
        ),)),
        AgentTurn(text="The observed test failure passed on the verification rerun."),
    ])

    report, _ = Agent(
        str(tmp_path),
        provider,
        fix_mode=True,
        max_attempts=1,
    ).run(commands=["python -m pytest"])

    assert "Automated test failure" in report.resolved_findings
    assert (
        "Unverified model root-cause hypothesis: test: Automated test failure"
        in report.unresolved
    )


def test_live_model_fix_proposal_is_visible_but_never_applied(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
        AgentTurn(tool_calls=(ToolCall(
            "propose_fix",
            {"file_path": "app.py", "patch": "value = 2\n", "rationale": "Use expected value"},
        ),)),
        AgentTurn(text="The value assignment appears incorrect."),
    ])
    report, _ = Agent(str(tmp_path), provider, fix_mode=True).run(error_text="Unexpected value")
    assert target.read_text(encoding="utf-8") == "value = 1\n"
    ai_proposal = next(item for item in report.proposals if item.file_path == "app.py")
    assert not ai_proposal.safe_to_apply
    assert report.tool_uses[1].result.find("proposal_recorded_not_applied") >= 0


def test_model_reading_an_explicit_module_error_raise_does_not_confirm_missing_package(tmp_path):
    (tmp_path / "test_example.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'yaml'\")\n",
        encoding="utf-8",
    )
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "test_example.py"}),)),
        AgentTurn(text="PyYAML is confirmed missing."),
    ])
    report, _ = Agent(str(tmp_path), provider).run(
        error_text="ModuleNotFoundError: No module named 'yaml'",
    )
    finding = next(item for item in report.findings if item.category == "dependency")
    assert finding.confidence == "hypothesis"
    assert finding.title == "Unverified Python module error: yaml"
    assert "explicitly raises" in finding.explanation
    assert not report.proposals


def test_provider_unavailability_is_not_reported_as_an_ai_agent(tmp_path):
    provider = ScriptedLiveProvider([ProviderError("Gemini request failed with HTTP 429")])
    report, _ = Agent(str(tmp_path), provider).run(error_text="ModuleNotFoundError: No module named 'yaml'")
    assert report.agent_status == "unavailable"
    assert not report.ai_agent_used
    assert any("Live AI investigation was unavailable" in item for item in report.unresolved)
    assert any("HTTP 429" in item for item in report.limitations)


def test_failed_approved_live_check_is_unresolved(tmp_path, monkeypatch):
    from devfix_agent.tools import ToolError, ToolManager

    def fail_to_start(_tools, _command):
        raise ToolError("Python executable is unavailable")

    monkeypatch.setattr(ToolManager, "run", fail_to_start)
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("run_check", {"command": "python -m pytest"}),)),
        AgentTurn(text="The approved check could not be run."),
    ])
    report, _ = Agent(str(tmp_path), provider).run(
        error_text="Test command failure",
        commands=["python -m pytest"],
    )

    assert report.agent_status == "incomplete_no_tools"
    assert any(
        item == "Approved check could not be run: python -m pytest"
        for item in report.unresolved
    )


def test_live_agent_skipping_approved_check_is_unresolved(tmp_path):
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(text="No test result was collected."),
    ])
    report, _ = Agent(str(tmp_path), provider).run(
        error_text="some error",
        commands=["python -m pytest"],
    )

    assert not any(use.name == "run_check" for use in report.tool_uses)
    assert "Approved check was not run: python -m pytest" in report.unresolved


def test_malformed_model_turn_is_reported_clearly(tmp_path):
    provider = ScriptedLiveProvider([object()])
    report, _ = Agent(str(tmp_path), provider).run(error_text="some error")
    assert report.agent_status == "unavailable"
    assert not report.ai_agent_used
    assert any("malformed turn" in item for item in report.limitations)


def test_missing_final_answer_after_tool_use_is_unresolved(tmp_path):
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(),
    ])
    report, _ = Agent(str(tmp_path), provider).run(error_text="some error")
    assert report.agent_status == "incomplete_no_final_answer"
    assert report.unresolved


def test_agent_step_limit_stops_unexecuted_calls(tmp_path):
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
        AgentTurn(tool_calls=(ToolCall("read_file", {"path": "app.py"}),)),
    ])
    report, _ = Agent(str(tmp_path), provider, max_steps=1).run(error_text="some error")
    assert report.agent_status == "step_limit"
    assert len(report.tool_uses) == 1
    assert "tool-call limit reached" in report.limitations[0]
    assert report.unresolved


def test_agent_deadline_stops_before_executing_a_late_tool(tmp_path, monkeypatch):
    provider = ScriptedLiveProvider([
        AgentTurn(tool_calls=(ToolCall("inspect_project", {}),)),
    ])
    clock = iter([0.0, 0.1, 2.0])
    monkeypatch.setattr("devfix_agent.orchestrator.time.monotonic", lambda: next(clock))
    report, _ = Agent(str(tmp_path), provider, agent_timeout=1).run(error_text="some error")
    assert report.agent_status == "timeout"
    assert not report.tool_uses
    assert report.unresolved


def test_unknown_tool_and_unapproved_command_are_rejected(tmp_path):
    from devfix_agent.agent_tools import AgentToolbox
    from devfix_agent.tools import ToolManager

    toolbox = AgentToolbox(ToolManager(tmp_path), approved_commands=["python -m pytest"])
    unknown, unknown_ok = toolbox.execute(ToolCall("delete_everything", {}))
    escaped, escaped_ok = toolbox.execute(ToolCall("read_file", {"path": "../outside.txt"}))
    command, command_ok = toolbox.execute(ToolCall("run_check", {"command": "python -c print(1)"}))
    assert not unknown_ok and "Unknown tool" in unknown
    assert not escaped_ok and "parent-directory traversal" in escaped
    assert not command_ok and "not explicitly approved" in command

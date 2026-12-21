from devfix_agent.orchestrator import Agent
from devfix_agent.providers import DeterministicProvider


def test_readonly_does_not_write(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=False)
    report, _ = agent.run(error_text="ModuleNotFoundError: No module named 'yaml'")
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == "pytest\n"
    assert not report.fixes_applied


def test_fix_adds_missing_requirement(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=True, max_attempts=1)
    report, _ = agent.run(error_text="ModuleNotFoundError: No module named 'yaml'")
    requirements = (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    assert "yaml" in requirements
    assert report.fixes_applied


def test_unresolved_failure_is_reported(tmp_path):
    agent = Agent(str(tmp_path), DeterministicProvider(), fix_mode=True, max_attempts=1)
    report, _ = agent.run(
        error_text="FAILED tests/test_api.py::test_response",
        commands=["python -c \"print('still failing'); raise SystemExit(1)\""],
    )
    assert report.verifications
    assert not report.verifications[0].resolved
    assert report.unresolved

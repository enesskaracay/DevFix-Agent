from devfix_agent.models import Evidence, Finding
from devfix_agent.tools import ToolManager
from devfix_agent.verification import Verifier


def test_verifier_stops_at_configured_attempt_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, _command: (1, "", "FAILED tests/test_sample.py::test_failure"),
    )
    finding = Finding(
        category="test",
        title="Automated test failure",
        explanation="A test fails.",
        evidence=(Evidence("command output", "FAILED tests/test_sample.py::test_failure"),),
        confidence="confirmed",
        root_cause="The test is failing.",
    )
    verifier = Verifier(ToolManager(tmp_path), max_attempts=2)
    verifications, resolved = verifier.verify(
        ["python -m pytest"],
        [("python -m pytest", 1, "", "FAILED tests/test_sample.py::test_failure")],
        [finding],
    )
    assert len(verifications) == 2
    assert not resolved
    assert all(item.exit_code == 1 for item in verifications)


def test_verifier_uses_latest_result_when_an_attempt_later_fails(tmp_path, monkeypatch):
    results = iter([
        (0, "1 passed", ""),
        (1, "", "dependency inconsistency"),
        (1, "", "FAILED tests/test_sample.py::test_failure"),
        (1, "", "dependency inconsistency"),
    ])
    monkeypatch.setattr(ToolManager, "run", lambda _tools, _command: next(results))
    finding = Finding(
        category="test",
        title="Automated test failure",
        explanation="A test fails.",
        evidence=(Evidence("command output", "FAILED tests/test_sample.py::test_failure"),),
        confidence="confirmed",
        root_cause="The test is failing.",
    )
    verifier = Verifier(ToolManager(tmp_path), max_attempts=2)
    verifications, resolved = verifier.verify(
        ["python -m pytest", "pip check"],
        [
            ("python -m pytest", 1, "", "FAILED tests/test_sample.py::test_failure"),
            ("pip check", 1, "", "dependency inconsistency"),
        ],
        [finding],
    )
    assert len(verifications) == 4
    assert not resolved

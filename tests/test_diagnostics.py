from devfix_agent.diagnostics import DiagnosticEngine
from devfix_agent.tools import ToolManager


def test_missing_dependency(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "Traceback\nModuleNotFoundError: No module named 'yaml'",
        [],
    )
    assert any(f.category == "dependency" for f in findings)
    assert proposals


def test_missing_environment(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "KeyError: 'DATABASE_URL'",
        [],
    )
    assert any("DATABASE_URL" in f.title for f in findings)
    assert any(p.file_path == ".env.example" for p in proposals)


def test_docker_failure(tmp_path):
    findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "psycopg2.OperationalError: connection refused",
        [],
    )
    assert any(f.category == "docker" for f in findings)


def test_test_failure(tmp_path):
    findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "1 failed\nFAILED tests/test_example.py::test_value",
        [],
    )
    assert any(f.category == "test" for f in findings)


def test_unclassified_error(tmp_path):
    findings, _ = DiagnosticEngine().diagnose(ToolManager(tmp_path), "unexpected vendor error", [])
    assert findings[0].category == "unclassified"

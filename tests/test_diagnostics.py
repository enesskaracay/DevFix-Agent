import pytest

from devfix_agent.diagnostics import DiagnosticEngine, ProjectAnalyzer
from devfix_agent.tools import ToolManager


def test_missing_dependency(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "Traceback\nModuleNotFoundError: No module named 'yaml'",
        [("python -m pytest", 1, "", "ModuleNotFoundError: No module named 'yaml'")],
        source_evidence={"app.py": "1: import yaml"},
    )
    assert any(f.category == "dependency" for f in findings)
    assert any(proposal.patch == "\nPyYAML\n" for proposal in proposals)


def test_dotted_import_maps_to_top_level_distribution(tmp_path):
    (tmp_path / "requirements.txt").write_text("", encoding="utf-8")
    _, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "ModuleNotFoundError: No module named 'PIL.Image'",
        [("python -m pytest", 1, "", "ModuleNotFoundError: No module named 'PIL.Image'")],
        source_evidence={"app.py": "1: from PIL import Image"},
    )
    assert proposals[0].patch == "\nPillow\n"


def test_missing_environment(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "KeyError: 'DATABASE_URL'",
        [],
    )
    finding = next(f for f in findings if "DATABASE_URL" in f.title)
    assert finding.confidence == "hypothesis"
    assert finding.title == "Unverified environment-variable error: DATABASE_URL"
    assert not proposals


def test_environment_variable_requires_failed_command_and_matching_source(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "KeyError: 'DATABASE_URL'",
        [(
            "python -m unittest",
            1,
            "",
            "Traceback (most recent call last):\n"
            '  File "app.py", line 3, in <module>\n'
            "KeyError: 'DATABASE_URL'",
        )],
        source_evidence={"app.py": '1: import os\n3: database_url = os.environ["DATABASE_URL"]'},
    )
    finding = next(f for f in findings if "DATABASE_URL" in f.title)
    assert finding.confidence == "confirmed"
    assert finding.title == "Missing environment variable: DATABASE_URL"
    assert any(proposal.file_path == ".env.example" for proposal in proposals)


def test_compose_required_variable_error_is_confirmed_from_command_output(tmp_path):
    (tmp_path / "compose.yaml").write_text(
        'services:\n  api:\n    image: example/api\n    environment:\n      DATABASE_URL: "${DATABASE_URL:?required}"\n',
        encoding="utf-8",
    )
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "",
        [(
            "docker compose config --quiet",
            1,
            "",
            "required variable DATABASE_URL is missing a value",
        )],
    )
    finding = next(item for item in findings if "DATABASE_URL" in item.title)
    assert finding.confidence == "confirmed"
    assert "Compose configuration" in finding.root_cause
    assert any(proposal.file_path == ".env.example" for proposal in proposals)


def test_non_compose_output_cannot_confirm_compose_environment_error(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "",
        [(
            "python -m unittest",
            1,
            "",
            "required variable DATABASE_URL is missing a value",
        )],
    )
    finding = next(item for item in findings if "DATABASE_URL" in item.title)
    assert finding.confidence == "hypothesis"
    assert not proposals


def test_unrelated_key_error_does_not_propose_environment_fix(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "KeyError: 'DATABASE_URL'",
        [("python -m unittest", 1, "", "KeyError: 'DATABASE_URL'")],
        source_evidence={"app.py": "3: database = records['DATABASE_URL']"},
    )
    finding = next(f for f in findings if "DATABASE_URL" in f.title)
    assert finding.confidence == "hypothesis"
    assert not proposals


def test_docker_failure(tmp_path):
    (tmp_path / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "psycopg2.OperationalError: connection refused",
        [],
    )
    finding = next(f for f in findings if f.category == "docker")
    assert finding.confidence == "hypothesis"
    assert "specific failing layer is not established" in finding.explanation


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_service_healthy_without_compose_healthcheck_is_only_a_hypothesis(tmp_path, line_ending):
    compose = (
        "services:\n"
        "  database:\n"
        "    image: example/database:latest\n"
        "  api:\n"
        "    depends_on:\n"
        "      database:\n"
        "        condition: service_healthy\n"
    )
    (tmp_path / "compose.yaml").write_bytes(compose.replace("\n", line_ending).encode())
    findings, _ = DiagnosticEngine().diagnose(ToolManager(tmp_path), "", [])
    finding = next(item for item in findings if "healthcheck" in item.title)

    assert finding.confidence == "hypothesis"
    assert "image may provide an inherited healthcheck" in finding.explanation
    assert "cannot be established from the Compose file alone" in finding.root_cause


def test_declared_compose_healthcheck_avoids_missing_healthcheck_hypothesis(tmp_path):
    (tmp_path / "compose.yaml").write_text(
        "services:\n"
        "  database:\n"
        "    image: example/database:latest\n"
        "    healthcheck:\n"
        "      test: [\"CMD\", \"check-ready\"]\n"
        "  api:\n"
        "    depends_on:\n"
        "      database:\n"
        "        condition: service_healthy\n",
        encoding="utf-8",
    )
    findings, _ = DiagnosticEngine().diagnose(ToolManager(tmp_path), "", [])
    assert not any("healthcheck" in item.title for item in findings)


def test_docker_log_service_not_in_compose_is_reported_as_hypothesis(tmp_path):
    (tmp_path / "compose.yaml").write_text(
        "services:\n  api:\n    image: example/api\n",
        encoding="utf-8",
    )
    (tmp_path / "docker-compose.log").write_text(
        "database-1 | connection refused\n",
        encoding="utf-8",
    )
    findings, _ = DiagnosticEngine().diagnose(ToolManager(tmp_path), "", [])
    finding = next(item for item in findings if "not declared in Compose" in item.title)

    assert finding.confidence == "hypothesis"
    assert "stale" in finding.explanation
    assert any(item.source == "docker-compose.log" for item in finding.evidence)


def test_connection_refused_without_compose_is_not_labeled_docker(tmp_path):
    findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "psycopg2.OperationalError: connection refused",
        [],
    )
    assert not any(f.category == "docker" for f in findings)


def test_docker_daemon_and_compose_yaml_failures_are_classified(tmp_path):
    (tmp_path / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    daemon_findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "Cannot connect to the Docker daemon. Is the docker daemon running?",
        [],
    )
    yaml_findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "yaml: line 4: did not find expected key",
        [],
    )
    assert any(f.category == "docker" for f in daemon_findings)
    daemon_finding = next(f for f in daemon_findings if f.category == "docker")
    assert daemon_finding.confidence == "confirmed"
    assert any(f.category == "configuration" for f in yaml_findings)


def test_unavailable_allowed_command_is_classified(tmp_path):
    findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "",
        [("docker compose ps", 126, "", "Allowed executable 'docker' is not installed or not on PATH")],
    )
    assert findings[0].category == "tooling"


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


def test_successful_command_without_error_has_no_failure_finding(tmp_path):
    findings, _ = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "",
        [("python -m pytest", 0, "2 passed", "")],
    )
    assert findings == []


def test_invalid_pyproject_is_reported_with_file_evidence(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project\nname='broken'\n", encoding="utf-8")
    tools = ToolManager(tmp_path)
    metadata = ProjectAnalyzer(tools).metadata()
    findings, _ = DiagnosticEngine().diagnose(tools, "", [], metadata)
    finding = next(item for item in findings if item.title == "Invalid pyproject.toml")
    assert finding.evidence[0].source == "pyproject.toml"


def test_project_metadata_reports_dependencies_and_config_paths(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "sample"\ndependencies = ["requests>=2"]\n',
        encoding="utf-8",
    )
    (tmp_path / "requirements.txt").write_text("pytest>=8\n", encoding="utf-8")
    metadata = ProjectAnalyzer(ToolManager(tmp_path)).metadata()
    assert metadata["pyproject"]["name"] == "sample"
    assert metadata["dependencies"] == ["pytest", "requests"]
    assert "pyproject.toml" in metadata["configuration_files"]


def test_project_metadata_reads_poetry_and_setup_cfg_dependencies(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.poetry]\nname = "sample"\n[tool.poetry.dependencies]\npython = "^3.10"\nrequests = "^2"\n',
        encoding="utf-8",
    )
    (tmp_path / "setup.cfg").write_text(
        "[options]\ninstall_requires =\n    click>=8\n    requests>=2\n",
        encoding="utf-8",
    )
    metadata = ProjectAnalyzer(ToolManager(tmp_path)).metadata()
    assert metadata["dependencies"] == ["click", "requests"]


def test_declared_dependency_is_not_added_twice(tmp_path):
    (tmp_path / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
    tools = ToolManager(tmp_path)
    findings, proposals = DiagnosticEngine().diagnose(
        tools,
        "ModuleNotFoundError: No module named 'yaml'",
        [("python -m pytest", 1, "", "ModuleNotFoundError: No module named 'yaml'")],
        ProjectAnalyzer(tools).metadata(),
        source_evidence={"app.py": "1: import yaml"},
    )
    assert "declared" in findings[0].root_cause
    assert proposals[0].file_path is None
    assert not proposals[0].safe_to_apply


def test_explicitly_raised_module_error_is_only_a_hypothesis(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "ModuleNotFoundError: No module named 'yaml'",
        [],
        source_evidence={"test_example.py": "8: raise ModuleNotFoundError(\"No module named 'yaml'\")"},
    )
    finding = findings[0]
    assert finding.title == "Unverified Python module error: yaml"
    assert finding.confidence == "hypothesis"
    assert "explicitly raises" in finding.explanation
    assert not proposals


def test_module_error_without_matching_import_source_is_unverified(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "ModuleNotFoundError: No module named 'yaml'",
        [],
    )
    assert findings[0].confidence == "hypothesis"
    assert findings[0].title == "Unverified Python module error: yaml"
    assert not proposals


def test_matching_source_import_without_failed_check_is_not_confirmed(tmp_path):
    findings, proposals = DiagnosticEngine().diagnose(
        ToolManager(tmp_path),
        "ModuleNotFoundError: No module named 'yaml'",
        [],
        source_evidence={"app.py": "1: import yaml"},
    )
    assert findings[0].confidence == "hypothesis"
    assert not proposals

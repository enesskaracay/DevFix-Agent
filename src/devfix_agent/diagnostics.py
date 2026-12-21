from __future__ import annotations

import re
import tomllib
from pathlib import Path

from .models import Evidence, Finding, FixProposal
from .tools import ToolManager


class ProjectAnalyzer:
    def __init__(self, tools: ToolManager):
        self.tools = tools
        self.files = tools.list_files()

    def technologies(self) -> list[str]:
        names = set()
        if "pyproject.toml" in self.files:
            names.add("Python / pyproject")
        if "requirements.txt" in self.files:
            names.add("Python / requirements.txt")
        if "setup.py" in self.files or "setup.cfg" in self.files:
            names.add("Python / setuptools")
        if "pytest.ini" in self.files or "tests" in " ".join(self.files):
            names.add("pytest")
        if any(name in {"compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"} for name in self.files):
            names.add("Docker Compose")
        if "Dockerfile" in self.files:
            names.add("Docker")
        return sorted(names)

    def metadata(self) -> dict:
        metadata: dict = {"files": self.files[:100]}
        if "pyproject.toml" in self.files:
            try:
                metadata["pyproject"] = tomllib.loads(self.tools.read_text("pyproject.toml"))
            except (tomllib.TOMLDecodeError, Exception) as exc:
                metadata["pyproject_error"] = str(exc)
        for name in ("requirements.txt", "compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"):
            if name in self.files:
                metadata[name] = self.tools.read_text(name)
        return metadata


class DiagnosticEngine:
    def diagnose(self, tools: ToolManager, error_text: str, command_outputs: list[tuple[str, int, str, str]]) -> tuple[list[Finding], list[FixProposal]]:
        combined = error_text + "\n" + "\n".join(
            f"{command}\n{stdout}\n{stderr}" for command, _code, stdout, stderr in command_outputs
        )
        findings: list[Finding] = []
        proposals: list[FixProposal] = []

        missing_modules = []
        for pattern in (
            r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]",
            r"(?m)^Error:\s*No module named ['\"]([^'\"]+)['\"]",
            r"No module named ['\"]([^'\"]+)['\"]",
            r"(?m)^([A-Za-z_][A-Za-z0-9_]*)\s*: no such module",
        ):
            missing_modules.extend(re.findall(pattern, combined))
        missing_modules = list(dict.fromkeys(missing_modules))
        for module in missing_modules:
            evidence = Evidence("command/log output", f"No module named '{module}'")
            finding = Finding(
                category="dependency",
                title=f"Missing Python module: {module}",
                explanation="Python could not import a module required by the project.",
                evidence=(evidence,),
                confidence="confirmed",
                root_cause=f"The '{module}' package is not installed or is not declared for the project.",
            )
            findings.append(finding)
            package = module.replace("_", "-")
            if "requirements.txt" in tools.list_files():
                proposals.append(FixProposal(
                    title=f"Declare {package} in requirements.txt",
                    description=f"Append '{package}' to the project's requirements file.",
                    file_path="requirements.txt",
                    patch=f"\n{package}\n",
                    rationale="A declared dependency makes setup reproducible; this does not install anything.",
                    safe_to_apply=True,
                ))
            elif "pyproject.toml" in tools.list_files():
                proposals.append(FixProposal(
                    title=f"Add {package} to project dependencies",
                    description="Add the package to the pyproject [project].dependencies array.",
                    file_path="pyproject.toml",
                    rationale="Editing pyproject.toml is a safe dependency declaration change.",
                    safe_to_apply=False,
                ))

        env_matches = list(dict.fromkeys(re.findall(
            r"(?:KeyError:\s*['\"]([^'\"]+)['\"]|Missing required environment variable[:\s]+([A-Za-z_][A-Za-z0-9_]*)|Environment variable ([A-Za-z_][A-Za-z0-9_]*) is (?:missing|not set))",
            combined,
            flags=re.IGNORECASE,
        )))
        for match in env_matches:
            name = next((item for item in match if item), None)
            if name:
                findings.append(Finding(
                    category="configuration",
                    title=f"Missing environment variable: {name}",
                    explanation="The program requires an environment variable that is absent.",
                    evidence=(Evidence("command/log output", f"Missing environment variable: {name}",),),
                    confidence="confirmed",
                    root_cause=f"{name} is not set in the runtime environment.",
                ))
                if ".env.example" not in tools.list_files():
                    proposals.append(FixProposal(
                        title=f"Create .env.example with {name}",
                        description="Create a secret-free example environment file.",
                        file_path=".env.example",
                        patch=f"{name}=<required>\n",
                        safe_to_apply=True,
                    ))

        docker_patterns = (
            r"(?i)(connection refused|could not translate host name|service .* failed to build|container .* is unhealthy|no such service)",
            r"(?i)(dial tcp|host ['\"][^'\"]+['\"] is not available)",
        )
        for pattern in docker_patterns:
            if re.search(pattern, combined):
                evidence_text = re.findall(pattern, combined)[0]
                findings.append(Finding(
                    category="docker",
                    title="Docker service connectivity failure",
                    explanation="A container or Compose service could not be reached or was not healthy.",
                    evidence=(Evidence("command/log output", str(evidence_text)),),
                    confidence="confirmed",
                    root_cause="Docker networking, service startup, hostname, or health-check configuration needs investigation.",
                ))
                break

        test_failure = re.search(r"(?m)(?:=+\s*FAILURES\s*=+|FAILED\s+\S+|[1-9]\d*\s+failed)", combined)
        if test_failure:
            failed_names = re.findall(r"(?m)^FAILED\s+(\S+)", combined)
            evidence_detail = test_failure.group(0)
            if failed_names:
                evidence_detail += "; " + ", ".join(failed_names[:10])
            findings.append(Finding(
                category="test",
                title="Automated test failure",
                explanation="The test runner reported one or more failing tests.",
                evidence=(Evidence("command output", evidence_detail),),
                confidence="confirmed",
                root_cause="Test failure requires the assertion and traceback to identify the code or configuration defect.",
            ))

        config_patterns = (
            r"(?i)(could not parse|parse error|invalid yaml|yaml\.scanner|TOMLDecodeError)",
            r"(?i)(missing (?:required )?(?:key|configuration|setting)|configuration (?:error|invalid))",
        )
        for pattern in config_patterns:
            if re.search(pattern, combined):
                match = re.search(pattern, combined)
                findings.append(Finding(
                    category="configuration",
                    title="Configuration parsing or validation error",
                    explanation="A configuration file or setting could not be parsed or did not pass validation.",
                    evidence=(Evidence("command/log output", match.group(0)),),
                    confidence="confirmed",
                    root_cause="The relevant configuration syntax or required setting is wrong or incomplete.",
                ))
                break

        if not findings:
            findings.append(Finding(
                category="unclassified",
                title="No recognized root-cause signature",
                explanation="The supplied evidence does not match a built-in diagnostic pattern.",
                evidence=(Evidence("command/log output", combined[:500] or "No error text supplied"),),
                confidence="hypothesis",
                root_cause="Additional logs or an explicitly permitted diagnostic command are needed.",
            ))
        return findings, proposals

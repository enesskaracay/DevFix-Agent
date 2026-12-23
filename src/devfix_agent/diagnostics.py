from __future__ import annotations

import configparser
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from .models import Evidence, Finding, FixProposal
from .tools import ToolError, ToolManager


def _compose_service_blocks(content: str) -> tuple[dict[str, tuple[int, list[tuple[int, str]]]], int | None]:
    lines = content.splitlines()
    section_index = None
    section_indent = 0
    for index, line in enumerate(lines):
        clean = re.sub(r"\s+#.*$", "", line).rstrip()
        match = re.match(r"^(\s*)services\s*:\s*$", clean)
        if match:
            section_index = index
            section_indent = len(match.group(1))
            break
    if section_index is None:
        return {}, None

    section_end = len(lines)
    for index in range(section_index + 1, len(lines)):
        clean = re.sub(r"\s+#.*$", "", lines[index]).rstrip()
        if clean.strip() and len(clean) - len(clean.lstrip()) <= section_indent:
            section_end = index
            break

    headers = []
    for index in range(section_index + 1, section_end):
        clean = re.sub(r"\s+#.*$", "", lines[index]).rstrip()
        match = re.match(r"^(\s*)([A-Za-z0-9_.-]+)\s*:\s*$", clean)
        if match and len(match.group(1)) > section_indent:
            headers.append((index, len(match.group(1)), match.group(2)))
    if not headers:
        return {}, None
    service_indent = min(indent for _index, indent, _name in headers)
    service_headers = [header for header in headers if header[1] == service_indent]
    services = {}
    for position, (index, _indent, name) in enumerate(service_headers):
        end = service_headers[position + 1][0] if position + 1 < len(service_headers) else section_end
        block = [
            (line_index + 1, re.sub(r"\s+#.*$", "", lines[line_index]).rstrip())
            for line_index in range(index, end)
        ]
        services[name] = (index + 1, block)
    return services, section_index + 1


def _compose_healthcheck_findings(tools: ToolManager, files: list[str]) -> list[Finding]:
    findings = []
    compose_names = {"compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"}
    for path in files:
        if Path(path).name not in compose_names:
            continue
        content = tools.read_text(path, max_bytes=256_000)
        services, _section_line = _compose_service_blocks(content)
        for owner, (_owner_line, owner_block) in services.items():
            for position, (line_number, line) in enumerate(owner_block):
                condition = re.match(r"^\s*condition\s*:\s*service_healthy\b", line)
                if not condition:
                    continue
                condition_indent = len(line) - len(line.lstrip())
                dependency = None
                for _prior_number, prior_line in reversed(owner_block[:position]):
                    prior_match = re.match(r"^(\s*)([A-Za-z0-9_.-]+)\s*:\s*$", prior_line)
                    if prior_match and len(prior_match.group(1)) == condition_indent - 2:
                        dependency = prior_match.group(2)
                        break
                target = services.get(dependency or "")
                if target is None:
                    continue
                target_line, target_block = target
                has_declared_healthcheck = any(
                    re.match(r"^\s+healthcheck\s*:", target_line_text)
                    for _number, target_line_text in target_block[1:]
                )
                if has_declared_healthcheck:
                    continue
                target_context = next(
                    (
                        f"{number}: {line_text.strip()}"
                        for number, line_text in target_block[1:]
                        if re.match(r"^\s+image\s*:", line_text)
                    ),
                    f"{target_line}: service {dependency}",
                )
                findings.append(Finding(
                    category="docker",
                    title=f"Compose dependency {dependency} has no declared healthcheck",
                    explanation=(
                        f"Service {owner} waits for {dependency} with service_healthy, but the service block "
                        "does not declare a healthcheck. The image may provide an inherited healthcheck."
                    ),
                    evidence=(
                        Evidence(path, f"{line_number}: {line.strip()}"),
                        Evidence(path, target_context),
                    ),
                    confidence="hypothesis",
                    root_cause=(
                        "Whether the image supplies an inherited healthcheck and whether the container becomes "
                        "healthy cannot be established from the Compose file alone."
                    ),
                ))
    return findings


def _compose_log_mismatch_findings(tools: ToolManager, files: list[str]) -> list[Finding]:
    compose_names = {"compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"}
    service_names: set[str] = set()
    for path in files:
        if Path(path).name in compose_names:
            services, _section_line = _compose_service_blocks(
                tools.read_text(path, max_bytes=256_000)
            )
            service_names.update(services)
    if not service_names:
        return []

    findings = []
    for path in files:
        if Path(path).suffix.lower() not in {".log", ".txt"} or "docker" not in path.casefold():
            continue
        content = tools.read_text(path, max_bytes=256_000)
        for line_number, line in enumerate(content.splitlines(), 1):
            match = re.match(r"^\s*([A-Za-z0-9_.-]+)-\d+\s*\|", line)
            if not match:
                continue
            logged_service = match.group(1)
            if logged_service in service_names:
                continue
            findings.append(Finding(
                category="docker",
                title=f"Docker log service '{logged_service}' is not declared in Compose",
                explanation=(
                    "The log prefix does not match a service declared in the inspected Compose file. "
                    "The log may be stale, or the container may use a custom name or external project."
                ),
                evidence=(
                    Evidence(path, f"{line_number}: {line.strip()[:500]}"),
                    Evidence("Compose services", ", ".join(sorted(service_names))),
                ),
                confidence="hypothesis",
                root_cause=(
                    "The log and current Compose service list do not correspond clearly; runtime identity "
                    "cannot be confirmed without inspecting the running project."
                ),
            ))
            break
    return findings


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
        if any(
            Path(name).name == "pytest.ini"
            or "tests" in Path(name).parts
            or Path(name).name.startswith("test_")
            or Path(name).name.endswith("_test.py")
            for name in self.files
        ):
            names.add("pytest")
        if any(
            Path(name).name in {"compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"}
            for name in self.files
        ):
            names.add("Docker Compose")
        if "Dockerfile" in self.files:
            names.add("Docker")
        return sorted(names)

    def metadata(self) -> dict[str, object]:
        config_names = {
            "pyproject.toml", "setup.cfg", "pytest.ini", "tox.ini", ".env.example",
            "compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml",
            "Dockerfile",
        }
        metadata: dict = {
            "files": self.files[:100],
            "configuration_files": [
                name for name in self.files
                if Path(name).name in config_names
            ],
        }
        dependencies: set[str] = set()
        if "pyproject.toml" in self.files:
            try:
                parsed = tomllib.loads(self.tools.read_text("pyproject.toml"))
                project = parsed.get("project", {})
                if not isinstance(project, dict):
                    raise ValueError("[project] must be a TOML table")
                project_dependencies = project.get("dependencies", [])
                if not isinstance(project_dependencies, list) or any(
                    not isinstance(item, str) for item in project_dependencies
                ):
                    raise ValueError("[project].dependencies must be an array of strings")
                metadata["pyproject"] = {
                    key: project[key]
                    for key in ("name", "requires-python")
                    if key in project
                }
                dependencies.update(self._dependency_names(project_dependencies))
                tool_config = parsed.get("tool", {})
                poetry = tool_config.get("poetry", {}) if isinstance(tool_config, dict) else {}
                if isinstance(poetry, dict):
                    poetry_dependencies = poetry.get("dependencies", {})
                    if isinstance(poetry_dependencies, dict):
                        dependencies.update(name for name in poetry_dependencies if name.lower() != "python")
            except (tomllib.TOMLDecodeError, ValueError, OSError, UnicodeError) as exc:
                metadata["pyproject_error"] = str(exc)
        requirement_files = [
            name for name in self.files
            if Path(name).name in {"requirements.txt", "requirements-dev.txt"}
        ]
        metadata["requirement_files"] = requirement_files
        for name in requirement_files:
            requirements = [
                line.strip()
                for line in self.tools.read_text(name).splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            metadata[name] = {"dependency_count": len(requirements)}
            dependencies.update(self._dependency_names(requirements))

        if "setup.cfg" in self.files:
            try:
                setup_config = configparser.ConfigParser(interpolation=None)
                setup_config.read_string(self.tools.read_text("setup.cfg"))
                requirements = setup_config.get("options", "install_requires", fallback="")
                dependencies.update(self._dependency_names(requirements.splitlines()))
                metadata["setup_cfg"] = {"dependency_count": len(requirements.splitlines())}
            except (configparser.Error, OSError, UnicodeError) as exc:
                metadata["setup_cfg_error"] = str(exc)

        metadata["dependencies"] = sorted(dependencies)
        return metadata

    def related_source_evidence(self, evidence: str) -> dict[str, str]:
        excerpts: dict[str, str] = {}
        for match in re.finditer(r"""File ["']([^"']+\.py)["'],\s*line\s+(\d+)""", evidence):
            source_path = Path(match.group(1))
            try:
                if source_path.is_absolute():
                    source_path = source_path.resolve().relative_to(self.tools.project_root)
                relative = source_path.as_posix()
                resolved = self.tools.resolve(relative)
                if relative not in self.files or not resolved.is_file():
                    continue
                content = self.tools.read_text(relative, max_bytes=256_000)
            except (OSError, ValueError, ToolError):
                continue

            lines = content.splitlines()
            line_number = int(match.group(2))
            start = max(1, line_number - 2)
            end = min(len(lines), line_number + 2)
            excerpts[relative] = "\n".join(
                f"{number}: {lines[number - 1]}"
                for number in range(start, end + 1)
            )
        return excerpts

    @staticmethod
    def _dependency_names(requirements: list[str]) -> list[str]:
        names = []
        for requirement in requirements:
            match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", requirement)
            if match:
                names.append(match.group(1))
        return sorted(set(names))


class DiagnosticEngine:
    def diagnose(
        self,
        tools: ToolManager,
        error_text: str,
        command_outputs: list[tuple[str, int, str, str]],
        project_metadata: dict[str, object] | None = None,
        source_evidence: dict[str, str] | None = None,
        inspected_source_evidence: dict[str, str] | None = None,
    ) -> tuple[list[Finding], list[FixProposal]]:
        project_metadata = project_metadata or {}
        source_evidence = source_evidence or {}
        inspected_source_evidence = inspected_source_evidence or {}
        combined = error_text + "\n" + "\n".join(
            f"{command}\n{stdout}\n{stderr}" for command, _code, stdout, stderr in command_outputs
        )
        findings: list[Finding] = []
        proposals: list[FixProposal] = []
        compose_files = tools.list_files(max_files=500)
        findings.extend(_compose_healthcheck_findings(tools, compose_files))
        findings.extend(_compose_log_mismatch_findings(tools, compose_files))

        for name, error in (
            ("pyproject.toml", project_metadata.get("pyproject_error")),
            ("setup.cfg", project_metadata.get("setup_cfg_error")),
        ):
            if error:
                findings.append(Finding(
                    category="configuration",
                    title=f"Invalid {name}",
                    explanation=f"The project configuration in {name} could not be parsed.",
                    evidence=(Evidence(name, str(error)),),
                    confidence="confirmed",
                    root_cause=f"{name} contains invalid syntax or structure.",
                ))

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
            import_name = module.split(".", 1)[0]
            package = {
                "yaml": "PyYAML",
                "pil": "Pillow",
                "cv2": "opencv-python",
                "sklearn": "scikit-learn",
            }.get(import_name.lower(), import_name.replace("_", "-"))
            declared_packages = {
                re.sub(r"[-_.]+", "-", name).lower()
                for name in project_metadata.get("dependencies", [])
            }
            dependency_declared = re.sub(r"[-_.]+", "-", package).lower() in declared_packages
            explicit_raise = self._source_statement(
                source_evidence,
                re.compile(r"^\s*raise\s+(?:builtins\.)?ModuleNotFoundError\b"),
            ) or self._source_statement(
                inspected_source_evidence,
                re.compile(r"^\s*raise\s+(?:builtins\.)?ModuleNotFoundError\b"),
            )
            import_pattern = re.compile(
                rf"^\s*(?:import\s+{re.escape(import_name)}(?:\.[A-Za-z_]\w*)*(?:\s+as\s+\w+)?(?:\s*,|$)"
                rf"|from\s+{re.escape(import_name)}(?:\.[A-Za-z_]\w*)*\s+import\b)"
            )
            import_statement = self._source_statement(source_evidence, import_pattern)
            command_confirms_failure = any(
                exit_code != 0
                and re.search(
                    rf"(?:ModuleNotFoundError:\s*)?No module named ['\"]{re.escape(module)}['\"]",
                    stdout + "\n" + stderr,
                )
                for _command, exit_code, stdout, stderr in command_outputs
            )
            verified_import_failure = (
                command_confirms_failure
                and import_statement is not None
                and explicit_raise is None
            )
            evidence = Evidence("command/log output", f"No module named '{module}'")
            if explicit_raise:
                title = f"Unverified Python module error: {module}"
                explanation = (
                    "The project source explicitly raises ModuleNotFoundError, so the exception "
                    "message alone does not establish that the module is unavailable."
                )
                root_cause = (
                    "The exception was observed, but the traceback source raises it explicitly; "
                    "module availability has not been verified."
                )
                confidence = "hypothesis"
            elif verified_import_failure:
                title = f"Missing Python module: {module}"
                explanation = "The traceback shows an import statement failing with ModuleNotFoundError."
                root_cause = (
                    f"The '{package}' dependency is declared but unavailable in the selected Python environment."
                    if dependency_declared
                    else f"The '{package}' dependency is not declared for the project."
                )
                confidence = "confirmed"
            else:
                title = f"Unverified Python module error: {module}"
                explanation = (
                    "The exception text reports a missing module, but no matching source import "
                    "was available to verify that the failure came from an import."
                )
                root_cause = (
                    "The exception was observed, but module availability and dependency cause "
                    "remain unverified."
                )
                confidence = "hypothesis"
            finding_evidence = [evidence]
            if explicit_raise:
                finding_evidence.append(Evidence(explicit_raise[0], explicit_raise[1]))
            elif import_statement:
                finding_evidence.append(Evidence(import_statement[0], import_statement[1]))
            finding = Finding(
                category="dependency",
                title=title,
                explanation=explanation,
                evidence=tuple(finding_evidence),
                confidence=confidence,
                root_cause=root_cause,
            )
            findings.append(finding)
            if not verified_import_failure:
                continue
            if dependency_declared:
                proposals.append(FixProposal(
                    title=f"Install declared dependency {package}",
                    description="Install the project's declared dependencies in the active environment.",
                    file_path=None,
                    rationale="The dependency manifest already declares the package; changing the manifest would not fix this environment.",
                    safe_to_apply=False,
                ))
            elif "requirements.txt" in tools.list_files():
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

        missing_executable = re.search(
            r"Allowed executable ['\"]([^'\"]+)['\"] is not installed or not on PATH",
            combined,
        )
        if missing_executable:
            executable = missing_executable.group(1)
            findings.append(Finding(
                category="tooling",
                title=f"Required command is unavailable: {executable}",
                explanation="The explicitly requested diagnostic command could not be started.",
                evidence=(Evidence("command output", missing_executable.group(0)),),
                confidence="confirmed",
                root_cause=f"'{executable}' is not installed or cannot be found through PATH.",
            ))

        env_matches = list(dict.fromkeys(re.findall(
            r"(?:KeyError:\s*['\"]([^'\"]+)['\"]|Missing required environment variable[:\s]+([A-Za-z_][A-Za-z0-9_]*)|Environment variable ([A-Za-z_][A-Za-z0-9_]*) is (?:missing|not set)|required variable ([A-Za-z_][A-Za-z0-9_]*) is missing a value|([A-Za-z_][A-Za-z0-9_]*) variable is not set)",
            combined,
            flags=re.IGNORECASE,
        )))
        for match in env_matches:
            name = next((item for item in match if item), None)
            if name:
                env_access = self._source_statement(
                    source_evidence,
                    re.compile(
                        rf"(?:os\.)?environ\s*\[\s*['\"]{re.escape(name)}['\"]\s*\]"
                        rf"|(?:os\.)?environ\.get\s*\(\s*['\"]{re.escape(name)}['\"]"
                        rf"|os\.getenv\s*\(\s*['\"]{re.escape(name)}['\"]"
                    ),
                )
                compose_variable_error = re.compile(
                    rf"(?:required variable\s+{re.escape(name)}\s+is missing a value"
                    rf"|{re.escape(name)}\s+variable is not set)",
                    flags=re.IGNORECASE,
                )
                compose_output_matches = []
                for command, exit_code, stdout, stderr in command_outputs:
                    if (
                        exit_code != 0
                        and re.match(
                            r"^\s*(?:docker\s+compose|docker-compose|compose)\s+(?:config|ps|logs)\b",
                            command,
                            flags=re.IGNORECASE,
                        )
                    ):
                        match = compose_variable_error.search(stdout + "\n" + stderr)
                        if match:
                            compose_output_matches.append(match.group(0))
                command_confirms_missing = any(
                    exit_code != 0
                    and re.search(
                        rf"(?:KeyError:\s*)?['\"]{re.escape(name)}['\"]",
                        stdout + "\n" + stderr,
                    )
                    for _command, exit_code, stdout, stderr in command_outputs
                )
                verified_missing = bool(env_access and command_confirms_missing)
                verified_compose_missing = bool(compose_output_matches)
                verified_missing = verified_missing or verified_compose_missing
                if verified_missing:
                    title = f"Missing environment variable: {name}"
                    if verified_compose_missing:
                        explanation = "Docker Compose reported that this required variable has no value."
                        root_cause = f"{name} is unset for the Compose configuration."
                        evidence = (Evidence("Compose command output", compose_output_matches[0]),)
                    else:
                        explanation = (
                            "A failed approved command and traceback source show the program reading "
                            "this name from the process environment."
                        )
                        root_cause = f"{name} is read from the process environment but is absent at runtime."
                        evidence = (
                            Evidence("command output", f"KeyError for environment variable {name}"),
                            Evidence(env_access[0], env_access[1]),
                        )
                    confidence = "confirmed"
                else:
                    title = f"Unverified environment-variable error: {name}"
                    explanation = (
                        "The error mentions this name, but the available evidence does not establish "
                        "that it is a missing process environment variable."
                    )
                    root_cause = (
                        f"The cause of the {name} key error is unverified; inspect the traceback "
                        "and environment access before changing configuration."
                    )
                    confidence = "hypothesis"
                    evidence = (Evidence("command/log output", f"Error mentions {name}"),)
                findings.append(Finding(
                    category="configuration",
                    title=title,
                    explanation=explanation,
                    evidence=evidence,
                    confidence=confidence,
                    root_cause=root_cause,
                ))
                if verified_missing:
                    proposals.append(FixProposal(
                        title=f"Document {name} in .env.example",
                        description="Add a secret-free placeholder for the required environment variable.",
                        file_path=".env.example",
                        patch=f"{name}=<required>\n",
                        safe_to_apply=True,
                    ))

        docker_context = any(
            Path(name).name in {"compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"}
            for name in tools.list_files()
        ) or re.search(r"(?i)docker(?:\s+compose)?|container", combined)
        docker_patterns = (
            r"(?i)(connection refused|could not translate host name|service .* failed to build|container .* is unhealthy|no such service|cannot connect to the docker daemon|is the docker daemon running)",
            r"(?i)(dial tcp|host ['\"][^'\"]+['\"] is not available)",
        )
        for pattern in docker_patterns:
            if docker_context and re.search(pattern, combined):
                evidence_text = re.findall(pattern, combined)[0]
                daemon_failure = bool(re.search(
                    r"(?i)(cannot connect to the docker daemon|is the docker daemon running)",
                    str(evidence_text),
                ))
                findings.append(Finding(
                    category="docker",
                    title="Docker service connectivity failure",
                    explanation=(
                        "The Docker daemon connection failed."
                        if daemon_failure
                        else "A connection failure appears in a Docker/Compose context; the specific failing layer is not established."
                    ),
                    evidence=(Evidence("command/log output", str(evidence_text)),),
                    confidence="confirmed" if daemon_failure else "hypothesis",
                    root_cause=(
                        "The Docker daemon was unreachable for this command."
                        if daemon_failure
                        else "The log shows a connection failure, but does not establish whether the cause is the service, hostname, network, or startup state."
                    ),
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
            r"(?i)(could not parse|parse error|invalid yaml|yaml\.scanner|yaml:\s*line\s+\d+|did not find expected key|TOMLDecodeError)",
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

        has_error_evidence = bool(error_text.strip()) or any(code != 0 for _command, code, _out, _err in command_outputs)
        if not findings and has_error_evidence:
            findings.append(Finding(
                category="unclassified",
                title="No recognized root-cause signature",
                explanation="The supplied evidence does not match a built-in diagnostic pattern.",
                evidence=(Evidence("command/log output", combined[:500] or "No error text supplied"),),
                confidence="hypothesis",
                root_cause="Additional logs or an explicitly permitted diagnostic command are needed.",
            ))
        return findings, proposals

    @staticmethod
    def _source_statement(
        source_evidence: dict[str, str],
        pattern: re.Pattern[str],
    ) -> tuple[str, str] | None:
        for path, source in source_evidence.items():
            for line in source.splitlines():
                source_line = re.sub(r"^\s*\d+:\s*", "", line).strip()
                if pattern.search(source_line):
                    return path, source_line
        return None

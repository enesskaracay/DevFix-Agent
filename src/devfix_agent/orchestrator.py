from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from .diagnostics import DiagnosticEngine, ProjectAnalyzer
from .models import FixProposal, Report
from .providers import LLMProvider
from .tools import ToolError, ToolManager, redact
from .verification import Verifier


class Agent:
    def __init__(
        self,
        project: str,
        provider: LLMProvider,
        fix_mode: bool = False,
        max_attempts: int = 2,
        timeout: int = 60,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if timeout < 1:
            raise ValueError("timeout must be at least 1 second")
        self.project = str(Path(project).expanduser().resolve())
        self.provider = provider
        self.fix_mode = fix_mode
        self.max_attempts = max_attempts
        self.tools = ToolManager(self.project, timeout=timeout)

    def run(
        self,
        error_text: str = "",
        commands: list[str] | None = None,
    ) -> tuple[Report, str]:
        commands = list(commands or [])
        verification_commands = commands
        if self.fix_mode and not verification_commands:
            verification_commands = self._default_verification_commands()

        safe_error_text = redact(error_text)
        command_outputs: list[tuple[str, int, str, str]] = []
        for command in verification_commands:
            safe_command = redact(command)
            try:
                code, stdout, stderr = self.tools.run(command)
            except ToolError as exc:
                code, stdout, stderr = 126, "", redact(str(exc))
            command_outputs.append((safe_command, code, stdout, stderr))

        analyzer = ProjectAnalyzer(self.tools)
        project_metadata = analyzer.metadata()
        findings, proposals = DiagnosticEngine().diagnose(
            self.tools,
            safe_error_text,
            command_outputs,
            project_metadata=project_metadata,
        )
        evidence_text = safe_error_text + "\n" + "\n".join(
            f"{command}\n{stdout}\n{stderr}"
            for command, _code, stdout, stderr in command_outputs
        )
        related_file_evidence = analyzer.related_source_evidence(evidence_text)
        report = Report(
            project=self.project,
            technologies=analyzer.technologies(),
            project_metadata=project_metadata,
            related_files=sorted(set(related_file_evidence) | set(self._related_files(analyzer.files, evidence_text))),
            related_file_evidence=related_file_evidence,
            findings=findings,
            proposals=proposals,
        )
        if not analyzer.technologies():
            report.limitations.append("No recognized project metadata was found.")
        if not findings:
            if not safe_error_text and not command_outputs:
                report.limitations.append(
                    "No failure evidence was supplied; provide --error, --log, or an allowed --command to investigate."
                )
            elif command_outputs and all(code == 0 for _command, code, _out, _err in command_outputs):
                report.limitations.append("All supplied commands succeeded; no failure signature was detected.")

        if self.fix_mode:
            report.fixes_applied, fix_errors = self._apply_safe_fixes(proposals)
            report.limitations.extend(fix_errors)
            report.verifications, report.resolved_findings = Verifier(
                self.tools,
                max_attempts=self.max_attempts,
            ).verify(verification_commands, command_outputs, findings)
            if any(not verification.resolved for verification in report.verifications):
                self._reinvestigate_failures(report)

        resolved = set(report.resolved_findings)
        report.unresolved = [
            f"{finding.category}: {finding.title}"
            for finding in findings
            if finding.title not in resolved
        ]

        try:
            provider_summary = self.provider.summarize(self._summary_context(report))
        except Exception as exc:
            provider_summary = ""
            report.limitations.append(f"LLM summary unavailable: {redact(str(exc))}")

        return report, provider_summary

    def _reinvestigate_failures(self, report: Report) -> None:
        latest_by_command = {}
        for verification in report.verifications:
            latest_by_command[verification.command] = verification
        latest_failures = {
            command: verification
            for command, verification in latest_by_command.items()
            if not verification.resolved
        }
        if not latest_failures:
            return

        analyzer = ProjectAnalyzer(self.tools)
        fresh_metadata = analyzer.metadata()
        report.project_metadata = fresh_metadata
        engine = DiagnosticEngine()
        for verification in latest_failures.values():
            new_findings, new_proposals = engine.diagnose(
                self.tools,
                "",
                [(
                    verification.command,
                    verification.exit_code or 1,
                    verification.stdout,
                    verification.stderr,
                )],
                project_metadata=fresh_metadata,
            )
            for new_finding in new_findings:
                existing_index = next(
                    (
                        index for index, finding in enumerate(report.findings)
                        if finding.category == new_finding.category and finding.title == new_finding.title
                    ),
                    None,
                )
                if existing_index is None:
                    report.findings.append(new_finding)
                    continue
                existing = report.findings[existing_index]
                if existing.root_cause != new_finding.root_cause:
                    report.findings[existing_index] = replace(
                        existing,
                        explanation=new_finding.explanation,
                        root_cause=new_finding.root_cause,
                        evidence=tuple(dict.fromkeys(existing.evidence + new_finding.evidence)),
                    )
            existing_proposals = {
                (proposal.title, proposal.file_path, proposal.patch)
                for proposal in report.proposals
            }
            for proposal in new_proposals:
                key = (proposal.title, proposal.file_path, proposal.patch)
                if key not in existing_proposals:
                    report.proposals.append(proposal)
                    existing_proposals.add(key)
        report.limitations.append(
            "Failed verification output was re-analyzed; any additional safe fix remains a proposal for review."
        )

    def _apply_safe_fixes(self, proposals: list[FixProposal]) -> tuple[list[str], list[str]]:
        applied: list[str] = []
        errors: list[str] = []
        for proposal in proposals:
            if not proposal.safe_to_apply or not proposal.file_path:
                continue
            try:
                if proposal.file_path == "requirements.txt" and proposal.patch:
                    package = proposal.patch.strip()
                    path = self.tools.resolve("requirements.txt")
                    current = path.read_text(encoding="utf-8")
                    declared = {
                        self._canonical_package(line)
                        for line in current.splitlines()
                        if line.strip() and not line.lstrip().startswith("#")
                    }
                    if self._canonical_package(package) not in declared:
                        separator = "" if not current or current.endswith(("\n", "\r")) else "\n"
                        with path.open("a", encoding="utf-8") as requirements_file:
                            requirements_file.write(separator + package + "\n")
                        applied.append(f"requirements.txt: appended {package}")
                elif proposal.file_path == ".env.example" and proposal.patch:
                    path = self.tools.resolve(".env.example")
                    variable_name = proposal.patch.partition("=")[0].strip()
                    if path.exists():
                        current = path.read_text(encoding="utf-8")
                        existing_names = {
                            line.partition("=")[0].strip()
                            for line in current.splitlines()
                            if "=" in line and not line.lstrip().startswith("#")
                        }
                        if variable_name not in existing_names:
                            separator = "" if not current or current.endswith(("\n", "\r")) else "\n"
                            with path.open("a", encoding="utf-8") as env_file:
                                env_file.write(separator + proposal.patch)
                            applied.append(f".env.example: added {variable_name}")
                    else:
                        with path.open("a", encoding="utf-8") as env_file:
                            env_file.write(proposal.patch)
                        applied.append(f".env.example: created with {variable_name}")
            except (ToolError, OSError, UnicodeError) as exc:
                errors.append(f"{proposal.file_path}: fix not applied - {redact(str(exc))}")
        return applied, errors

    @staticmethod
    def _canonical_package(requirement: str) -> str:
        name = re.split(r"[<>=!~;\[]", requirement.strip(), maxsplit=1)[0]
        return re.sub(r"[-_.]+", "-", name).lower()

    def _default_verification_commands(self) -> list[str]:
        files = set(self.tools.list_files())
        if any(
            Path(path).name == "pytest.ini"
            or "tests" in Path(path).parts
            or Path(path).name.startswith("test_")
            or Path(path).name.endswith("_test.py")
            for path in files
        ):
            return ["python -m pytest"]
        return []

    def _related_files(self, project_files: list[str], evidence: str) -> list[str]:
        related: set[str] = set()
        for project_file in project_files:
            if project_file in evidence:
                try:
                    if self.tools.resolve(project_file).is_file():
                        related.add(project_file)
                except ToolError:
                    continue
        for match in re.findall(r"""File ["']([^"']+\.py)["']""", evidence):
            path = Path(match)
            try:
                if path.is_absolute():
                    path = path.resolve().relative_to(Path(self.project))
                relative = path.as_posix()
                if relative in project_files and self.tools.resolve(relative).is_file():
                    related.add(relative)
            except (OSError, ValueError, ToolError):
                continue
        return sorted(related)

    @staticmethod
    def _summary_context(report: Report) -> str:
        lines = [
            f"Project: {report.project}",
            f"Technologies: {', '.join(report.technologies) or 'unknown'}",
        ]
        for finding in report.findings:
            lines.append(f"{finding.category}/{finding.title}: {finding.root_cause}")
        for fix in report.fixes_applied:
            lines.append(f"Applied: {fix}")
        for title in report.resolved_findings:
            lines.append(f"Verified resolved: {title}")
        for path, excerpt in report.related_file_evidence.items():
            lines.append(f"Related source {path}:\n{excerpt}")
        for verification in report.verifications:
            lines.append(f"Verification {verification.command}: {'passed' if verification.resolved else 'failed'}")
        return "\n".join(lines)

from __future__ import annotations

from pathlib import Path

from .diagnostics import DiagnosticEngine, ProjectAnalyzer
from .models import Report, Verification
from .providers import LLMProvider
from .tools import ToolError, ToolManager


class Agent:
    def __init__(
        self,
        project: str,
        provider: LLMProvider,
        fix_mode: bool = False,
        max_attempts: int = 2,
        timeout: int = 60,
    ):
        self.project = str(Path(project).expanduser().resolve())
        self.provider = provider
        self.fix_mode = fix_mode
        self.max_attempts = max_attempts
        self.tools = ToolManager(self.project, timeout=timeout)

    def run(
        self,
        error_text: str = "",
        commands: list[str] | None = None,
        report_mode: str = "text",
    ) -> tuple[Report, str]:
        commands = commands or []
        command_outputs: list[tuple[str, int, str, str]] = []

        # Investigation: run only commands the caller explicitly supplied.
        for command in commands:
            try:
                code, stdout, stderr = self.tools.run(command)
                command_outputs.append((command, code, stdout, stderr))
            except ToolError as exc:
                command_outputs.append((command, 126, "", str(exc)))

        analyzer = ProjectAnalyzer(self.tools)
        engine = DiagnosticEngine()
        findings, proposals = engine.diagnose(self.tools, error_text, command_outputs)

        report = Report(
            project=self.project,
            technologies=analyzer.technologies(),
            findings=findings,
            proposals=proposals,
        )

        if not analyzer.technologies():
            report.limitations.append("No recognized project metadata was found.")

        if self.fix_mode:
            report.fixes_applied = self._apply_safe_fixes(proposals)

            rerun_commands = commands or self._default_verification_commands()
            for attempt in range(1, self.max_attempts + 1):
                if not rerun_commands:
                    break
                for command in rerun_commands:
                    try:
                        code, stdout, stderr = self.tools.run(command)
                    except ToolError as exc:
                        code, stdout, stderr = 126, "", str(exc)
                    resolved = code == 0
                    evidence = (
                        f"Attempt {attempt}: exit code {code}; "
                        + ("command passed" if resolved else "command is still failing")
                    )
                    report.verifications.append(Verification(
                        command=command,
                        exit_code=code,
                        stdout=stdout,
                        stderr=stderr,
                        resolved=resolved,
                        evidence=evidence,
                    ))

                if any(item.resolved for item in report.verifications[-len(rerun_commands):]):
                    if all(item.resolved for item in report.verifications[-len(rerun_commands):]):
                        break
                if attempt >= self.max_attempts:
                    break

        unresolved = []
        if findings:
            unresolved.extend(
                f"{finding.category}: {finding.title}"
                for finding in findings
                if finding.category != "unclassified"
            )
        if self.fix_mode and report.verifications:
            unresolved = [
                item for item in unresolved
                if not all(verification.resolved for verification in report.verifications)
            ]
        report.unresolved = unresolved

        try:
            context = self._summary_context(report)
            provider_summary = self.provider.summarize(context)
        except Exception as exc:
            provider_summary = ""
            report.limitations.append(f"LLM summary unavailable: {exc}")

        return report, provider_summary

    def _apply_safe_fixes(self, proposals) -> list[str]:
        applied = []
        for proposal in proposals:
            if not proposal.safe_to_apply or not proposal.file_path:
                continue
            try:
                if proposal.file_path == "requirements.txt" and proposal.patch:
                    package = proposal.patch.strip()
                    path = self.tools.resolve("requirements.txt")
                    current = path.read_text(encoding="utf-8")
                    requirements = {line.strip().split(";", 1)[0].lower() for line in current.splitlines() if line.strip()}
                    if package.lower() not in requirements:
                        separator = "" if current.endswith("\n") or not current else "\n"
                        updated = current + separator + package + "\n"
                        path.write_text(updated, encoding="utf-8")
                        applied.append(f"requirements.txt: appended {package}")
                elif proposal.file_path == ".env.example" and proposal.patch:
                    path = self.tools.resolve(".env.example")
                    if path.exists():
                        current = path.read_text(encoding="utf-8")
                        line = proposal.patch.strip()
                        if line not in current.splitlines():
                            path.write_text(current.rstrip("\n") + "\n" + line + "\n", encoding="utf-8")
                            applied.append(".env.example: appended " + line)
                    else:
                        path.write_text(proposal.patch, encoding="utf-8")
                        applied.append(".env.example: created from required environment names")
            except (ToolError, OSError) as exc:
                report_message = f"{proposal.file_path}: fix not applied - {exc}"
                applied.append(report_message)
        return applied

    def _default_verification_commands(self) -> list[str]:
        files = set(self.tools.list_files())
        if "pytest.ini" in files or "pyproject.toml" in files or any(path.startswith("tests/") for path in files):
            return ["python -m pytest"]
        return []

    def _summary_context(self, report: Report) -> str:
        lines = [f"Project: {report.project}", f"Technologies: {', '.join(report.technologies) or 'unknown'}"]
        for finding in report.findings:
            lines.append(f"{finding.category}/{finding.title}: {finding.root_cause}")
        for fix in report.fixes_applied:
            lines.append(f"Applied: {fix}")
        for verification in report.verifications:
            lines.append(f"Verification {verification.command}: {'passed' if verification.resolved else 'failed'}")
        return "\n".join(lines)

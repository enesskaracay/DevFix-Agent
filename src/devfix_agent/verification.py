from __future__ import annotations

from .diagnostics import DiagnosticEngine
from .models import Finding, Verification
from .tools import ToolError, ToolManager, redact


class Verifier:
    def __init__(self, tools: ToolManager, max_attempts: int = 2):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.tools = tools
        self.max_attempts = max_attempts
        self.diagnostics = DiagnosticEngine()

    def verify(
        self,
        commands: list[str],
        initial_outputs: list[tuple[str, int, str, str]],
        findings: list[Finding],
    ) -> tuple[list[Verification], list[str]]:
        verifications: list[Verification] = []
        for attempt in range(1, self.max_attempts + 1):
            attempt_results = []
            for command in commands:
                safe_command = redact(command)
                try:
                    code, stdout, stderr = self.tools.run(command)
                except ToolError as exc:
                    code, stdout, stderr = 126, "", redact(str(exc))
                attempt_results.append(Verification(
                    command=safe_command,
                    exit_code=code,
                    stdout=stdout,
                    stderr=stderr,
                    resolved=code == 0,
                    evidence=(
                        f"Attempt {attempt}: exit code {code}; "
                        + ("command passed" if code == 0 else "command is still failing")
                    ),
                ))
            verifications.extend(attempt_results)
            if attempt_results and all(item.resolved for item in attempt_results):
                break

        return verifications, self._verified_findings(findings, initial_outputs, verifications)

    def _verified_findings(
        self,
        findings: list[Finding],
        initial_outputs: list[tuple[str, int, str, str]],
        verifications: list[Verification],
    ) -> list[str]:
        initial_categories: dict[str, set[str]] = {}
        for command, exit_code, stdout, stderr in initial_outputs:
            if exit_code == 0:
                continue
            command_findings, _ = self.diagnostics.diagnose(
                self.tools,
                stdout + "\n" + stderr,
                [],
            )
            initial_categories[command] = {finding.category for finding in command_findings}

        latest_by_command = {
            verification.command: verification
            for verification in verifications
        }
        resolved: list[str] = []
        for finding in findings:
            if finding.confidence != "confirmed" or finding.category == "unclassified":
                continue
            relevant_commands = [
                command
                for command, categories in initial_categories.items()
                if finding.category in categories
            ]
            relevant_verifications = [
                latest_by_command[command]
                for command in relevant_commands
                if command in latest_by_command
            ]
            if not relevant_commands or len(relevant_verifications) != len(relevant_commands):
                continue
            if not all(verification.resolved for verification in relevant_verifications):
                continue
            unresolved_categories = set()
            for verification in relevant_verifications:
                remaining_findings, _ = self.diagnostics.diagnose(
                    self.tools,
                    verification.stdout + "\n" + verification.stderr,
                    [],
                )
                unresolved_categories.update(item.category for item in remaining_findings)
            if finding.category not in unresolved_categories:
                resolved.append(finding.title)
        return resolved

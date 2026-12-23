from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .models import FixProposal, Report, ToolUse
from .orchestrator import Agent
from .patching import PatchManager
from .providers import ProviderError, create_provider
from .tools import ToolError, ToolManager, redact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devfix",
        description="Analyze and safely diagnose development project failures.",
        epilog=(
            "Live Gemini is the default and may send supplied error/log text, project files "
            "selected by the model, and approved command output to Google after best-effort "
            "redaction. Use --provider deterministic for local rules-only analysis."
        ),
    )
    parser.add_argument("project", nargs="?", default=".", help="Project directory (default: current directory)")
    parser.add_argument("--log", help="Read a log file inside the selected project directory")
    parser.add_argument("--error", "--error-text", dest="error_text", default="", help="Direct error text")
    parser.add_argument("--command", action="append", default=[], help="Explicitly allowed command to run; repeatable")
    parser.add_argument("--fix", action="store_true", help="Enable scoped, safe fixes")
    patch_actions = parser.add_mutually_exclusive_group()
    patch_actions.add_argument(
        "--apply-ai-fixes",
        action="store_true",
        help="Apply model-prepared patches after preview (explicit opt-in; separate from --fix)",
    )
    patch_actions.add_argument(
        "--undo-ai-fixes",
        action="store_true",
        help="Undo the latest DevFix AI patch batch if files have not changed since",
    )
    parser.add_argument("--attempts", type=int, default=2, help="Maximum verification attempts (default: 2)")
    parser.add_argument("--timeout", type=int, default=60, help="Command timeout in seconds")
    parser.add_argument(
        "--python",
        dest="python_executable",
        help="Python interpreter for python/pytest/pip checks (default: DevFix's current interpreter; relative paths resolve from the project)",
    )
    parser.add_argument("--provider", choices=["gemini", "ollama", "openai", "openai-compatible", "deterministic"], default="gemini")
    parser.add_argument("--model", help="LLM model name; defaults to the selected provider's current default")
    parser.add_argument("--base-url", help="Provider base URL")
    parser.add_argument("--api-key-env", help="Environment variable name containing the provider API key")
    parser.add_argument("--max-steps", type=int, default=8, help="Maximum AI tool calls per investigation (default: 8)")
    parser.add_argument("--agent-timeout", type=int, default=180, help="Maximum AI investigation time in seconds (default: 180)")
    parser.add_argument("--json", action="store_true", help="Print structured JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project = str(Path(args.project).expanduser().resolve())

    if args.attempts < 1:
        print("Error: --attempts must be at least 1", file=sys.stderr)
        return 2
    if args.timeout < 1:
        print("Error: --timeout must be at least 1 second", file=sys.stderr)
        return 2
    if args.max_steps < 1:
        print("Error: --max-steps must be at least 1", file=sys.stderr)
        return 2
    if args.agent_timeout < 1:
        print("Error: --agent-timeout must be at least 1 second", file=sys.stderr)
        return 2

    if args.undo_ai_fixes:
        if args.command or args.error_text.strip() or args.log or args.fix:
            print(
                "Error: --undo-ai-fixes cannot be combined with diagnostics, commands, or --fix.",
                file=sys.stderr,
            )
            return 2
        try:
            manager = PatchManager(ToolManager(project).project_root)
            results = manager.undo_latest()
        except (OSError, ToolError, ValueError) as exc:
            print(f"Error: {redact(str(exc))}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps([
                {"file_path": item.file_path, "status": item.status, "message": item.message}
                for item in results
            ], ensure_ascii=False, indent=2))
        else:
            print("DevFix AI patch undo:")
            for item in results:
                print(f"- {item.file_path or '(batch)'} [{item.status}]: {item.message}")
        return 0 if results and all(item.status == "rolled_back" for item in results) else 1

    try:
        error_text = redact(args.error_text)
        if args.log:
            error_text = ToolManager(project).read_text(args.log) + "\n" + error_text
        provider = create_provider(args.provider, args.model, args.base_url, args.api_key_env)
        if provider.is_live:
            print(
                "Notice: the selected live provider may receive redacted error/log text, "
                "tool-read project files, and explicitly approved command output.",
                file=sys.stderr,
            )
        agent = Agent(
            project=project,
            provider=provider,
            fix_mode=args.fix,
            max_attempts=args.attempts,
            timeout=args.timeout,
            max_steps=args.max_steps,
            agent_timeout=args.agent_timeout,
            python_executable=args.python_executable,
            apply_ai_fixes=args.apply_ai_fixes,
        )
        report, provider_summary = agent.run(error_text=error_text, commands=args.command)
    except (OSError, ToolError, ValueError, ProviderError) as exc:
        print(f"Error: {redact(str(exc))}", file=sys.stderr)
        return 2

    if args.json:
        payload = report.to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_report(report, provider_summary))
    if report.agent_status == "unavailable":
        return 2
    if report.agent_status == "insufficient_input":
        return 2
    return 0 if not report.unresolved else 1


def format_report(report: Report, provider_summary: str) -> str:
    lines = [
        "DevFix Agent Report",
        f"Project: {report.project}",
        f"Agent status: {report.agent_status} (live AI used: {'yes' if report.ai_agent_used else 'no'})",
        f"Technologies: {', '.join(report.technologies) if report.technologies else 'unknown'}",
        "",
        "Project metadata:",
    ]
    dependencies = report.project_metadata.get("dependencies", [])
    config_files = report.project_metadata.get("configuration_files", [])
    lines.append(f"- Dependencies: {', '.join(dependencies) if dependencies else 'none declared'}")
    lines.append(f"- Configuration files: {', '.join(config_files) if config_files else 'none found'}")
    lines.append(f"- Python interpreter: {report.project_metadata.get('python_executable', 'unknown')}")
    lines.extend([
        "",
        "AI investigation (model narrative; not independently verified):",
        report.agent_summary or "- No model diagnosis available.",
        "",
        "Tool activity:",
    ])
    if report.tool_uses:
        for use in report.tool_uses:
            status = "ok" if use.succeeded else "rejected/failed"
            if use.name == "run_check":
                exit_code = _run_check_exit_code(use)
                if exit_code is not None:
                    result = "passed" if exit_code == 0 else "failed"
                    status = f"{result} (exit {exit_code})"
                elif not use.succeeded:
                    status = "could not run"
                else:
                    status = "result unavailable"
            lines.append(f"- {use.name}({json.dumps(use.arguments, ensure_ascii=True)}) [{status}]")
            lines.append(f"  Result: {use.result[:1_200]}")
    else:
        lines.append("- No tools used.")

    lines.extend(["", "User-approved checks:"])
    if not report.approved_commands:
        lines.append("- None; no project checks were discovered or run.")
    else:
        for command in report.approved_commands:
            executions = [
                use for use in report.tool_uses
                if use.name == "run_check" and use.arguments.get("command") == command
            ]
            if not executions:
                lines.append(f"- {command}: not run.")
                continue
            for execution in executions:
                exit_code = _run_check_exit_code(execution)
                if exit_code is None:
                    lines.append(f"- {command}: result unavailable ({'ok' if execution.succeeded else 'failed'}).")
                    continue
                result = json.loads(execution.result)
                outcome = "passed" if exit_code == 0 else "failed"
                lines.append(f"- {command}: {outcome} (exit {exit_code}).")
                output = "\n".join(
                    text for text in (result.get("stdout"), result.get("stderr"))
                    if isinstance(text, str) and text.strip()
                )
                if output:
                    lines.append(f"  Output: {output[:800]}")

    lines.extend([
        "",
        "Related files:",
    ])
    if report.related_files:
        lines.extend(f"- {path}" for path in report.related_files)
    else:
        lines.append("- None identified.")
    for path, excerpt in report.related_file_evidence.items():
        lines.append(f"  {path} excerpt:\n{excerpt}")

    lines.extend([
        "",
        "Evidence-based findings:",
    ])
    evidence_findings = [finding for finding in report.findings if finding.origin != "model"]
    model_hypotheses = [finding for finding in report.findings if finding.origin == "model"]
    if not evidence_findings:
        lines.append("- No findings.")
    for finding in evidence_findings:
        if finding.title in report.resolved_findings:
            lines.append(f"- [verified symptom resolved] {finding.title}")
        else:
            lines.append(f"- [{finding.confidence}] {finding.title}")
        lines.append(f"  Cause: {finding.root_cause}")
        for evidence in finding.evidence:
            lines.append(f"  Evidence ({evidence.source}): {evidence.detail}")

    lines.extend(["", "Model hypotheses (not independently verified):"])
    if not model_hypotheses:
        lines.append("- None recorded.")
    for finding in model_hypotheses:
        lines.append(f"- [hypothesis] {finding.title}")
        lines.append(f"  Explanation: {finding.explanation}")
        lines.append(f"  Possible cause: {finding.root_cause}")
        for evidence in finding.evidence:
            lines.append(f"  Evidence ({evidence.source}): {evidence.detail}")

    lines.extend(["", "Proposed fixes:"])
    if not report.proposals:
        lines.append("- No file changes proposed.")
    for proposal in report.proposals:
        location = proposal.file_path or "no specific file"
        lines.append(f"- {proposal.title} ({location})")
        lines.append(f"  {proposal.description}")
        if proposal.patch is not None:
            lines.append(f"  Change preview: {proposal.patch.strip()}")
        if _proposal_was_applied(proposal, report.fixes_applied):
            lines.append("  Status: applied as a file edit only; this does not install packages or apply a general code patch.")
        elif not proposal.safe_to_apply:
            lines.append("  Status: proposed; requires manual review")
        else:
            lines.append("  Status: not applied; use --fix for supported edits or review the required manual action")

    lines.extend(["", "AI code change previews:"])
    if not report.ai_changes:
        lines.append("- None prepared.")
    for change in report.ai_changes:
        lines.append(f"- {change.file_path} [{change.status}]: {change.message}")
        lines.append(f"  Rationale: {change.rationale}")
        if change.diff:
            lines.append("  Diff:")
            lines.extend(f"    {line}" for line in change.diff.rstrip().splitlines())

    lines.extend([
        "",
        "File changes:",
    ])
    ai_file_changes = [
        change for change in report.ai_changes
        if change.status in {"applied", "rolled_back"}
    ]
    if not report.fixes_applied and not ai_file_changes:
        lines.append(
            "- None (read-only, preview-only, or no supported change was applied)."
        )
    else:
        lines.extend(f"- Applied limited fix: {fix}" for fix in report.fixes_applied)
        latest_checks = {}
        for verification in report.verifications:
            latest_checks[verification.command] = verification
        check_results = list(latest_checks.values())
        if not check_results:
            verification_status = "verification not run"
        elif all(item.resolved for item in check_results):
            verification_status = "approved checks passed"
        else:
            verification_status = "verification unresolved"
        for change in ai_file_changes:
            if change.status == "rolled_back":
                lines.append(f"- AI patch applied, then rolled back: {change.file_path}")
            else:
                lines.append(
                    f"- AI patch remains applied: {change.file_path} "
                    f"({verification_status}; relevance is shown per finding)"
                )

    lines.extend(["", "AI patch rollback:"])
    if not report.rollback_results:
        lines.append("- Not performed.")
    else:
        lines.extend(
            f"- {item.file_path or '(batch)'} [{item.status}]: {item.message}"
            for item in report.rollback_results
        )

    lines.extend(["", "Verification:"])
    if not report.verifications:
        lines.append("- Not run.")
    for verification in report.verifications:
        status = "PASSED" if verification.resolved else "FAILED"
        lines.append(f"- [{status}] {verification.command} (exit {verification.exit_code})")
        lines.append(f"  {verification.evidence}")
        output = "\n".join(
            text for text in (verification.stdout, verification.stderr) if text.strip()
        )
        if output:
            lines.append(f"  Output: {output[:800]}")

    lines.extend(["", "Unresolved:"])
    if not report.unresolved:
        lines.append("- None.")
    else:
        for item in report.unresolved:
            lines.append(f"- {item}")
    if report.unresolved:
        outcome = "UNRESOLVED / NOT VERIFIED"
    elif report.resolved_findings:
        outcome = "ISSUE VERIFIED RESOLVED"
    elif _only_compose_config_checks_passed(report):
        outcome = "COMPOSE CONFIG ACCEPTED; SERVICE HEALTH NOT VERIFIED"
    elif report.verifications and all(item.resolved for item in report.verifications):
        outcome = "APPROVED CHECKS PASSED; PROJECT NOT FULLY VERIFIED"
    elif _successful_run_checks(report):
        outcome = "APPROVED CHECKS PASSED; PROJECT NOT FULLY VERIFIED"
    elif report.approved_commands and any(
        use.name == "run_check" for use in report.tool_uses
    ):
        outcome = "APPROVED CHECKS INCOMPLETE; NOT ALL COMMANDS PASSED"
    elif not report.findings and not report.verifications:
        outcome = "NO FINDING TO VERIFY; NO CHECK WAS RUN"
    else:
        outcome = "NO VERIFIED RESOLUTION"
    lines.extend(["", f"Overall outcome: {outcome}"])
    if report.resolved_findings:
        lines.extend(["", "Verified resolved:"])
        lines.extend(
            f"- Observed symptom resolved: {title}"
            for title in report.resolved_findings
        )

    if provider_summary and provider_summary != report.agent_summary:
        lines.extend(["", "LLM summary:", provider_summary])
    if report.limitations:
        lines.extend(["", "Limitations:"])
        for limitation in report.limitations:
            lines.append(f"- {limitation}")
    return "\n".join(lines)


def _successful_run_checks(report: Report) -> bool:
    if not report.approved_commands:
        return False
    for command in report.approved_commands:
        executions = [
            use for use in report.tool_uses
            if use.name == "run_check" and use.arguments.get("command") == command
        ]
        if not executions:
            return False
        for use in executions:
            if not use.succeeded:
                return False
            if _run_check_exit_code(use) != 0:
                return False
    return True


def _only_compose_config_checks_passed(report: Report) -> bool:
    if not report.approved_commands or not all(
        re.match(
            r"^\s*(?:docker\s+compose|docker-compose|compose)\s+config\b",
            command,
            flags=re.IGNORECASE,
        )
        for command in report.approved_commands
    ):
        return False
    return _successful_run_checks(report)


def _run_check_exit_code(use: ToolUse) -> int | None:
    try:
        result = json.loads(use.result)
    except json.JSONDecodeError:
        return None
    if isinstance(result, dict) and isinstance(result.get("exit_code"), int):
        return result["exit_code"]
    return None


def _proposal_was_applied(proposal: FixProposal, fixes_applied: list[str]) -> bool:
    if not proposal.file_path or not proposal.patch:
        return False
    if proposal.file_path == "requirements.txt":
        expected = f"requirements.txt: appended {proposal.patch.strip()}"
        return expected in fixes_applied
    if proposal.file_path == ".env.example":
        variable = proposal.patch.partition("=")[0].strip()
        return any(
            fix in {
                f".env.example: added {variable}",
                f".env.example: created with {variable}",
            }
            for fix in fixes_applied
        )
    return False

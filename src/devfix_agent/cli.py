from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import Report
from .orchestrator import Agent
from .providers import create_provider
from .tools import ToolError, ToolManager, redact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devfix",
        description="Analyze and safely diagnose development project failures.",
    )
    parser.add_argument("project", nargs="?", default=".", help="Project directory (default: current directory)")
    parser.add_argument("--log", help="Read a log file inside the selected project directory")
    parser.add_argument("--error", "--error-text", dest="error_text", default="", help="Direct error text")
    parser.add_argument("--command", action="append", default=[], help="Explicitly allowed command to run; repeatable")
    parser.add_argument("--fix", action="store_true", help="Enable scoped, safe fixes")
    parser.add_argument("--attempts", type=int, default=2, help="Maximum verification attempts (default: 2)")
    parser.add_argument("--timeout", type=int, default=60, help="Command timeout in seconds")
    parser.add_argument("--provider", choices=["deterministic", "fake", "ollama", "openai", "openai-compatible"], default="deterministic")
    parser.add_argument("--model", default="llama3.2", help="LLM model name")
    parser.add_argument("--base-url", help="Provider base URL")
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

    try:
        error_text = redact(args.error_text)
        if args.log:
            error_text = ToolManager(project).read_text(args.log) + "\n" + error_text
        provider = create_provider(args.provider, args.model, args.base_url)
        agent = Agent(
            project=project,
            provider=provider,
            fix_mode=args.fix,
            max_attempts=args.attempts,
            timeout=args.timeout,
        )
        report, provider_summary = agent.run(error_text=error_text, commands=args.command)
    except (OSError, ToolError, ValueError) as exc:
        print(f"Error: {redact(str(exc))}", file=sys.stderr)
        return 2

    if args.json:
        payload = report.to_dict()
        payload["provider_summary"] = provider_summary
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_report(report, provider_summary))
    return 0 if not report.unresolved else 1


def format_report(report: Report, provider_summary: str) -> str:
    lines = [
        "DevFix Agent Report",
        f"Project: {report.project}",
        f"Technologies: {', '.join(report.technologies) if report.technologies else 'unknown'}",
        "",
        "Project metadata:",
    ]
    dependencies = report.project_metadata.get("dependencies", [])
    config_files = report.project_metadata.get("configuration_files", [])
    lines.append(f"- Dependencies: {', '.join(dependencies) if dependencies else 'none declared'}")
    lines.append(f"- Configuration files: {', '.join(config_files) if config_files else 'none found'}")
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
        "Findings:",
    ])
    if not report.findings:
        lines.append("- No findings.")
    for finding in report.findings:
        lines.append(f"- [{finding.confidence}] {finding.title}")
        lines.append(f"  Cause: {finding.root_cause}")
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
        if not proposal.safe_to_apply:
            lines.append("  Status: proposed; requires manual review")

    lines.extend(["", "Fixes applied:"])
    if not report.fixes_applied:
        lines.append("- None (read-only mode or no safe fix)." )
    else:
        for fix in report.fixes_applied:
            lines.append(f"- {fix}")

    lines.extend(["", "Verification:"])
    if not report.verifications:
        lines.append("- Not run.")
    for verification in report.verifications:
        status = "PASSED" if verification.resolved else "FAILED"
        lines.append(f"- [{status}] {verification.command} (exit {verification.exit_code})")
        lines.append(f"  {verification.evidence}")

    lines.extend(["", "Unresolved:"])
    if not report.unresolved:
        lines.append("- None.")
    else:
        for item in report.unresolved:
            lines.append(f"- {item}")
    if report.resolved_findings:
        lines.extend(["", "Verified resolved:"])
        lines.extend(f"- {title}" for title in report.resolved_findings)

    if provider_summary:
        lines.extend(["", "LLM summary:", provider_summary])
    if report.limitations:
        lines.extend(["", "Limitations:"])
        for limitation in report.limitations:
            lines.append(f"- {limitation}")
    return "\n".join(lines)

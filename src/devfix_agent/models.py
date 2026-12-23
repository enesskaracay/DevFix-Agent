from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str = ""
    thought_signature: str | None = None


@dataclass(frozen=True)
class AgentTurn:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ConversationMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str = ""
    tool_name: str = ""


@dataclass(frozen=True)
class ToolUse:
    name: str
    arguments: dict[str, Any]
    result: str
    succeeded: bool


@dataclass(frozen=True)
class Evidence:
    source: str
    detail: str


@dataclass(frozen=True)
class Finding:
    category: str
    title: str
    explanation: str
    evidence: tuple[Evidence, ...]
    confidence: Literal["confirmed", "hypothesis"]
    root_cause: str
    origin: Literal["diagnostic", "model"] = "diagnostic"


@dataclass(frozen=True)
class FixProposal:
    title: str
    description: str
    file_path: str | None
    patch: str | None = None
    rationale: str = ""
    safe_to_apply: bool = False


@dataclass(frozen=True)
class Verification:
    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    resolved: bool
    evidence: str


@dataclass
class PatchRecord:
    file_path: str
    rationale: str
    diff: str
    status: str
    message: str


@dataclass
class Report:
    project: str
    agent_status: str = "not_started"
    ai_agent_used: bool = False
    agent_summary: str = ""
    tool_uses: list[ToolUse] = field(default_factory=list)
    technologies: list[str] = field(default_factory=list)
    project_metadata: dict[str, object] = field(default_factory=dict)
    related_files: list[str] = field(default_factory=list)
    related_file_evidence: dict[str, str] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    proposals: list[FixProposal] = field(default_factory=list)
    ai_changes: list[PatchRecord] = field(default_factory=list)
    rollback_results: list[PatchRecord] = field(default_factory=list)
    fixes_applied: list[str] = field(default_factory=list)
    verifications: list[Verification] = field(default_factory=list)
    resolved_findings: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    approved_commands: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

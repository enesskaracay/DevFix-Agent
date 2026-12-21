from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal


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
class Report:
    project: str
    technologies: list[str] = field(default_factory=list)
    project_metadata: dict[str, object] = field(default_factory=dict)
    related_files: list[str] = field(default_factory=list)
    related_file_evidence: dict[str, str] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    proposals: list[FixProposal] = field(default_factory=list)
    fixes_applied: list[str] = field(default_factory=list)
    verifications: list[Verification] = field(default_factory=list)
    resolved_findings: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

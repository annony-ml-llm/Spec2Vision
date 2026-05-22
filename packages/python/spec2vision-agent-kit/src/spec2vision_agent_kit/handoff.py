from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


# AI-ANCHOR: agent-kit: role handoff payload
@dataclass(slots=True)
class HandoffPayload:
    source_role: str
    target_role: str
    summary: str
    artifacts: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()


@dataclass(slots=True)
class RoleInput:
    run_id: str
    task_id: str
    spec_version: str
    spec: Mapping[str, Any]
    artifact_root: Path
    prompt: str
    context: str
    max_context_chars: int
    context_keys: tuple[str, ...]
    round_index: int = 1
    attempt_index: int = 1
    incoming_handoff: HandoffPayload | None = None


@dataclass(slots=True)
class RoleOutput:
    role: str
    summary: str
    artifacts: tuple[str, ...] = ()
    contract_outputs: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    log: str | None = None


@dataclass(slots=True)
class RoleExecutionRecord:
    role: str
    summary: str
    artifacts: tuple[str, ...]
    handoff_to: str | None = None
    status: str = "completed"
    attempt_count: int = 1
    duration_ms: float = 0.0
    started_at: str | None = None
    ended_at: str | None = None
    log: str | None = None

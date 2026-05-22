from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# AI-ANCHOR: runtime: run state snapshot
class RuntimeState(BaseModel):
    run_id: str
    current_role: str | None = None
    completed_roles: list[str] = Field(default_factory=list)


class DryRunStep(BaseModel):
    role: str
    summary: str
    artifacts: list[str] = Field(default_factory=list)
    handoff_to: str | None = None
    status: str = "completed"
    attempt_index: int = 0
    attempt_count: int = 1
    duration_ms: float = 0.0
    started_at: datetime | None = None
    ended_at: datetime | None = None
    log: str | None = None
    contract_outputs: list[str] = Field(default_factory=list)
    prompt_chars: int = 0
    context_chars: int = 0
    output_chars: int = 0
    estimated_tokens_prompt: int = 0
    estimated_tokens_output: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DryRunResult(BaseModel):
    steps: list[DryRunStep] = Field(default_factory=list)
    produced_artifacts: list[str] = Field(default_factory=list)
    log_lines: list[str] = Field(default_factory=list)
    halted: bool = False
    halt_reason: str | None = None

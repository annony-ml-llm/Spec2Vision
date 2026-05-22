from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Protocol

import yaml

from spec2vision_agent_kit.handoff import HandoffPayload
from spec2vision_agent_runtime.llm import (
    LLMClientError,
    llm_retry_summary_from_call_record,
)
from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity
from spec2vision_core.failures import normalize_finding_code


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _normalize_relative_path(relative_path: str) -> str:
    normalized = relative_path.replace("\\", "/").lstrip("/")
    if any(part == ".." for part in Path(normalized).parts):
        raise ValueError(f"relative_path must not traverse upward: {relative_path}")
    return normalized


@dataclass(slots=True)
class RoleResult:
    role: str
    status: str
    attempt_index: int
    attempt_count: int
    started_at: datetime | None
    ended_at: datetime | None
    duration_ms: float
    summary: str
    log: str | None
    handoff_to: str | None
    artifacts: tuple[str, ...] = ()
    contract_outputs: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RoleExecutionResult(RoleResult):
    """Runtime role execution record for phase 2 step persistence."""


class RoleExecutor(Protocol):
    def execute(
        self,
        *,
        run_id: str,
        task_id: str,
        normalized_spec: Mapping[str, Any],
        artifact_root: Path,
        context: str,
        attempt_index: int,
        max_retries: int,
        spec_version: str,
        prompt: str,
        context_keys: tuple[str, ...],
        round_index: int,
        incoming_handoff: HandoffPayload | None,
    ) -> RoleResult: ...


# AI-ANCHOR: runtime-role-base: bounded logging for deterministic persisted step logs.
def bounded_log(text: str, max_chars: int = 50000) -> str:
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if len(text) <= max_chars:
        return text
    overflow = len(text) - max_chars
    suffix = f"\n...[truncated {overflow} chars]"
    keep = max_chars - len(suffix)
    if keep <= 0:
        return text[:max_chars]
    return f"{text[:keep]}{suffix}"


def write_text_artifact(artifact_root: Path, relative_path: str, content: str) -> str:
    normalized = _normalize_relative_path(relative_path)
    target = artifact_root / normalized
    _ensure_parent(target)
    # AI-ANCHOR: runtime-role-base: force LF newlines for deterministic artifact bytes.
    target.write_text(content, encoding="utf-8", newline="\n")
    return normalized


def write_json_artifact(artifact_root: Path, relative_path: str, payload: Any) -> str:
    normalized = _normalize_relative_path(relative_path)
    target = artifact_root / normalized
    _ensure_parent(target)
    target.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    return normalized


def write_yaml_artifact(artifact_root: Path, relative_path: str, payload: Any) -> str:
    normalized = _normalize_relative_path(relative_path)
    target = artifact_root / normalized
    _ensure_parent(target)
    target.write_text(
        yaml.safe_dump(
            payload,
            sort_keys=True,
            allow_unicode=False,
            default_flow_style=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return normalized


def strip_code_fences(payload_text: str) -> str:
    stripped = payload_text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) <= 1:
        return stripped
    if lines[-1].strip() == "```":
        lines = lines[1:-1]
    else:
        lines = lines[1:]
    return "\n".join(lines).strip()


def parse_json_object(payload_text: str) -> dict[str, Any]:
    candidate = strip_code_fences(payload_text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # AI-ANCHOR: runtime-role-base: recover first JSON object from mixed LLM output while keeping deterministic parsing behavior.
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if match is None:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise TypeError("expected JSON object payload")
    return parsed


def write_llm_transcript_artifact(
    artifact_root: Path,
    *,
    role: str,
    attempt_index: int,
    call_index: int,
    call_record: Mapping[str, Any],
) -> str:
    safe_role = role.strip().lower()
    return write_json_artifact(
        artifact_root,
        f"{safe_role}/llm_calls/attempt-{attempt_index:02d}-call-{call_index:02d}.json",
        dict(call_record),
    )


class ContractViolation(RuntimeError):
    """Role output violated explicit inter-role contract."""


class ToolFailure(RuntimeError):
    """Role-side tool call failed and blocked completion."""


class GenerationFailure(RuntimeError):
    """Role failed to synthesize requested artifacts."""


class IntegrationFailure(RuntimeError):
    """Role produced artifacts but integration checks failed."""


class LLMCallFailure(RuntimeError):
    """LLM provider call failed for this role."""

    def __init__(
        self,
        message: str,
        *,
        retry_metadata: Mapping[str, Any] | None = None,
        artifacts: tuple[str, ...] = (),
        call_record: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_metadata = {} if retry_metadata is None else dict(retry_metadata)
        self.artifacts = tuple(artifacts)
        self.call_record = {} if call_record is None else dict(call_record)


class LLMOutputSchemaInvalid(RuntimeError):
    """LLM response failed required schema validation."""


class LLMMissingRequiredArtifacts(RuntimeError):
    """LLM output omitted artifacts required by role contract."""


class LLMHallucinatedPaths(RuntimeError):
    """LLM referenced artifact paths outside role output root."""


def llm_call_failure_from_client_error(
    *,
    role: str,
    artifact_root: Path,
    attempt_index: int,
    call_index: int,
    exc: LLMClientError,
) -> LLMCallFailure:
    call_record = dict(exc.call_record) if isinstance(exc.call_record, Mapping) else {}
    transcript_path: str | None = None
    if call_record:
        # AI-ANCHOR: runtime-llm-failure-transcript: persist failure-side LLM
        # transcripts so retry classification and terminal transport evidence stay
        # machine-readable even when the role halts before returning a result.
        transcript_path = write_llm_transcript_artifact(
            artifact_root,
            role=role,
            attempt_index=attempt_index,
            call_index=call_index,
            call_record=call_record,
        )
    artifacts = () if transcript_path is None else (transcript_path,)
    retry_metadata = llm_retry_summary_from_call_record(call_record)
    if transcript_path is not None:
        retry_metadata = {
            **retry_metadata,
            "llm_transcripts": [transcript_path],
        }
    return LLMCallFailure(
        f"{role} llm call failed: {exc}",
        retry_metadata=retry_metadata,
        artifacts=artifacts,
        call_record=call_record,
    )


def exception_to_finding(
    exc: Exception,
    *,
    run_id: str = "unknown",
    evidence_refs: list[str] | None = None,
    source: str = "runtime",
) -> Finding:
    # AI-ANCHOR: runtime-role-base: map typed runtime failures to canonical
    # finding codes so downstream persistence/classification stays consistent.
    category_map = {
        ContractViolation: "CONTRACT_OUTPUT_MISSING",
        ToolFailure: "TOOL_EXECUTION_FAILED",
        GenerationFailure: "ROLE_EXECUTION_FAILED",
        IntegrationFailure: "INTEGRATION_FAILURE",
        LLMCallFailure: "LLM_CALL_FAILED",
        LLMOutputSchemaInvalid: "LLM_OUTPUT_SCHEMA_INVALID",
        LLMMissingRequiredArtifacts: "LLM_MISSING_REQUIRED_ARTIFACTS",
        LLMHallucinatedPaths: "LLM_HALLUCINATED_PATHS",
    }
    remediation_map = {
        ContractViolation: "Ensure all required contract outputs are emitted.",
        ToolFailure: "Verify tool availability, arguments, and runtime permissions.",
        GenerationFailure: "Simplify generation scope and retry with constrained output.",
        IntegrationFailure: "Validate interfaces and artifact wiring between roles.",
        LLMCallFailure: "Retry with backoff or verify LLM endpoint/model configuration.",
        LLMOutputSchemaInvalid: "Constrain the output schema and retry generation.",
        LLMMissingRequiredArtifacts: "Regenerate all required artifacts declared by the role contract.",
        LLMHallucinatedPaths: "Restrict writes to the allowed role artifact directory.",
    }
    category = "ROLE_EXECUTION_FAILED"
    remediation_hint = "Inspect role logs and retry with corrected inputs."
    for exc_type, mapped_category in category_map.items():
        if isinstance(exc, exc_type):
            category = mapped_category
            remediation_hint = remediation_map[exc_type]
            break

    message = bounded_log(str(exc), max_chars=4000) if str(exc) else type(exc).__name__
    refs = evidence_refs if evidence_refs else ["runtime.execution"]
    normalized_code = normalize_finding_code(
        category,
        message=message,
        evidence_refs=refs,
        source=source,
    )
    stage = source.strip().lower() if source.strip() else None
    return Finding(
        run_id=run_id,
        severity=FindingSeverity.ERROR,
        category=normalized_code,
        message=message,
        evidence_refs=refs,
        remediation_hint=remediation_hint,
        source=source,
        stage=stage,
        role=stage,
        timestamp=datetime.now(tz=UTC),
    )

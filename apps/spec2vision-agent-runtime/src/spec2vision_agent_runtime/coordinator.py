from __future__ import annotations

import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spec2vision_agent_kit.handoff import (
    HandoffPayload,
)
from spec2vision_agent_kit.prompts import (
    get_role_prompt_metadata,
    get_role_prompt_template,
    render_role_prompt_with_manifest,
)
from spec2vision_agent_kit.roles import AgentRole
from spec2vision_ctx import ContextAssembler, build_default_layers

from spec2vision_agent_runtime.llm import LLMClient
from spec2vision_agent_runtime.loop import ordered_roles, required_outputs
from spec2vision_agent_runtime.roles.architect import ArchitectRole
from spec2vision_agent_runtime.roles.base import (
    ContractViolation,
    GenerationFailure,
    LLMCallFailure,
    LLMHallucinatedPaths,
    LLMMissingRequiredArtifacts,
    LLMOutputSchemaInvalid,
    RoleExecutionResult,
    RoleResult,
    bounded_log,
    exception_to_finding,
    write_json_artifact,
    write_text_artifact,
)
from spec2vision_agent_runtime.roles.critic import CriticRole
from spec2vision_agent_runtime.roles.data_validator import DataValidatorRole
from spec2vision_agent_runtime.roles.generator import GeneratorRole
from spec2vision_agent_runtime.roles.tester import TesterRole
from spec2vision_agent_runtime.roles.verification_meta import VerificationMetaRole
from spec2vision_agent_runtime.state import DryRunResult, DryRunStep


# AI-ANCHOR: runtime: role handler registry
ROLE_HANDLER_MAP = {
    AgentRole.ARCHITECT: ArchitectRole,
    AgentRole.GENERATOR: GeneratorRole,
    AgentRole.DATA_VALIDATOR: DataValidatorRole,
    AgentRole.TESTER: TesterRole,
    AgentRole.CRITIC: CriticRole,
    AgentRole.VERIFICATION_META: VerificationMetaRole,
}


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _normalize_disabled_roles(
    disabled_roles: Sequence[AgentRole | str] | None,
) -> set[AgentRole]:
    normalized: set[AgentRole] = set()
    for role in disabled_roles or ():
        if isinstance(role, AgentRole):
            normalized.add(role)
            continue
        normalized.add(AgentRole(str(role).strip().lower()))
    return normalized


def _estimate_tokens(char_count: int, *, chars_per_token: int) -> int:
    # AI-ANCHOR: runtime-trace: deterministic token estimate heuristic uses fixed chars/token ratio.
    if char_count <= 0:
        return 0
    divisor = max(1, chars_per_token)
    return (char_count + divisor - 1) // divisor


def _capture_excerpt(
    payload: Mapping[str, Any],
    key_candidates: tuple[str, ...],
    *,
    max_chars: int,
) -> str:
    for key in key_candidates:
        value = payload.get(key)
        if value is None:
            continue
        return bounded_log(str(value), max_chars=max_chars)
    return ""


def _write_canonical_context_artifacts(
    *,
    context_artifact_root: Path,
    context_text: str,
    context_manifest: Mapping[str, Any],
) -> tuple[str, str]:
    # AI-ANCHOR: runtime-canonical-context-persistence: refresh the root-level
    # context snapshot after each role context build so early primary halts still
    # preserve the latest real context in the bundle contract.
    canonical_context_text = write_text_artifact(
        context_artifact_root,
        "context/context.txt",
        context_text,
    )
    canonical_context_manifest = write_json_artifact(
        context_artifact_root,
        "context/context_manifest.json",
        context_manifest,
    )
    return canonical_context_text, canonical_context_manifest


def _extract_llm_metrics(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "llm_call_count": int(metadata.get("llm_call_count") or 0),
        "llm_latency_ms": float(metadata.get("llm_latency_ms") or 0.0),
        "llm_prompt_tokens": int(metadata.get("llm_prompt_tokens") or 0),
        "llm_completion_tokens": int(metadata.get("llm_completion_tokens") or 0),
        "llm_total_tokens": int(metadata.get("llm_total_tokens") or 0),
        "llm_tokens_estimated": bool(metadata.get("llm_tokens_estimated") or False),
        "llm_retry_attempts": int(metadata.get("llm_retry_attempts") or 0),
        "llm_retryable": bool(metadata.get("llm_retryable") or False),
        "llm_retry_exhausted": bool(metadata.get("llm_retry_exhausted") or False),
        "llm_succeeded_after_retry": bool(
            metadata.get("llm_succeeded_after_retry") or False
        ),
        "llm_failure_classification": str(
            metadata.get("llm_failure_classification") or "none"
        ),
        "llm_last_error_type": str(metadata.get("llm_last_error_type") or ""),
        "llm_last_error_message_excerpt": str(
            metadata.get("llm_last_error_message_excerpt") or ""
        ),
        "llm_retry_delay_schedule_used": (
            [
                float(item)
                for item in metadata.get("llm_retry_delay_schedule_used", [])
                if isinstance(item, int | float)
            ]
            if isinstance(metadata.get("llm_retry_delay_schedule_used"), list)
            else []
        ),
    }


def _retry_prompt_suffix(
    *,
    role: str,
    retry_index: int,
    retry_findings: list[Any],
    max_chars: int,
) -> str:
    if not retry_findings:
        return ""
    latest = retry_findings[-1]
    code = str(getattr(latest, "code", "ROLE_EXECUTION_FAILED")).strip()
    message = str(getattr(latest, "message", "")).strip()
    evidence_refs_raw = getattr(latest, "evidence_refs", [])
    evidence_refs = (
        [str(item).strip() for item in evidence_refs_raw if str(item).strip()]
        if isinstance(evidence_refs_raw, list)
        else []
    )
    evidence_preview = evidence_refs[:5]
    # AI-ANCHOR: runtime-retry-feedback: inject compact failure signatures into retry prompts so each attempt has deterministic, attributable recovery context.
    suffix_lines = [
        "RetryFailureContext:",
        f"- role: {role}",
        f"- retry_index: {retry_index}",
        f"- latest_failure_code: {code or 'ROLE_EXECUTION_FAILED'}",
        f"- latest_failure_message: {bounded_log(message, max_chars=max_chars)}",
        f"- latest_evidence_refs: {evidence_preview}",
        "RetryDirective:",
        "- Address the latest failure directly before adding new behavior.",
        "- Keep outputs contract-compliant and deterministic.",
    ]
    return "\n".join(suffix_lines)


def _halt_reason_for_exception(exc: Exception) -> str:
    if isinstance(exc, ContractViolation):
        return "contract_violation"
    if isinstance(exc, LLMOutputSchemaInvalid):
        return "llm_output_schema_invalid"
    if isinstance(exc, LLMMissingRequiredArtifacts):
        return "llm_missing_required_artifacts"
    if isinstance(exc, LLMHallucinatedPaths):
        return "llm_hallucinated_paths"
    if isinstance(exc, LLMCallFailure):
        return "llm_call_failed"
    return "role_execution_failed"


def _to_dry_run_steps(records: list[RoleExecutionResult]) -> list[DryRunStep]:
    return [
        DryRunStep(
            role=record.role,
            summary=record.summary,
            artifacts=list(record.artifacts),
            handoff_to=record.handoff_to,
            status=record.status,
            attempt_index=record.attempt_index,
            attempt_count=record.attempt_count,
            duration_ms=record.duration_ms,
            started_at=record.started_at,
            ended_at=record.ended_at,
            log=record.log,
            contract_outputs=list(record.contract_outputs),
            prompt_chars=int(record.metadata.get("prompt_chars") or 0),
            context_chars=int(record.metadata.get("context_chars") or 0),
            output_chars=int(record.metadata.get("output_chars") or 0),
            estimated_tokens_prompt=int(
                record.metadata.get("estimated_tokens_prompt") or 0
            ),
            estimated_tokens_output=int(
                record.metadata.get("estimated_tokens_output") or 0
            ),
            metadata=(
                dict(record.metadata) if isinstance(record.metadata, Mapping) else {}
            ),
        )
        for record in records
    ]


# AI-ANCHOR: runtime: deterministic coordinator with retries and halts
class RuntimeCoordinator:
    def __init__(
        self,
        *,
        llm_client: LLMClient | None = None,
        max_rounds: int = 8,
        max_role_retries: int = 2,
        retry_backoff_ms: int = 0,
        halt_on_contract_violation: bool = True,
        max_chars_per_layer: int = 12000,
        max_total_context_chars: int = 48000,
        enable_trace_logging: bool = True,
        token_estimate_chars_per_token: int = 4,
        trace_capture_max_chars: int = 4000,
    ) -> None:
        self._llm_client = llm_client or LLMClient()
        self._max_rounds = max_rounds
        self._max_role_retries = max_role_retries
        self._retry_backoff_ms = retry_backoff_ms
        self._halt_on_contract_violation = halt_on_contract_violation
        self._max_chars_per_layer = max_chars_per_layer
        self._max_total_context_chars = max_total_context_chars
        self._enable_trace_logging = enable_trace_logging
        self._token_estimate_chars_per_token = max(1, token_estimate_chars_per_token)
        self._trace_capture_max_chars = max(256, trace_capture_max_chars)
        self._context_assembler = ContextAssembler(
            max_chars_per_layer=max_chars_per_layer,
            max_total_chars=max_total_context_chars,
        )

    def plan_execution(
        self,
        *,
        disabled_roles: Sequence[AgentRole | str] | None = None,
    ) -> list[str]:
        return [
            role.value
            for role in self._resolved_role_order(disabled_roles=disabled_roles)
        ]

    def _resolved_role_order(
        self,
        *,
        disabled_roles: Sequence[AgentRole | str] | None = None,
    ) -> tuple[AgentRole, ...]:
        disabled = _normalize_disabled_roles(disabled_roles)
        # AI-ANCHOR: runtime-role-ablation: primary-variant conditions remove
        # roles by filtering the canonical execution spine without mutating role handlers.
        role_order = tuple(role for role in ordered_roles() if role not in disabled)
        if not role_order:
            raise ValueError("at least one runtime role must remain enabled")
        return role_order

    def llm_config_snapshot(self) -> dict[str, Any]:
        return self._llm_client.config_snapshot

    def _build_context(
        self,
        *,
        run_id: str,
        role: str,
        spec: Mapping[str, Any],
        run_history: list[dict[str, Any]] | None,
        failure_patterns: list[dict[str, Any]] | None,
        prompt_template_id: str,
        prompt_template_version: str,
        role_instructions: str,
    ) -> tuple[str, dict[str, Any]]:
        layers = build_default_layers(
            spec=spec,
            run_history=run_history,
            failure_patterns=failure_patterns,
            role_instructions=role_instructions,
        )
        assembled = self._context_assembler.assemble_with_manifest(
            run_id=run_id,
            role=role,
            prompt_template_id=prompt_template_id,
            prompt_template_version=prompt_template_version,
            layers=layers,
        )
        return (
            assembled.context_text,
            assembled.context_manifest.model_dump(
                mode="json",
                by_alias=True,
                round_trip=True,
                exclude_computed_fields=True,
            ),
        )

    def run_execution(
        self,
        *,
        run_id: str,
        task_id: str,
        spec: Mapping[str, Any],
        artifact_root: Path,
        run_history: list[dict[str, Any]] | None = None,
        failure_patterns: list[dict[str, Any]] | None = None,
        disabled_roles: Sequence[AgentRole | str] | None = None,
        mechanism_switches: Mapping[str, Any] | None = None,
        evaluation_profile: str = "standard",
    ) -> DryRunResult:
        role_order = self._resolved_role_order(disabled_roles=disabled_roles)
        normalized_mechanism_switches = (
            {
                str(key): mechanism_switches[key]
                for key in sorted(_as_mapping(mechanism_switches))
            }
            if isinstance(mechanism_switches, Mapping)
            else {}
        )
        role_execution: list[RoleExecutionResult] = []
        logs: list[str] = []
        produced_artifacts: list[str] = []
        handoff: HandoffPayload | None = None
        spec_version = str(spec.get("version", "unknown"))
        context_keys = tuple(sorted(spec.keys()))
        round_index = 1
        role_artifact_root = artifact_root / "roles"
        role_artifact_root.mkdir(parents=True, exist_ok=True)
        context_artifact_root = artifact_root
        last_role = role_order[-1] if role_order else None

        for role in role_order:
            if round_index > self._max_rounds:
                logs.append("runtime halted: max rounds exceeded")
                return DryRunResult(
                    steps=_to_dry_run_steps(role_execution),
                    produced_artifacts=produced_artifacts,
                    log_lines=logs,
                    halted=True,
                    halt_reason="max_rounds_exceeded",
                )

            handler = ROLE_HANDLER_MAP[role](llm_client=self._llm_client)
            role_name = role.value
            prompt_metadata = get_role_prompt_metadata(role_name)
            role_template = get_role_prompt_template(role_name)
            context_text, context_manifest = self._build_context(
                run_id=run_id,
                role=role_name,
                spec=spec,
                run_history=run_history,
                failure_patterns=failure_patterns,
                prompt_template_id=str(prompt_metadata["template_id"]),
                prompt_template_version=str(prompt_metadata["template_version"]),
                role_instructions=role_template.format(task_id=task_id).strip(),
            )
            rendered_prompt = render_role_prompt_with_manifest(
                role_name,
                normalized_spec=spec,
                context=context_text,
                run_metadata={
                    "run_id": run_id,
                    "task_id": task_id,
                    "role": role_name,
                    "spec_version": spec_version,
                    "round_index": round_index,
                },
                include_render_timestamp=False,
            )
            prompt_manifest_path = write_json_artifact(
                context_artifact_root,
                f"prompts/{role_name}/prompt_manifest.json",
                rendered_prompt.prompt_manifest,
            )
            # AI-ANCHOR: runtime: bind context to the exact prompt manifest used for this role execution.
            context_manifest["prompt_manifest_path"] = prompt_manifest_path
            context_text_path = write_text_artifact(
                context_artifact_root,
                f"context/{role_name}/context.txt",
                context_text,
            )
            context_manifest_path = write_json_artifact(
                context_artifact_root,
                f"context/{role_name}/context_manifest.json",
                context_manifest,
            )
            role_context_artifact_refs = (
                prompt_manifest_path,
                context_text_path,
                context_manifest_path,
            )
            canonical_context_artifact_refs = _write_canonical_context_artifacts(
                context_artifact_root=context_artifact_root,
                context_text=context_text,
                context_manifest=context_manifest,
            )
            context_artifact_refs = role_context_artifact_refs
            if role == last_role:
                context_artifact_refs = (
                    *role_context_artifact_refs,
                    *canonical_context_artifact_refs,
                )
            prompt_text = rendered_prompt.prompt_text
            prompt_chars = len(prompt_text)
            context_chars = len(context_text)
            estimated_tokens_prompt = _estimate_tokens(
                prompt_chars,
                chars_per_token=self._token_estimate_chars_per_token,
            )
            required = set(required_outputs(role))

            output: RoleResult | None = None
            attempt_metadata: dict[str, Any] = {}
            attempt_index = 0
            attempt_count = 0
            started_at = _utc_now()
            start_perf = time.perf_counter()
            execution_status = "completed"
            role_log = ""
            last_exception: Exception | None = None
            retry_findings: list[Any] = []
            failure_artifact_refs: tuple[str, ...] = ()

            for current_attempt_index in range(0, self._max_role_retries + 1):
                attempt_index = current_attempt_index
                attempt_count = current_attempt_index + 1
                attempt_metadata = {}
                try:
                    attempt_prompt = prompt_text
                    # AI-ANCHOR: runtime-retry-suffix-initialization: initialize
                    # retry suffix per attempt to prevent unbound-local failures
                    # on first-pass executions with no prior retry findings.
                    retry_suffix = ""
                    if retry_findings:
                        retry_suffix = _retry_prompt_suffix(
                            role=role_name,
                            retry_index=current_attempt_index,
                            retry_findings=retry_findings,
                            max_chars=self._trace_capture_max_chars,
                        )
                    if retry_suffix:
                        attempt_prompt = f"{prompt_text}\n\n{retry_suffix}"
                    generator_execute_kwargs: dict[str, Any] = {}
                    if role == AgentRole.GENERATOR:
                        # AI-ANCHOR: runtime-generator-mechanism-switch-forwarding:
                        # pass experiment mechanism switches only to generator so
                        # ablation conditions stay localized to generator behavior.
                        generator_execute_kwargs["mechanism_switches"] = (
                            normalized_mechanism_switches
                        )
                    if role == AgentRole.TESTER:
                        # AI-ANCHOR: runtime-tester-evaluation-profile: forward
                        # explicit experiment evaluation profile only to tester so
                        # stress protocol remains opt-in and role-local.
                        generator_execute_kwargs["evaluation_profile"] = str(
                            evaluation_profile or "standard"
                        )
                    candidate = handler.execute(
                        run_id=run_id,
                        task_id=task_id,
                        normalized_spec=spec,
                        artifact_root=role_artifact_root,
                        context=context_text,
                        attempt_index=current_attempt_index,
                        max_retries=self._max_role_retries,
                        spec_version=spec_version,
                        prompt=attempt_prompt,
                        context_keys=context_keys,
                        round_index=round_index,
                        incoming_handoff=handoff,
                        **generator_execute_kwargs,
                    )
                    candidate_metadata = (
                        dict(candidate.metadata)
                        if isinstance(candidate.metadata, Mapping)
                        else {}
                    )
                    if retry_findings:
                        prior_findings = candidate_metadata.get("findings")
                        merged_findings = (
                            [*prior_findings]
                            if isinstance(prior_findings, list)
                            else []
                        )
                        merged_findings.extend(retry_findings)
                        candidate_metadata = {
                            **candidate_metadata,
                            "findings": merged_findings,
                        }
                    candidate.metadata = candidate_metadata
                    attempt_metadata = candidate_metadata
                    actual_outputs = set(candidate.contract_outputs)
                    missing = sorted(required - actual_outputs)
                    if missing:
                        violation = ContractViolation(
                            f"role={role.value} missing contract outputs: {missing}"
                        )
                        prior_findings = candidate_metadata.get("findings")
                        findings_payload = (
                            [*prior_findings]
                            if isinstance(prior_findings, list)
                            else []
                        )
                        findings_payload.append(
                            exception_to_finding(
                                violation,
                                run_id=run_id,
                                evidence_refs=[f"roles/{role_name}/trace.json"],
                                source=role_name,
                            )
                        )
                        attempt_metadata = {
                            **candidate_metadata,
                            "findings": findings_payload,
                        }
                        raise violation
                    output = candidate
                    role_log = bounded_log(candidate.log or "")
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exception = exc
                    failure_artifact_refs = (
                        tuple(f"roles/{path}" for path in exc.artifacts)
                        if isinstance(exc, LLMCallFailure)
                        else ()
                    )
                    if isinstance(exc, LLMCallFailure) and exc.retry_metadata:
                        attempt_metadata = {
                            **attempt_metadata,
                            **exc.retry_metadata,
                        }
                    retry_finding = exception_to_finding(
                        exc,
                        run_id=run_id,
                        evidence_refs=(
                            [*failure_artifact_refs]
                            if failure_artifact_refs
                            else [f"roles/{role_name}/trace.json"]
                        ),
                        source=role_name,
                    )
                    retry_finding.attempt_index = current_attempt_index
                    retry_finding.timestamp = _utc_now()
                    retry_findings.append(retry_finding)
                    role_log = bounded_log(f"attempt {attempt_count} failed: {exc}")
                    logs.append(f"{role.value}: {role_log}")
                    if current_attempt_index >= self._max_role_retries:
                        execution_status = "failed"
                        if (
                            isinstance(exc, ContractViolation)
                            and self._halt_on_contract_violation
                        ):
                            end_perf = time.perf_counter()
                            ended_at = _utc_now()
                            duration_ms = (end_perf - start_perf) * 1000
                            output_chars = len(role_log)
                            estimated_tokens_output = _estimate_tokens(
                                output_chars,
                                chars_per_token=self._token_estimate_chars_per_token,
                            )
                            trace_path = write_json_artifact(
                                role_artifact_root,
                                f"{role_name}/trace.json",
                                {
                                    "role": role_name,
                                    "attempt_index": attempt_index,
                                    "status": execution_status,
                                    "started_at": started_at.isoformat(),
                                    "ended_at": ended_at.isoformat(),
                                    "duration_ms": duration_ms,
                                    "prompt_manifest_path": prompt_manifest_path,
                                    "context_manifest_path": context_manifest_path,
                                    "prompt_chars": prompt_chars,
                                    "context_chars": context_chars,
                                    "output_chars": output_chars,
                                    "estimated_tokens_prompt": estimated_tokens_prompt,
                                    "estimated_tokens_output": estimated_tokens_output,
                                    "stdout_excerpt": "",
                                    "stderr_excerpt": bounded_log(
                                        str(exc),
                                        max_chars=self._trace_capture_max_chars,
                                    ),
                                    **_extract_llm_metrics(attempt_metadata),
                                },
                            )
                            trace_ref = f"roles/{trace_path}"
                            role_execution.append(
                                RoleExecutionResult(
                                    role=role_name,
                                    summary=f"role failed with contract violation: {exc}",
                                    status=execution_status,
                                    attempt_index=attempt_index,
                                    attempt_count=attempt_count,
                                    started_at=started_at,
                                    ended_at=ended_at,
                                    duration_ms=duration_ms,
                                    log=role_log,
                                    handoff_to=None,
                                    artifacts=(
                                        *role_context_artifact_refs,
                                        *canonical_context_artifact_refs,
                                        *failure_artifact_refs,
                                        trace_ref,
                                    ),
                                    contract_outputs=tuple(sorted(required)),
                                    metadata={
                                        **attempt_metadata,
                                        "prompt_chars": prompt_chars,
                                        "context_chars": context_chars,
                                        "output_chars": output_chars,
                                        "estimated_tokens_prompt": estimated_tokens_prompt,
                                        "estimated_tokens_output": estimated_tokens_output,
                                        **_extract_llm_metrics(attempt_metadata),
                                    },
                                )
                            )
                            produced_artifacts.extend(
                                (
                                    *role_context_artifact_refs,
                                    *canonical_context_artifact_refs,
                                    *failure_artifact_refs,
                                    trace_ref,
                                )
                            )
                            return DryRunResult(
                                steps=_to_dry_run_steps(role_execution),
                                produced_artifacts=produced_artifacts,
                                log_lines=logs,
                                halted=True,
                                halt_reason=_halt_reason_for_exception(exc),
                            )
                        break
                    if self._retry_backoff_ms > 0:
                        time.sleep(self._retry_backoff_ms / 1000)

            end_perf = time.perf_counter()
            ended_at = _utc_now()
            duration_ms = (end_perf - start_perf) * 1000

            if output is None:
                output_chars = len(role_log)
                estimated_tokens_output = _estimate_tokens(
                    output_chars,
                    chars_per_token=self._token_estimate_chars_per_token,
                )
                prior_findings = attempt_metadata.get("findings")
                findings_payload = (
                    [*prior_findings] if isinstance(prior_findings, list) else []
                )
                findings_payload.extend(retry_findings)
                failure_exc = (
                    last_exception
                    if last_exception is not None
                    else GenerationFailure(
                        f"role={role_name} failed after {attempt_count} attempts"
                    )
                )
                findings_payload.append(
                    exception_to_finding(
                        failure_exc,
                        run_id=run_id,
                        evidence_refs=[f"roles/{role_name}/trace.json"],
                        source=role_name,
                    )
                )
                trace_path = write_json_artifact(
                    role_artifact_root,
                    f"{role_name}/trace.json",
                    {
                        "role": role_name,
                        "attempt_index": attempt_index,
                        "status": execution_status,
                        "started_at": started_at.isoformat(),
                        "ended_at": ended_at.isoformat(),
                        "duration_ms": duration_ms,
                        "prompt_manifest_path": prompt_manifest_path,
                        "context_manifest_path": context_manifest_path,
                        "prompt_chars": prompt_chars,
                        "context_chars": context_chars,
                        "output_chars": output_chars,
                        "estimated_tokens_prompt": estimated_tokens_prompt,
                        "estimated_tokens_output": estimated_tokens_output,
                        "stdout_excerpt": "",
                        "stderr_excerpt": bounded_log(
                            role_log,
                            max_chars=self._trace_capture_max_chars,
                        ),
                        **_extract_llm_metrics(attempt_metadata),
                    },
                )
                trace_ref = f"roles/{trace_path}"
                role_execution.append(
                    RoleExecutionResult(
                        role=role_name,
                        summary=f"role failed after {attempt_count} attempts",
                        status=execution_status,
                        attempt_index=attempt_index,
                        attempt_count=attempt_count,
                        started_at=started_at,
                        ended_at=ended_at,
                        duration_ms=duration_ms,
                        log=role_log,
                        handoff_to=None,
                        artifacts=(
                            *role_context_artifact_refs,
                            *canonical_context_artifact_refs,
                            *failure_artifact_refs,
                            trace_ref,
                        ),
                        contract_outputs=tuple(sorted(required)),
                        metadata={
                            **attempt_metadata,
                            "findings": findings_payload,
                            "prompt_chars": prompt_chars,
                            "context_chars": context_chars,
                            "output_chars": output_chars,
                            "estimated_tokens_prompt": estimated_tokens_prompt,
                            "estimated_tokens_output": estimated_tokens_output,
                            **_extract_llm_metrics(attempt_metadata),
                        },
                    )
                )
                produced_artifacts.extend(
                    (
                        *role_context_artifact_refs,
                        *canonical_context_artifact_refs,
                        *failure_artifact_refs,
                        trace_ref,
                    )
                )
                return DryRunResult(
                    steps=_to_dry_run_steps(role_execution),
                    produced_artifacts=produced_artifacts,
                    log_lines=logs,
                    halted=True,
                    halt_reason=(
                        "role_execution_failed"
                        if last_exception is None
                        else _halt_reason_for_exception(last_exception)
                    ),
                )

            next_role_index = role_order.index(role) + 1
            handoff_to = (
                role_order[next_role_index].value
                if next_role_index < len(role_order)
                else None
            )
            role_artifact_refs = tuple(
                f"roles/{artifact_path}" for artifact_path in output.artifacts
            )
            output_chars = (
                len(output.summary)
                + len(output.log or "")
                + sum(len(note) for note in output.notes)
                + sum(len(path) for path in output.artifacts)
            )
            output_metadata = (
                dict(output.metadata) if isinstance(output.metadata, Mapping) else {}
            )
            llm_metrics = _extract_llm_metrics(output_metadata)
            prompt_tokens_from_llm = int(llm_metrics["llm_prompt_tokens"])
            completion_tokens_from_llm = int(llm_metrics["llm_completion_tokens"])
            if prompt_tokens_from_llm > 0:
                estimated_tokens_prompt = prompt_tokens_from_llm
            estimated_tokens_output = (
                completion_tokens_from_llm
                if completion_tokens_from_llm > 0
                else _estimate_tokens(
                    output_chars,
                    chars_per_token=self._token_estimate_chars_per_token,
                )
            )
            trace_path = write_json_artifact(
                role_artifact_root,
                f"{role_name}/trace.json",
                {
                    "role": role_name,
                    "attempt_index": attempt_index,
                    "status": output.status,
                    "started_at": started_at.isoformat(),
                    "ended_at": ended_at.isoformat(),
                    "duration_ms": duration_ms,
                    "prompt_manifest_path": prompt_manifest_path,
                    "context_manifest_path": context_manifest_path,
                    "prompt_chars": prompt_chars,
                    "context_chars": context_chars,
                    "output_chars": output_chars,
                    "estimated_tokens_prompt": estimated_tokens_prompt,
                    "estimated_tokens_output": estimated_tokens_output,
                    **llm_metrics,
                    "stdout_excerpt": _capture_excerpt(
                        output_metadata,
                        ("stdout_excerpt", "stdout"),
                        max_chars=self._trace_capture_max_chars,
                    ),
                    "stderr_excerpt": _capture_excerpt(
                        output_metadata,
                        ("stderr_excerpt", "stderr"),
                        max_chars=self._trace_capture_max_chars,
                    ),
                },
            )
            trace_ref = f"roles/{trace_path}"
            artifact_refs = (*context_artifact_refs, trace_ref, *role_artifact_refs)
            record = RoleExecutionResult(
                role=role_name,
                summary=output.summary,
                status=output.status,
                attempt_index=attempt_index,
                attempt_count=attempt_count,
                started_at=started_at,
                ended_at=ended_at,
                duration_ms=duration_ms,
                log=role_log,
                handoff_to=handoff_to,
                artifacts=artifact_refs,
                contract_outputs=output.contract_outputs,
                notes=output.notes,
                metadata={
                    **output_metadata,
                    "prompt_chars": prompt_chars,
                    "context_chars": context_chars,
                    "output_chars": output_chars,
                    "estimated_tokens_prompt": estimated_tokens_prompt,
                    "estimated_tokens_output": estimated_tokens_output,
                    **llm_metrics,
                },
            )
            role_execution.append(record)
            produced_artifacts.extend(artifact_refs)
            trace_line = (
                f"{role.value}: completed in {duration_ms:.2f}ms "
                f"(attempts={attempt_count})"
            )
            if self._enable_trace_logging:
                logs.append(trace_line)
            if handoff_to:
                handoff = HandoffPayload(
                    source_role=role.value,
                    target_role=handoff_to,
                    summary=output.summary,
                    artifacts=artifact_refs,
                )
            round_index += 1

        return DryRunResult(
            steps=_to_dry_run_steps(role_execution),
            produced_artifacts=produced_artifacts,
            log_lines=logs,
            halted=False,
            halt_reason=None,
        )

    def run_dry_cycle(self, task_id: str, spec: Mapping[str, Any]) -> DryRunResult:
        fallback_root = Path("artifacts/spec2vision/dry-runs") / task_id
        fallback_root.mkdir(parents=True, exist_ok=True)
        return self.run_execution(
            run_id=f"dry-{task_id}",
            task_id=task_id,
            spec=spec,
            artifact_root=fallback_root,
            run_history=[],
            failure_patterns=[],
        )

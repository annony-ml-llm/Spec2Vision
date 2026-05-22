from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spec2vision_agent_kit.handoff import HandoffPayload
from spec2vision_agent_runtime.llm import (
    LLMClient,
    LLMClientError,
    LLMResponse,
    aggregate_llm_retry_summary_from_responses,
)
from spec2vision_agent_runtime.roles.base import (
    LLMCallFailure,
    LLMMissingRequiredArtifacts,
    LLMOutputSchemaInvalid,
    RoleResult,
    bounded_log,
    exception_to_finding,
    llm_call_failure_from_client_error,
    write_json_artifact,
    write_llm_transcript_artifact,
    write_text_artifact,
)
from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _collect_artifact_evidence(artifact_root: Path) -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []
    for path in sorted(artifact_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(artifact_root).as_posix()
        if rel.startswith("critic/"):
            continue
        evidence.append({"type": "artifact", "path": rel})
    return evidence


def _extract_run_signals(
    normalized_spec: Mapping[str, Any],
    incoming_handoff: HandoffPayload | None,
) -> dict[str, Any]:
    run_view = _as_mapping(normalized_spec.get("run"))
    status = str(
        normalized_spec.get("status", run_view.get("status", "unknown"))
    ).lower()
    error_message = normalized_spec.get("error_message", run_view.get("error_message"))
    findings_raw = normalized_spec.get("findings", run_view.get("findings", []))
    findings = _as_list(findings_raw)
    failed_from_findings = False
    for item in findings:
        if isinstance(item, Mapping):
            severity = str(item.get("severity", "")).lower()
            if severity in {"error", "critical"}:
                failed_from_findings = True
                break
    failed_from_handoff = (
        incoming_handoff is not None and "fail" in incoming_handoff.summary.lower()
    )
    failed = (
        status == "failed"
        or bool(error_message)
        or failed_from_findings
        or failed_from_handoff
    )
    return {
        "failed": failed,
        "status": status,
        "error_message": None if error_message is None else str(error_message),
        "findings": findings,
    }


def _build_messages(
    *,
    prompt: str,
    task_id: str,
    failed: bool,
    signals: Mapping[str, Any],
    evidence: list[dict[str, str]],
) -> list[dict[str, str]]:
    mode = "failure" if failed else "success"
    system = (
        "You are the Spec2Vision critic role.\n"
        "Return strict JSON only.\n"
        "Schema:\n"
        "{\n"
        '  "analysis_md": "markdown narrative",\n'
        '  "remediation_plan": {\n'
        '    "mode": "failure|success",\n'
        '    "actions": [{"action_id":"A-001","target_file":"...","change_type":"...","rationale":"..."}]\n'
        "  },\n"
        '  "evidence_index": {"evidence": [{"type":"artifact","path":"..."}], "highlights": ["..."]}\n'
        "}\n"
        "Do not include markdown code fences."
    )
    user = (
        f"{prompt}\n\n"
        f"task_id: {task_id}\n"
        f"analysis_mode: {mode}\n"
        f"run_signals: {signals}\n"
        f"evidence: {evidence[:100]}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _build_json_repair_messages(
    *,
    malformed_response: str,
    parse_error: str,
) -> list[dict[str, str]]:
    system = (
        "You are repairing malformed JSON for the Spec2Vision critic role.\n"
        "Return VALID JSON only.\n"
        "No markdown.\n"
        "No explanation.\n"
        "Schema:\n"
        "{\n"
        '  "analysis_md": "markdown narrative",\n'
        '  "remediation_plan": {\n'
        '    "mode": "failure|success",\n'
        '    "actions": [{"action_id":"A-001","target_file":"...","change_type":"...","rationale":"..."}]\n'
        "  },\n"
        '  "evidence_index": {"evidence": [{"type":"artifact","path":"..."}], "highlights": ["..."]}\n'
        "}\n"
        "If remediation_plan.mode is failure, actions must be non-empty.\n"
        "If remediation_plan.mode is success, actions may be empty."
    )
    user = (
        "The previous critic output failed validation.\n"
        f"Validation error:\n{parse_error}\n\n"
        "Malformed response:\n"
        f"{malformed_response}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _strip_outer_markdown_fence(payload_text: str) -> tuple[str, bool]:
    stripped = payload_text.strip()
    if not stripped.startswith("```"):
        return stripped, False
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped, False
    opening = lines[0].strip().lower()
    closing = lines[-1].strip()
    if not opening.startswith("```"):
        return stripped, False
    if closing != "```":
        return stripped, False
    # AI-ANCHOR: runtime-critic-json-fence-strip: only remove outer markdown fence wrapper so inner remediation content remains unchanged.
    inner = "\n".join(lines[1:-1])
    return inner, True


def _json_parse_error_text(exc: json.JSONDecodeError) -> str:
    return f"{exc.msg} (line {exc.lineno}, col {exc.colno})"


def _validate_payload(payload_text: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    json_text, _ = _strip_outer_markdown_fence(payload_text)
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise LLMOutputSchemaInvalid(
            "critic llm output schema invalid: unable to parse JSON payload "
            f"({_json_parse_error_text(exc)})"
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMOutputSchemaInvalid(
            "critic llm output schema invalid: expected JSON object payload"
        )

    analysis_md = parsed.get("analysis_md")
    remediation = _as_mapping(parsed.get("remediation_plan"))
    evidence_index = _as_mapping(parsed.get("evidence_index"))
    if not isinstance(analysis_md, str) or not analysis_md.strip():
        raise LLMOutputSchemaInvalid(
            "critic llm output schema invalid: analysis_md is required"
        )
    mode = str(remediation.get("mode", "")).strip().lower()
    if mode not in {"failure", "success"}:
        raise LLMOutputSchemaInvalid(
            "critic llm output schema invalid: remediation_plan.mode must be failure|success"
        )
    actions = _as_list(remediation.get("actions"))
    if mode == "failure" and not actions:
        raise LLMOutputSchemaInvalid(
            "critic llm output schema invalid: remediation_plan.actions is required when mode=failure"
        )
    normalized_actions: list[dict[str, str]] = []
    for action in actions:
        action_map = _as_mapping(action)
        action_id = str(action_map.get("action_id", "")).strip()
        target_file = str(action_map.get("target_file", "")).strip()
        change_type = str(action_map.get("change_type", "")).strip()
        rationale = str(action_map.get("rationale", "")).strip()
        if not all([action_id, target_file, change_type, rationale]):
            raise LLMOutputSchemaInvalid(
                "critic llm output schema invalid: each action requires action_id,target_file,change_type,rationale"
            )
        normalized_actions.append(
            {
                "action_id": action_id,
                "target_file": target_file,
                "change_type": change_type,
                "rationale": rationale,
            }
        )
    normalized_evidence = _as_list(evidence_index.get("evidence"))
    if not normalized_evidence:
        raise LLMOutputSchemaInvalid(
            "critic llm output schema invalid: evidence_index.evidence is required"
        )
    normalized_highlights = [
        str(item) for item in _as_list(evidence_index.get("highlights"))
    ]
    return (
        analysis_md.strip(),
        {"mode": mode, "actions": normalized_actions},
        {"evidence": normalized_evidence, "highlights": normalized_highlights},
    )


# AI-ANCHOR: runtime-role: critic performs llm-based failure analysis and structured remediation planning.
class CriticRole:
    def __init__(self, *, llm_client: LLMClient | None = None) -> None:
        self._llm: LLMClient = llm_client or LLMClient()

    def _call_llm(
        self,
        *,
        run_id: str,
        task_id: str,
        prompt: str,
        attempt_index: int,
        failed: bool,
        signals: Mapping[str, Any],
        evidence: list[dict[str, str]],
        artifact_root: Path,
        call_index: int = 1,
        messages_override: list[dict[str, str]] | None = None,
    ) -> tuple[LLMResponse, str]:
        try:
            response = self._llm.complete(
                messages=(
                    messages_override
                    if messages_override is not None
                    else _build_messages(
                        prompt=prompt,
                        task_id=task_id,
                        failed=failed,
                        signals=signals,
                        evidence=evidence,
                    )
                ),
                metadata={
                    "role": "critic",
                    "run_id": run_id,
                    "task_id": task_id,
                    "attempt_index": attempt_index,
                    "call_index": call_index,
                    "response_format": {"type": "json_object"},
                },
            )
        except LLMClientError as exc:
            raise llm_call_failure_from_client_error(
                role="critic",
                artifact_root=artifact_root,
                attempt_index=attempt_index,
                call_index=call_index,
                exc=exc,
            ) from exc
        transcript_path = write_llm_transcript_artifact(
            artifact_root,
            role="critic",
            attempt_index=attempt_index,
            call_index=call_index,
            call_record=response.call_record,
        )
        return response, transcript_path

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
    ) -> RoleResult:
        del context, max_retries, spec_version, context_keys
        signals = _extract_run_signals(normalized_spec, incoming_handoff)
        failed = bool(signals["failed"])
        evidence = _collect_artifact_evidence(artifact_root)

        llm_response, transcript_path = self._call_llm(
            run_id=run_id,
            task_id=task_id,
            prompt=prompt,
            attempt_index=attempt_index,
            failed=failed,
            signals=signals,
            evidence=evidence,
            artifact_root=artifact_root,
        )
        llm_calls: list[LLMResponse] = [llm_response]
        llm_transcripts = [transcript_path]
        initial_response_had_fences = _strip_outer_markdown_fence(llm_response.text)[1]
        initial_parse_error = ""
        json_repair_attempted = False
        json_repair_succeeded = False

        try:
            analysis_md, remediation_payload, evidence_payload = _validate_payload(
                llm_response.text
            )
        except LLMOutputSchemaInvalid as exc:
            initial_parse_error = str(exc)
            # AI-ANCHOR: runtime-critic-json-repair: perform exactly one structured retry for malformed critic JSON without introducing phase-3 evaluator logic.
            json_repair_attempted = True
            repair_messages = _build_json_repair_messages(
                malformed_response=llm_response.text,
                parse_error=initial_parse_error,
            )
            try:
                repair_response, repair_transcript = self._call_llm(
                    run_id=run_id,
                    task_id=task_id,
                    prompt=prompt,
                    attempt_index=attempt_index,
                    failed=failed,
                    signals=signals,
                    evidence=evidence,
                    artifact_root=artifact_root,
                    call_index=2,
                    messages_override=repair_messages,
                )
                llm_calls.append(repair_response)
                llm_transcripts.append(repair_transcript)
            except LLMCallFailure as repair_exc:
                usage = self._aggregate_llm_usage(llm_calls)
                finding = exception_to_finding(
                    repair_exc,
                    run_id=run_id,
                    evidence_refs=["roles/critic/llm_calls"],
                    source="critic",
                )
                return RoleResult(
                    role="critic",
                    summary=f"Critic JSON repair call failed for {task_id}.",
                    status="failed",
                    attempt_index=attempt_index,
                    attempt_count=attempt_index + 1,
                    started_at=None,
                    ended_at=None,
                    duration_ms=0.0,
                    log=bounded_log(str(repair_exc), max_chars=2000),
                    handoff_to=None,
                    artifacts=tuple(llm_transcripts),
                    contract_outputs=("critique_report",),
                    notes=("critic JSON repair retry failed",),
                    metadata={
                        "findings": [finding],
                        "json_repair_attempted": True,
                        "json_repair_succeeded": False,
                        "initial_parse_error": initial_parse_error,
                        "initial_response_had_fences": initial_response_had_fences,
                        **usage,
                        "llm_transcripts": llm_transcripts,
                    },
                )
            try:
                analysis_md, remediation_payload, evidence_payload = _validate_payload(
                    repair_response.text
                )
                json_repair_succeeded = True
            except LLMOutputSchemaInvalid as repair_parse_exc:
                usage = self._aggregate_llm_usage(llm_calls)
                finding = exception_to_finding(
                    repair_parse_exc,
                    run_id=run_id,
                    evidence_refs=["roles/critic/llm_calls"],
                    source="critic",
                )
                return RoleResult(
                    role="critic",
                    summary=f"Critic output JSON remained invalid for {task_id}.",
                    status="failed",
                    attempt_index=attempt_index,
                    attempt_count=attempt_index + 1,
                    started_at=None,
                    ended_at=None,
                    duration_ms=0.0,
                    log=bounded_log(str(repair_parse_exc), max_chars=2000),
                    handoff_to=None,
                    artifacts=tuple(llm_transcripts),
                    contract_outputs=("critique_report",),
                    notes=("critic JSON parse failed after one repair retry",),
                    metadata={
                        "findings": [finding],
                        "json_repair_attempted": True,
                        "json_repair_succeeded": False,
                        "initial_parse_error": initial_parse_error,
                        "initial_response_had_fences": initial_response_had_fences,
                        **usage,
                        "llm_transcripts": llm_transcripts,
                    },
                )

        usage = self._aggregate_llm_usage(llm_calls)
        remediation_payload = {
            "task_id": task_id,
            "run_id": run_id,
            "round_index": round_index,
            **remediation_payload,
        }
        evidence_payload = {
            "task_id": task_id,
            "run_id": run_id,
            "status": signals["status"],
            **evidence_payload,
        }

        analysis_path = write_text_artifact(
            artifact_root,
            "critic/failure_analysis.md",
            analysis_md,
        )
        remediation_path = write_json_artifact(
            artifact_root,
            "critic/remediation_plan.json",
            remediation_payload,
        )
        evidence_path = write_json_artifact(
            artifact_root,
            "critic/evidence_index.json",
            evidence_payload,
        )
        generated_paths = [analysis_path, remediation_path, evidence_path]
        missing = [
            relative
            for relative in generated_paths
            if not (artifact_root / relative).exists()
        ]
        if missing:
            raise LLMMissingRequiredArtifacts(
                f"critic llm output missing required artifacts: {missing}"
            )
        summary = (
            f"Produced failure-focused analysis and patch plan for {task_id}."
            if failed
            else f"Produced risk review and improvement plan for {task_id}."
        )
        return RoleResult(
            role="critic",
            summary=summary,
            status="success",
            attempt_index=attempt_index,
            attempt_count=attempt_index + 1,
            started_at=None,
            ended_at=None,
            duration_ms=0.0,
            log="critic role wrote llm-driven failure analysis, remediation plan, and evidence index",
            handoff_to=None,
            artifacts=(
                *tuple(llm_transcripts),
                analysis_path,
                remediation_path,
                evidence_path,
            ),
            contract_outputs=("critique_report",),
            notes=("failure analysis completed with structured remediation plan",),
            metadata={
                "findings": [
                    Finding(
                        run_id=run_id,
                        severity=(
                            FindingSeverity.WARNING if failed else FindingSeverity.INFO
                        ),
                        category=(
                            "CRITIC_FAILURE_REVIEW"
                            if failed
                            else "CRITIC_SUCCESS_REVIEW"
                        ),
                        message=summary,
                        evidence_refs=[
                            "critic/failure_analysis.md",
                            "critic/remediation_plan.json",
                            "critic/evidence_index.json",
                        ],
                        remediation_hint=(
                            "Apply remediation actions in priority order."
                            if failed
                            else "Implement suggested improvements iteratively."
                        ),
                        source="critic",
                    )
                ],
                "json_repair_attempted": json_repair_attempted,
                "json_repair_succeeded": json_repair_succeeded,
                "initial_parse_error": initial_parse_error,
                "initial_response_had_fences": initial_response_had_fences,
                **usage,
                "llm_transcripts": llm_transcripts,
            },
        )

    def _aggregate_llm_usage(self, responses: list[LLMResponse]) -> dict[str, Any]:
        if not responses:
            return {
                "llm_call_count": 0,
                "llm_latency_ms": 0.0,
                "llm_prompt_tokens": 0,
                "llm_completion_tokens": 0,
                "llm_total_tokens": 0,
                "llm_tokens_estimated": False,
                **aggregate_llm_retry_summary_from_responses(()),
            }
        return {
            "llm_call_count": len(responses),
            "llm_latency_ms": float(sum(item.latency_ms for item in responses)),
            "llm_prompt_tokens": int(
                sum(item.usage.prompt_tokens for item in responses)
            ),
            "llm_completion_tokens": int(
                sum(item.usage.completion_tokens for item in responses)
            ),
            "llm_total_tokens": int(sum(item.usage.total_tokens for item in responses)),
            "llm_tokens_estimated": bool(
                all(item.usage.estimated for item in responses)
            ),
            **aggregate_llm_retry_summary_from_responses(responses),
        }

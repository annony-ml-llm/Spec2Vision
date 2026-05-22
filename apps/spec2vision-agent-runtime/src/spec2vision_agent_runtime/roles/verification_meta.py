from __future__ import annotations

from datetime import UTC, datetime
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spec2vision_agent_kit.handoff import HandoffPayload
from spec2vision_agent_runtime.llm import (
    LLMClient,
    LLMClientError,
    llm_retry_summary_from_call_record,
)
from spec2vision_agent_runtime.roles.base import (
    LLMCallFailure,
    LLMOutputSchemaInvalid,
    RoleResult,
    bounded_log,
    llm_call_failure_from_client_error,
    parse_json_object,
    write_json_artifact,
    write_llm_transcript_artifact,
    write_text_artifact,
)
from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _extract_findings_from_payload(
    normalized_spec: Mapping[str, Any],
) -> list[dict[str, Any]]:
    candidates = [
        normalized_spec.get("verifier_findings"),
        normalized_spec.get("contract_findings"),
        normalized_spec.get("findings"),
        _as_mapping(normalized_spec.get("run")).get("findings"),
    ]
    merged: list[dict[str, Any]] = []
    for group in candidates:
        for item in _as_list(group):
            if isinstance(item, Mapping):
                merged.append(dict(item))
                continue
            if hasattr(item, "model_dump"):
                try:
                    payload = item.model_dump(
                        mode="json",
                        by_alias=True,
                        round_trip=True,
                        exclude_computed_fields=True,
                    )
                    if isinstance(payload, Mapping):
                        merged.append(dict(payload))
                        continue
                except Exception:  # noqa: BLE001
                    pass
            if hasattr(item, "as_dict"):
                try:
                    payload = item.as_dict()
                    if isinstance(payload, Mapping):
                        merged.append(dict(payload))
                        continue
                except Exception:  # noqa: BLE001
                    pass
            merged.append(
                {"message": str(item), "severity": "info", "source": "unknown"}
            )
    return merged


def _build_messages(
    prompt: str, findings: list[dict[str, Any]]
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the Spec2Vision verification_meta role.\n"
                "Explain rule triggers as advisory guidance only.\n"
                "Return strict JSON only with schema:\n"
                "{\n"
                '  "rules_fired": [{"rule_id":"R-001","category":"...","severity":"info|warning|error","message":"...","evidence_refs":["..."],"source":"..."}],\n'
                '  "explanations_md": "markdown advisory explanation"\n'
                "}\n"
                "Do not include markdown code fences."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{prompt}\n\n"
                f"Findings input: {findings}\n"
                "Reminder: output is advisory and must not propose blocking gates."
            ),
        },
    ]


def _fallback_rule_entries(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for index, finding in enumerate(findings):
        evidence = finding.get("evidence_refs", finding.get("path", []))
        if isinstance(evidence, str):
            evidence_refs = [evidence]
        elif isinstance(evidence, list):
            evidence_refs = [str(item) for item in evidence]
        else:
            evidence_refs = []
        severity = str(finding.get("severity", "info")).lower()
        category = str(finding.get("category", finding.get("code", "UNSPECIFIED_RULE")))
        message = str(finding.get("message", "no message provided"))
        entries.append(
            {
                "rule_id": f"R-{index + 1:03d}",
                "category": category,
                "severity": severity,
                "message": message,
                "evidence_refs": evidence_refs,
                "source": str(finding.get("source", "verification_meta")),
            }
        )
    return entries


def _fallback_explanations_markdown(task_id: str, entries: list[dict[str, Any]]) -> str:
    lines = [
        "# Verification Meta Explanations",
        "",
        f"Task: {task_id}",
        f"Rule events: {len(entries)}",
        "",
        "This report is documentation-only and does not block execution.",
        "",
    ]
    if not entries:
        lines.extend(["No rules fired from provided findings.", ""])
        return "\n".join(lines)
    lines.append("## Rule Trace Summary")
    for entry in entries:
        lines.append(
            f"- [{entry['severity'].upper()}] {entry['category']}: {entry['message']}"
        )
        if entry["evidence_refs"]:
            lines.append(f"  - evidence: {', '.join(entry['evidence_refs'])}")
    lines.append("")
    return "\n".join(lines)


def _validate_llm_payload(payload_text: str) -> tuple[list[dict[str, Any]], str]:
    try:
        parsed = parse_json_object(payload_text)
    except Exception as exc:  # noqa: BLE001
        raise LLMOutputSchemaInvalid(
            f"verification_meta llm output schema invalid: unable to parse JSON payload ({exc})"
        ) from exc
    rules_fired = _as_list(parsed.get("rules_fired"))
    explanations_md = parsed.get("explanations_md")
    if not isinstance(explanations_md, str) or not explanations_md.strip():
        raise LLMOutputSchemaInvalid(
            "verification_meta llm output schema invalid: explanations_md is required"
        )
    normalized_rules: list[dict[str, Any]] = []
    for index, rule in enumerate(rules_fired):
        mapping = _as_mapping(rule)
        rule_id = str(mapping.get("rule_id", f"R-{index + 1:03d}")).strip()
        category = str(mapping.get("category", "UNSPECIFIED_RULE")).strip()
        severity = str(mapping.get("severity", "info")).strip().lower()
        message = str(mapping.get("message", "no message provided")).strip()
        source = str(mapping.get("source", "verification_meta")).strip()
        evidence = mapping.get("evidence_refs", [])
        evidence_refs = (
            [str(evidence)]
            if isinstance(evidence, str)
            else [str(item) for item in _as_list(evidence)]
        )
        if not rule_id or not category or not message:
            raise LLMOutputSchemaInvalid(
                "verification_meta llm output schema invalid: each rules_fired entry requires rule_id/category/message"
            )
        normalized_rules.append(
            {
                "rule_id": rule_id,
                "category": category,
                "severity": severity if severity else "info",
                "message": message,
                "evidence_refs": evidence_refs,
                "source": source if source else "verification_meta",
            }
        )
    return normalized_rules, explanations_md.strip()


# AI-ANCHOR: runtime-role: verification meta is llm-driven but advisory/non-blocking with deterministic fallback.
class VerificationMetaRole:
    def __init__(self, *, llm_client: LLMClient | None = None) -> None:
        self._llm: LLMClient = llm_client or LLMClient()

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
        del max_retries, spec_version, context_keys, round_index, incoming_handoff
        findings = _extract_findings_from_payload(normalized_spec)
        llm_artifacts: list[str] = []
        llm_metrics = {
            "llm_call_count": 0,
            "llm_latency_ms": 0.0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_total_tokens": 0,
            "llm_tokens_estimated": False,
            **llm_retry_summary_from_call_record({}),
        }
        role_findings: list[Finding] = []

        try:
            llm_response = self._llm.complete(
                messages=_build_messages(prompt, findings),
                metadata={
                    "role": "verification_meta",
                    "run_id": run_id,
                    "task_id": task_id,
                    "attempt_index": attempt_index,
                    "response_format": {"type": "json_object"},
                },
            )
            transcript_path = write_llm_transcript_artifact(
                artifact_root,
                role="verification_meta",
                attempt_index=attempt_index,
                call_index=1,
                call_record=llm_response.call_record,
            )
            llm_artifacts.append(transcript_path)
            llm_metrics = {
                "llm_call_count": 1,
                "llm_latency_ms": llm_response.latency_ms,
                "llm_prompt_tokens": llm_response.usage.prompt_tokens,
                "llm_completion_tokens": llm_response.usage.completion_tokens,
                "llm_total_tokens": llm_response.usage.total_tokens,
                "llm_tokens_estimated": llm_response.usage.estimated,
                **llm_retry_summary_from_call_record(llm_response.call_record),
            }
            rule_entries, explanations_md = _validate_llm_payload(llm_response.text)
        except (LLMClientError, LLMOutputSchemaInvalid) as exc:
            wrapped = (
                llm_call_failure_from_client_error(
                    role="verification_meta",
                    artifact_root=artifact_root,
                    attempt_index=attempt_index,
                    call_index=1,
                    exc=exc,
                )
                if isinstance(exc, LLMClientError)
                else exc
            )
            if isinstance(exc, LLMClientError):
                llm_metrics = {
                    **llm_metrics,
                    **llm_retry_summary_from_call_record(exc.call_record),
                }
                if getattr(wrapped, "artifacts", ()):
                    llm_artifacts.extend(list(wrapped.artifacts))
            rule_entries = _fallback_rule_entries(findings)
            explanations_md = (
                "# Verification Meta Explanations\n\n"
                "Fell back to deterministic advisory explanation because LLM output was unavailable.\n\n"
                f"Error: {bounded_log(str(wrapped), max_chars=2000)}\n\n"
                f"Context excerpt:\n{bounded_log(context, max_chars=1200)}\n"
            )
            role_findings.append(
                Finding(
                    run_id=run_id,
                    severity=FindingSeverity.WARNING,
                    category=(
                        "LLM_CALL_FAILED"
                        if isinstance(wrapped, LLMCallFailure)
                        else "LLM_OUTPUT_SCHEMA_INVALID"
                    ),
                    message=str(wrapped),
                    evidence_refs=["verification_meta/rule_trace.json"],
                    remediation_hint=(
                        "Retry with a configured LLM provider and strict schema output."
                    ),
                    source="verification_meta",
                )
            )

        rule_trace_path = write_json_artifact(
            artifact_root,
            "verification_meta/rule_trace.json",
            {
                "task_id": task_id,
                "generated_at": _utc_now_iso(),
                "advisory_only": True,
                "rules_fired": rule_entries,
            },
        )
        explanations_path = write_text_artifact(
            artifact_root,
            "verification_meta/explanations.md",
            explanations_md,
        )
        artifacts = (*llm_artifacts, rule_trace_path, explanations_path)
        return RoleResult(
            role="verification_meta",
            summary=f"Documented verification rule trace for {task_id}.",
            status="success",
            attempt_index=attempt_index,
            attempt_count=attempt_index + 1,
            started_at=None,
            ended_at=None,
            duration_ms=0.0,
            log="verification meta role generated advisory rule trace and explanations",
            handoff_to=None,
            artifacts=artifacts,
            contract_outputs=("verification_report",),
            notes=("documentation-only verification trace emitted",),
            metadata={
                "findings": role_findings,
                "llm_transcripts": llm_artifacts,
                **llm_metrics,
            },
        )

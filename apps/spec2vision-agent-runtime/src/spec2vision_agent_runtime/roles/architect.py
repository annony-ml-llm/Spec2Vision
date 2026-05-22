from __future__ import annotations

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
from spec2vision_agent_runtime.roles.architect_generator_contract import (
    canonical_generator_module_for_id,
    compile_architect_generator_contract,
)
from spec2vision_agent_runtime.roles.base import (
    ContractViolation,
    LLMCallFailure,
    LLMOutputSchemaInvalid,
    LLMMissingRequiredArtifacts,
    RoleResult,
    llm_call_failure_from_client_error,
    parse_json_object,
    write_json_artifact,
    write_llm_transcript_artifact,
    write_text_artifact,
    write_yaml_artifact,
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _require_min_spec_fields(spec: Mapping[str, Any]) -> None:
    task = _as_mapping(spec.get("task"))
    data = _as_mapping(spec.get("data"))
    task_type = str(task.get("type", "")).strip().lower()
    datasets = _as_list(data.get("datasets"))
    if not task_type:
        raise ContractViolation("missing required spec field: task.type")
    if len(datasets) == 0:
        raise ContractViolation("missing required spec field: data.datasets")


def _validate_module_map(payload: Any) -> dict[str, Any]:
    module_map = _as_mapping(payload)
    nodes = _as_list(module_map.get("nodes"))
    edges = _as_list(module_map.get("edges"))
    if not nodes:
        raise LLMOutputSchemaInvalid(
            "architect llm output schema invalid: module_map.nodes is required"
        )
    if not edges:
        raise LLMOutputSchemaInvalid(
            "architect llm output schema invalid: module_map.edges is required"
        )

    normalized_nodes: list[dict[str, str]] = []
    for node in nodes:
        node_map = _as_mapping(node)
        node_id = str(node_map.get("id", "")).strip().lower()
        if not node_id:
            raise LLMOutputSchemaInvalid(
                "architect llm output schema invalid: each module node requires id"
            )
        if canonical_generator_module_for_id(node_id) is None:
            raise LLMOutputSchemaInvalid(
                "architect llm output schema invalid: each module node id must map "
                "to canonical generator families (main/data/pipeline/model/eval/train); "
                f"unmappable id '{node_id}'"
            )
        normalized_nodes.append(
            {
                "id": node_id,
                "kind": str(node_map.get("kind", "module")).strip() or "module",
                "description": str(node_map.get("description", "")).strip(),
            }
        )
    known_nodes = {node["id"] for node in normalized_nodes}

    normalized_edges: list[dict[str, str]] = []
    for edge in edges:
        edge_map = _as_mapping(edge)
        src = str(edge_map.get("from", "")).strip().lower()
        dst = str(edge_map.get("to", "")).strip().lower()
        interface = str(edge_map.get("interface", "")).strip()
        if not src or not dst:
            raise LLMOutputSchemaInvalid(
                "architect llm output schema invalid: module edge requires from/to"
            )
        if src not in known_nodes or dst not in known_nodes:
            raise LLMOutputSchemaInvalid(
                "architect llm output schema invalid: module edge references unknown node"
            )
        normalized_edges.append(
            {
                "from": src,
                "to": dst,
                "interface": interface,
            }
        )
    return {
        "nodes": normalized_nodes,
        "edges": normalized_edges,
    }


def _validate_interfaces_contract(payload: Any) -> dict[str, Any]:
    interfaces = _as_mapping(payload)
    contracts = _as_mapping(interfaces.get("contracts"))
    if not contracts:
        raise LLMOutputSchemaInvalid(
            "architect llm output schema invalid: interfaces_contract.contracts is required"
        )
    normalized: dict[str, dict[str, Any]] = {}
    for module, value in sorted(contracts.items()):
        module_name = str(module).strip().lower()
        module_payload = _as_mapping(value)
        inputs = [str(item) for item in _as_list(module_payload.get("inputs"))]
        outputs = [str(item) for item in _as_list(module_payload.get("outputs"))]
        normalized[module_name] = {
            "inputs": inputs,
            "outputs": outputs,
        }
        assumptions = module_payload.get("assumptions")
        if isinstance(assumptions, Mapping):
            normalized[module_name]["assumptions"] = dict(assumptions)
    return {"contracts": normalized}


def _validate_and_normalize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    architecture_plan = payload.get("architecture_plan_md")
    if not isinstance(architecture_plan, str) or not architecture_plan.strip():
        raise LLMOutputSchemaInvalid(
            "architect llm output schema invalid: architecture_plan_md is required"
        )
    module_map = _validate_module_map(payload.get("module_map"))
    interfaces = _validate_interfaces_contract(payload.get("interfaces_contract"))
    return {
        "architecture_plan_md": architecture_plan.strip(),
        "module_map": module_map,
        "interfaces_contract": interfaces,
    }


def _build_messages(prompt: str) -> list[dict[str, str]]:
    system_instructions = (
        "You are the Spec2Vision architect role.\n"
        "Return a strict JSON object and nothing else.\n"
        "Required schema:\n"
        "{\n"
        '  "architecture_plan_md": "markdown string",\n'
        '  "module_map": {\n'
        '    "nodes": [{"id": "entrypoint", "kind": "module", "description": "..."}],\n'
        '    "edges": [{"from": "entrypoint", "to": "data", "interface": "DatasetConfig"}]\n'
        "  },\n"
        '  "interfaces_contract": {\n'
        '    "contracts": {\n'
        '      "entrypoint": {"inputs": ["..."], "outputs": ["..."]}\n'
        "    }\n"
        "  }\n"
        "}\n"
        "Rules:\n"
        "- Output JSON only: no prose before/after JSON.\n"
        "- Do not wrap JSON in markdown code fences.\n"
        "- Do not omit required keys.\n"
        "- Do not add unexpected top-level keys.\n"
        "- module_map.nodes[].id must be mappable to canonical generator module "
        "families: main, data, pipeline, model, eval, train.\n"
        "- Prefer stable ids that clearly map (for example: entrypoint, data, "
        "pipeline, model, eval, train).\n"
        "- If task-specific names are useful, keep them in description fields, not "
        "as unmappable module ids.\n"
        "- Self-check before returning: valid JSON object, required keys present, "
        "edge nodes reference known node ids."
    )
    return [
        {"role": "system", "content": system_instructions},
        {"role": "user", "content": prompt},
    ]


def _build_json_repair_messages(
    *,
    malformed_response: str,
    parse_error: str,
) -> list[dict[str, str]]:
    system = (
        "You are repairing malformed architect JSON for Spec2Vision.\n"
        "Return VALID JSON only.\n"
        "No markdown.\n"
        "No explanation.\n"
        "Schema:\n"
        "{\n"
        '  "architecture_plan_md": "markdown string",\n'
        '  "module_map": {\n'
        '    "nodes": [{"id": "entrypoint", "kind": "module", "description": "..."}],\n'
        '    "edges": [{"from": "entrypoint", "to": "data", "interface": "DatasetConfig"}]\n'
        "  },\n"
        '  "interfaces_contract": {\n'
        '    "contracts": {\n'
        '      "entrypoint": {"inputs": ["..."], "outputs": ["..."]}\n'
        "    }\n"
        "  }\n"
        "}\n"
        "Rules:\n"
        "- Output JSON object only.\n"
        "- module_map.nodes[].id must be mappable to canonical generator module "
        "families (main/data/pipeline/model/eval/train).\n"
        "- Keep only required keys and valid edge references.\n"
    )
    user = (
        "The previous architect output failed validation.\n"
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
    return "\n".join(lines[1:-1]), True


# AI-ANCHOR: runtime-role: architect uses LLM-generated architecture artifacts with schema validation and retries.
class ArchitectRole:
    def __init__(self, *, llm_client: LLMClient | None = None) -> None:
        self._llm: LLMClient = llm_client or LLMClient()

    def _call_llm(
        self,
        *,
        run_id: str,
        task_id: str,
        prompt: str,
        attempt_index: int,
        artifact_root: Path,
        call_index: int = 1,
        messages_override: list[dict[str, str]] | None = None,
    ) -> tuple[LLMResponse, str]:
        try:
            response = self._llm.complete(
                messages=(
                    messages_override
                    if messages_override is not None
                    else _build_messages(prompt)
                ),
                metadata={
                    "role": "architect",
                    "run_id": run_id,
                    "task_id": task_id,
                    "attempt_index": attempt_index,
                    "call_index": call_index,
                    "response_format": {"type": "json_object"},
                },
            )
        except LLMClientError as exc:
            raise llm_call_failure_from_client_error(
                role="architect",
                artifact_root=artifact_root,
                attempt_index=attempt_index,
                call_index=call_index,
                exc=exc,
            ) from exc

        transcript_path = write_llm_transcript_artifact(
            artifact_root,
            role="architect",
            attempt_index=attempt_index,
            call_index=call_index,
            call_record=response.call_record,
        )
        return response, transcript_path

    def _parse_validate_and_compile_payload(
        self,
        *,
        task_id: str,
        spec_version: str,
        payload_text: str,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        try:
            parsed_payload = parse_json_object(payload_text)
        except Exception as exc:  # noqa: BLE001
            raise LLMOutputSchemaInvalid(
                f"architect llm output schema invalid: unable to parse JSON payload ({exc})"
            ) from exc

        normalized_payload = _validate_and_normalize_payload(parsed_payload)
        module_map_payload = {
            "task_id": task_id,
            "spec_version": spec_version,
            **normalized_payload["module_map"],
        }
        interfaces_payload = normalized_payload["interfaces_contract"]
        try:
            compiled_generator_contract = compile_architect_generator_contract(
                task_id=task_id,
                spec_version=spec_version,
                module_map=module_map_payload,
                interfaces=interfaces_payload,
                fail_on_unmappable_modules=True,
            )
        except ValueError as exc:
            raise LLMOutputSchemaInvalid(str(exc)) from exc
        return (
            normalized_payload,
            module_map_payload,
            interfaces_payload,
            compiled_generator_contract,
        )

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
        del context, max_retries, context_keys, round_index, incoming_handoff
        _require_min_spec_fields(normalized_spec)

        llm_response, transcript_path = self._call_llm(
            run_id=run_id,
            task_id=task_id,
            prompt=prompt,
            attempt_index=attempt_index,
            artifact_root=artifact_root,
        )
        llm_calls: list[LLMResponse] = [llm_response]
        llm_transcripts: list[str] = [transcript_path]
        initial_response_had_fences = _strip_outer_markdown_fence(llm_response.text)[1]
        json_repair_attempted = False
        json_repair_succeeded = False
        initial_parse_error = ""

        try:
            (
                normalized_payload,
                module_map_payload,
                interfaces_payload,
                compiled_generator_contract,
            ) = self._parse_validate_and_compile_payload(
                task_id=task_id,
                spec_version=spec_version,
                payload_text=llm_response.text,
            )
        except LLMOutputSchemaInvalid as exc:
            # AI-ANCHOR: runtime-architect-json-repair: one bounded repair call
            # reuses the validation error and malformed payload to recover strict
            # architect JSON/contract outputs without relaxing schema rules.
            json_repair_attempted = True
            initial_parse_error = str(exc)
            repair_messages = _build_json_repair_messages(
                malformed_response=llm_response.text,
                parse_error=initial_parse_error,
            )
            repair_response, repair_transcript = self._call_llm(
                run_id=run_id,
                task_id=task_id,
                prompt=prompt,
                attempt_index=attempt_index,
                artifact_root=artifact_root,
                call_index=2,
                messages_override=repair_messages,
            )
            llm_calls.append(repair_response)
            llm_transcripts.append(repair_transcript)
            (
                normalized_payload,
                module_map_payload,
                interfaces_payload,
                compiled_generator_contract,
            ) = self._parse_validate_and_compile_payload(
                task_id=task_id,
                spec_version=spec_version,
                payload_text=repair_response.text,
            )
            json_repair_succeeded = True

        architecture_plan = normalized_payload["architecture_plan_md"]
        plan_path = write_text_artifact(
            artifact_root,
            "architect/architecture_plan.md",
            architecture_plan,
        )
        module_map_path = write_json_artifact(
            artifact_root,
            "architect/module_map.json",
            module_map_payload,
        )
        interfaces_path = write_yaml_artifact(
            artifact_root,
            "architect/interfaces.yaml",
            interfaces_payload,
        )
        generator_contract_path = write_json_artifact(
            artifact_root,
            "architect/generator_contract.json",
            compiled_generator_contract,
        )
        generated_paths = [
            plan_path,
            module_map_path,
            interfaces_path,
            generator_contract_path,
        ]
        missing = [
            relative
            for relative in generated_paths
            if not (artifact_root / relative).exists()
        ]
        if missing:
            raise LLMMissingRequiredArtifacts(
                f"architect llm output missing required artifacts: {missing}"
            )

        return RoleResult(
            role="architect",
            summary=(
                f"Architecture artifacts generated for {task_id} "
                f"with spec {spec_version}."
            ),
            status="success",
            attempt_index=attempt_index,
            attempt_count=attempt_index + 1,
            started_at=None,
            ended_at=None,
            duration_ms=0.0,
            log="architect role generated llm-driven architecture_plan, module_map, and interfaces artifacts",
            handoff_to=None,
            artifacts=(
                *tuple(llm_transcripts),
                plan_path,
                module_map_path,
                interfaces_path,
                generator_contract_path,
            ),
            contract_outputs=("architecture_plan", "pipeline_contract"),
            notes=("defined module boundaries and explicit module contracts",),
            metadata={
                "architect_generator_contract_path": generator_contract_path,
                "architect_generator_contract_include_train": bool(
                    compiled_generator_contract.get("include_train")
                ),
                "json_repair_attempted": json_repair_attempted,
                "json_repair_succeeded": json_repair_succeeded,
                "initial_parse_error": initial_parse_error,
                "initial_response_had_fences": initial_response_had_fences,
                **self._aggregate_llm_usage(llm_calls),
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

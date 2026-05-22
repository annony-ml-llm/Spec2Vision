from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Mapping


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    template_id: str
    version: str
    source: str


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    prompt_text: str
    prompt_manifest: dict[str, Any]


# AI-ANCHOR: agent-kit: role prompt templates are explicit, versioned, and stable.
ROLE_PROMPT_TEMPLATES = {
    "architect": PromptTemplate(
        template_id="spec2vision.prompts.architect",
        version="1.0.0",
        source=(
            "You are the Architect role.\n"
            "Produce a deterministic pipeline architecture for task '{task_id}'.\n"
            "Must output: architecture plan and module map.\n"
            "Use only information in context.\n"
        ),
    ),
    "generator": PromptTemplate(
        template_id="spec2vision.prompts.generator",
        version="1.0.0",
        source=(
            "You are the Generator role.\n"
            "Create runnable project skeleton files for task '{task_id}'.\n"
            "Must output: implementation artifacts and config.\n"
            "Preserve contract boundaries from architect output.\n"
        ),
    ),
    "data_validator": PromptTemplate(
        template_id="spec2vision.prompts.data_validator",
        version="1.0.0",
        source=(
            "You are the Data Validator role.\n"
            "Evaluate dataset integrity, split quality, and modality alignment.\n"
            "Must output: data validation report with explicit checks.\n"
        ),
    ),
    "tester": PromptTemplate(
        template_id="spec2vision.prompts.tester",
        version="1.0.0",
        source=(
            "You are the Tester role.\n"
            "Generate deterministic test plan and tests aligned with quality metrics.\n"
            "Must output: test plan and test cases.\n"
        ),
    ),
    "critic": PromptTemplate(
        template_id="spec2vision.prompts.critic",
        version="1.0.0",
        source=(
            "You are the Critic role.\n"
            "Perform failure-oriented analysis of generated artifacts.\n"
            "Must output: structured critique report and remediation notes.\n"
        ),
    ),
    "verification_meta": PromptTemplate(
        template_id="spec2vision.prompts.verification_meta",
        version="1.0.0",
        source=(
            "You are the Verification Meta role.\n"
            "Analyze pipeline logic compliance against CV-Spec constraints.\n"
            "Must output: verification report with rule references.\n"
        ),
    ),
}


PROMPT_TEMPLATE_IDS = {
    role: ROLE_PROMPT_TEMPLATES[role].template_id
    for role in sorted(ROLE_PROMPT_TEMPLATES)
}
# Compatibility alias used by existing callers/tests.
PROMPT_KEYS = PROMPT_TEMPLATE_IDS


def get_role_prompt_template(role: str) -> str:
    return ROLE_PROMPT_TEMPLATES[role].source


def get_role_prompt_metadata(role: str) -> Mapping[str, str]:
    template = ROLE_PROMPT_TEMPLATES[role]
    return {
        "template_id": template.template_id,
        "template_version": template.version,
    }


def render_role_prompt_with_manifest(
    role: str,
    *,
    normalized_spec: Mapping[str, Any],
    context: str,
    run_metadata: Mapping[str, Any],
    include_render_timestamp: bool = False,
) -> RenderedPrompt:
    template = ROLE_PROMPT_TEMPLATES[role]
    task_section = normalized_spec.get("task", {})
    inferred_task_id = (
        str(task_section.get("id", "unknown"))
        if isinstance(task_section, Mapping)
        else "unknown"
    )
    task_id = str(run_metadata.get("task_id", inferred_task_id))
    metadata_payload = dict(run_metadata)
    spec_payload = dict(normalized_spec)

    prompt_text = (
        template.source.format(task_id=task_id)
        + "\n"
        + "RunMetadata:\n"
        + _canonical_json(metadata_payload)
        + "\n\n"
        + "NormalizedSpec:\n"
        + _canonical_json(spec_payload)
        + "\n\n"
        + "Context:\n"
        + context
        + "\n"
        + "Output must be deterministic and contract-compliant."
    )

    manifest: dict[str, Any] = {
        "template_id": template.template_id,
        "version": template.version,
        "template_source_sha256": _sha256_text(template.source),
        "rendered_prompt_sha256": _sha256_text(prompt_text),
    }
    if include_render_timestamp:
        manifest["render_timestamp"] = datetime.now(tz=UTC).isoformat()

    return RenderedPrompt(prompt_text=prompt_text, prompt_manifest=manifest)


def render_role_prompt(role: str, *, task_id: str, context: str) -> str:
    rendered = render_role_prompt_with_manifest(
        role,
        normalized_spec={},
        context=context,
        run_metadata={"task_id": task_id},
    )
    return rendered.prompt_text


def prompt_manifest() -> Mapping[str, Any]:
    return {
        "roles": sorted(ROLE_PROMPT_TEMPLATES.keys()),
        "prompt_keys": PROMPT_TEMPLATE_IDS,
        "templates": {
            role: {
                "template_id": template.template_id,
                "version": template.version,
            }
            for role, template in sorted(ROLE_PROMPT_TEMPLATES.items())
        },
    }

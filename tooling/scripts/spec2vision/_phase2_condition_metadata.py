from __future__ import annotations

from typing import Any


CONDITION_METADATA: dict[str, dict[str, str]] = {
    "spec2vision": {
        "display_label": "Spec2Vision primary configuration",
        "category": "Primary condition",
        "reviewer_facing_description": "Primary staged multi-role Spec2Vision runtime with explicit specification grounding, deterministic screening, bounded repair, and bundle-derived reporting.",
    },
    "spec2vision_no_compatibility_scaffold": {
        "display_label": "Compatibility scaffolding removed",
        "category": "Ablation",
        "reviewer_facing_description": "Primary configuration with compatibility scaffold support disabled while keeping the benchmark grid and reporting path fixed.",
    },
    "spec2vision_no_generator_static_preflight": {
        "display_label": "Generator static preflight removed",
        "category": "Supporting control",
        "reviewer_facing_description": "Primary-family supporting control that weakens generator-side deterministic structural screening before downstream execution and testing.",
    },
    "spec2vision_no_architect_contract_guidance": {
        "display_label": "Architect-to-generator guidance removed",
        "category": "Ablation",
        "reviewer_facing_description": "Primary-family ablation that removes architect-to-generator contract guidance while preserving the rest of the staged runtime.",
    },
    "spec2vision_no_structural_repair": {
        "display_label": "Structural repair removed",
        "category": "Ablation",
        "reviewer_facing_description": "Primary-family ablation that removes bounded structural repair while leaving earlier deterministic screening in place.",
    },
    "spec2vision_no_history_context": {
        "display_label": "History context removed",
        "category": "Supporting control",
        "reviewer_facing_description": "Primary-family supporting control that removes prior-run and failure-pattern context from role conditioning.",
    },
    "spec2vision_no_critic": {
        "display_label": "Critic removed",
        "category": "Supporting control",
        "reviewer_facing_description": "Diagnosability-focused supporting control that disables the critic role while preserving the rest of the primary runtime.",
    },
    "coding_agent": {
        "display_label": "Lightweight-task single-agent baseline",
        "category": "Executable baseline",
        "reviewer_facing_description": "Executable single-agent baseline that receives only compact task grounding, then runs under the shared bounded single-agent harness, run store, and bundle-derived reporting path without staged roles or layered context.",
    },
    "coding_agent_spec_aware": {
        "display_label": "Contract-spec single-agent baseline",
        "category": "Executable baseline",
        "reviewer_facing_description": "Executable single-agent baseline that receives a derived evaluator-facing contract together with bounded normalized CV-Spec content, under the shared single-agent model, budget, harness, run-store, and bundle-derived reporting path, but without staged roles or layered context.",
    },
    "single_agent_source_spec": {
        "display_label": "Source-spec single-agent baseline",
        "category": "Executable baseline",
        "reviewer_facing_description": "Executable single-agent baseline that receives the complete catalog-resolved source specification directly as the model-visible task description, under the shared single-agent model, budget, harness, run-store, and bundle-derived reporting path, but without Spec2Vision's staged roles, layered context, architect handoff, critic artifacts, history/failure-pattern context, or full-context internal-control machinery.",
    },
    "single_agent_fullspec": {
        "display_label": "Full-context internal single-agent control",
        "category": "Internal control",
        "reviewer_facing_description": "Internal single-agent control that reuses normalized-spec loading and layered-context machinery from the primary path while collapsing synthesis into one agent, without staged inter-role handoffs.",
    },
    "naive_prompt": {
        "display_label": "Prompt-only floor",
        "category": "Prompt-only floor",
        "reviewer_facing_description": "Prompt-only floor that shares the task grid and persisted-bundle reporting path but omits executable project generation and runnable/tested delivery instrumentation.",
    },
}


CONDITION_ORDER: tuple[str, ...] = (
    "spec2vision",
    "spec2vision_no_compatibility_scaffold",
    "spec2vision_no_generator_static_preflight",
    "spec2vision_no_architect_contract_guidance",
    "spec2vision_no_structural_repair",
    "spec2vision_no_history_context",
    "spec2vision_no_critic",
    "coding_agent",
    "coding_agent_spec_aware",
    "single_agent_source_spec",
    "single_agent_fullspec",
    "naive_prompt",
)


def condition_metadata(condition: str) -> dict[str, str]:
    normalized = str(condition).strip()
    metadata = CONDITION_METADATA.get(normalized, {})
    display_label = metadata.get("display_label") or normalized.replace("_", " ")
    category = metadata.get("category") or "Condition"
    reviewer_facing_description = (
        metadata.get("reviewer_facing_description")
        or f"Condition `{normalized}` in the Phase 2 experiment suite."
    )
    return {
        "display_label": display_label,
        "category": category,
        "reviewer_facing_description": reviewer_facing_description,
    }


def ordered_conditions(conditions: dict[str, Any]) -> list[str]:
    ordered: list[str] = [mode for mode in CONDITION_ORDER if mode in conditions]
    extras = sorted(
        key for key in conditions if isinstance(key, str) and key not in ordered
    )
    ordered.extend(extras)
    return ordered

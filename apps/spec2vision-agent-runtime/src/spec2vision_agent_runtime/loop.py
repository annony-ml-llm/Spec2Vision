from collections.abc import Sequence

from spec2vision_agent_kit.roles import AgentRole

# AI-ANCHOR: runtime: default role ordering
DEFAULT_ROLE_ORDER: tuple[AgentRole, ...] = (
    AgentRole.ARCHITECT,
    AgentRole.GENERATOR,
    AgentRole.DATA_VALIDATOR,
    AgentRole.TESTER,
    AgentRole.CRITIC,
    AgentRole.VERIFICATION_META,
)


ROLE_IO_BOUNDARIES: dict[AgentRole, dict[str, tuple[str, ...]]] = {
    AgentRole.ARCHITECT: {
        "inputs": ("task_id", "spec_version", "context_keys"),
        "outputs": ("architecture_plan", "pipeline_contract"),
    },
    AgentRole.GENERATOR: {
        "inputs": ("architecture_plan", "pipeline_contract"),
        "outputs": ("implementation_artifacts", "config"),
    },
    AgentRole.DATA_VALIDATOR: {
        "inputs": ("spec_constraints", "dataset_descriptors"),
        "outputs": ("data_validation_report",),
    },
    AgentRole.TESTER: {
        "inputs": ("implementation_artifacts", "quality_metrics"),
        "outputs": ("test_plan", "test_cases"),
    },
    AgentRole.CRITIC: {
        "inputs": ("test_plan", "test_cases", "data_validation_report"),
        "outputs": ("critique_report",),
    },
    AgentRole.VERIFICATION_META: {
        "inputs": ("spec_text", "pipeline_contract", "critique_report"),
        "outputs": ("verification_report",),
    },
}


def ordered_roles(override: Sequence[AgentRole] | None = None) -> tuple[AgentRole, ...]:
    if override:
        return tuple(override)
    return DEFAULT_ROLE_ORDER


def required_outputs(role: AgentRole) -> tuple[str, ...]:
    return ROLE_IO_BOUNDARIES[role]["outputs"]

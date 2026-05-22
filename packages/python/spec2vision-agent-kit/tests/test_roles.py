from spec2vision_agent_kit.roles import AgentRole as AgentKitRole
from spec2vision_core.enums import AgentRole as CoreRole


def test_agent_role_is_single_canonical_enum() -> None:
    assert AgentKitRole is CoreRole
    assert AgentKitRole.ARCHITECT.value == "architect"

"""Role implementations for Spec2Vision runtime."""

from spec2vision_agent_runtime.roles.architect import ArchitectRole
from spec2vision_agent_runtime.roles.base import (
    ContractViolation,
    GenerationFailure,
    IntegrationFailure,
    LLMCallFailure,
    LLMHallucinatedPaths,
    LLMMissingRequiredArtifacts,
    LLMOutputSchemaInvalid,
    RoleExecutionResult,
    RoleResult,
    ToolFailure,
    bounded_log,
    exception_to_finding,
    write_json_artifact,
    write_text_artifact,
    write_yaml_artifact,
)
from spec2vision_agent_runtime.roles.critic import CriticRole
from spec2vision_agent_runtime.roles.data_validator import DataValidatorRole
from spec2vision_agent_runtime.roles.generator import GeneratorRole
from spec2vision_agent_runtime.roles.tester import TesterRole
from spec2vision_agent_runtime.roles.verification_meta import VerificationMetaRole

__all__ = [
    "ArchitectRole",
    "ContractViolation",
    "CriticRole",
    "DataValidatorRole",
    "GenerationFailure",
    "GeneratorRole",
    "IntegrationFailure",
    "LLMCallFailure",
    "LLMHallucinatedPaths",
    "LLMMissingRequiredArtifacts",
    "LLMOutputSchemaInvalid",
    "RoleExecutionResult",
    "RoleResult",
    "TesterRole",
    "ToolFailure",
    "VerificationMetaRole",
    "bounded_log",
    "exception_to_finding",
    "write_json_artifact",
    "write_text_artifact",
    "write_yaml_artifact",
]

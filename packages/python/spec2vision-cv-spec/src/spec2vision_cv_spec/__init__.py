"""CV-Spec schema helpers."""

from spec2vision_cv_spec.dsl import CVSpecParseError, normalize_cv_spec, parse_cv_spec
from spec2vision_cv_spec.schema import CVSpecContract
from spec2vision_cv_spec.semantic_alignment import (
    evaluate_semantic_alignment_from_spec,
    semantic_anchor_context_from_spec,
)
from spec2vision_cv_spec.task_taxonomy import (
    CANONICAL_TASK_TYPES,
    STRUCTURED_OUTPUT_FAMILIES_BY_TASK_TYPE,
    STRUCTURED_SEMANTICS_REQUIRED_TASK_TYPES,
    TASK_TYPE_NORMALIZATION_ORDER,
    normalize_task_type,
    structured_output_families_for_task_type,
    task_type_alias_map_payload,
    task_type_requires_structured_semantics,
)
from spec2vision_cv_spec.validator import (
    ValidationFinding,
    has_errors,
    validate_contract,
)

__all__ = [
    "CVSpecContract",
    "CVSpecParseError",
    "CANONICAL_TASK_TYPES",
    "STRUCTURED_OUTPUT_FAMILIES_BY_TASK_TYPE",
    "STRUCTURED_SEMANTICS_REQUIRED_TASK_TYPES",
    "TASK_TYPE_NORMALIZATION_ORDER",
    "ValidationFinding",
    "evaluate_semantic_alignment_from_spec",
    "has_errors",
    "normalize_cv_spec",
    "normalize_task_type",
    "parse_cv_spec",
    "semantic_anchor_context_from_spec",
    "structured_output_families_for_task_type",
    "task_type_alias_map_payload",
    "task_type_requires_structured_semantics",
    "validate_contract",
]

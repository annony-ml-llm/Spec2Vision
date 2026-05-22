from fastapi import APIRouter, Depends

from spec2vision_api.schemas import ValidateSpecRequest, ValidateSpecResponse
from spec2vision_api.services.orchestration_service import (
    OrchestrationService,
    get_orchestration_service,
)

router = APIRouter(tags=["specs"])


# AI-ANCHOR: api: spec validation endpoint
@router.post("/specs/validate", response_model=ValidateSpecResponse)
def validate_spec(
    request: ValidateSpecRequest,
    service: OrchestrationService = Depends(get_orchestration_service),
) -> ValidateSpecResponse:
    normalized_spec, findings, _ = service.parse_and_validate(
        spec=request.spec,
        spec_text=request.spec_text,
        source_format=request.source_format,
    )
    has_validation_errors = any(finding.severity == "error" for finding in findings)
    return ValidateSpecResponse(
        valid=not has_validation_errors,
        findings=[finding.model_dump() for finding in findings],
        normalized_spec=normalized_spec if request.include_normalized else None,
    )

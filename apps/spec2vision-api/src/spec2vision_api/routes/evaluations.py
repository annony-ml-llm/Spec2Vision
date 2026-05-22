from fastapi import APIRouter, Depends, HTTPException

from spec2vision_api.schemas import EvaluationResponse
from spec2vision_api.services.orchestration_service import (
    OrchestrationService,
    get_orchestration_service,
)

router = APIRouter(tags=["evaluations"])


# AI-ANCHOR: api: evaluation retrieval endpoint
@router.get("/runs/{run_id}/evaluation", response_model=EvaluationResponse)
def get_evaluation(
    run_id: str, service: OrchestrationService = Depends(get_orchestration_service)
) -> EvaluationResponse:
    run = service.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    return EvaluationResponse(
        run_id=run_id,
        status=run.status.value,
        evaluation_report=(
            None
            if run.evaluation_report is None
            else run.evaluation_report.model_dump()
        ),
    )

from fastapi import APIRouter, Depends, HTTPException

from spec2vision_api.schemas import (
    CreateRunRequest,
    CreateRunResponse,
    RunListResponse,
    RunResponse,
)
from spec2vision_api.services.orchestration_service import (
    OrchestrationService,
    get_orchestration_service,
)

router = APIRouter(tags=["runs"])


# AI-ANCHOR: api: run lifecycle endpoints
@router.post("/runs", response_model=CreateRunResponse)
def create_run(
    request: CreateRunRequest,
    service: OrchestrationService = Depends(get_orchestration_service),
) -> CreateRunResponse:
    run = service.create_run(
        task_id=request.task_id,
        spec=request.spec,
        spec_text=request.spec_text,
        source_format=request.source_format,
        dry_run=request.dry_run,
    )
    return CreateRunResponse(
        run_id=run.run_id,
        status=run.status.value,
        has_errors=run.status.value == "failed",
    )


@router.get("/runs", response_model=RunListResponse)
def list_runs(
    limit: int = 25,
    service: OrchestrationService = Depends(get_orchestration_service),
) -> RunListResponse:
    return RunListResponse(runs=service.list_runs(limit=limit))


@router.get("/runs/{run_id}", response_model=RunResponse)
def get_run(
    run_id: str, service: OrchestrationService = Depends(get_orchestration_service)
) -> RunResponse:
    run = service.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
    return RunResponse(run=run)

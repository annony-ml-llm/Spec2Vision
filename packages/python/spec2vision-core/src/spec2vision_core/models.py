from pydantic import BaseModel, Field


# AI-ANCHOR: core: cv task model
class CVTaskSpec(BaseModel):
    task_id: str
    title: str
    objective: str
    constraints: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)


# AI-ANCHOR: core: run record model
class RunRecord(BaseModel):
    run_id: str
    task_id: str
    status: str
    active_role: str | None = None
    artifacts: list[str] = Field(default_factory=list)

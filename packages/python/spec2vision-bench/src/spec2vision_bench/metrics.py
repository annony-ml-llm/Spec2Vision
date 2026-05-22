from pydantic import BaseModel, Field


# AI-ANCHOR: bench: scorecard schema
class ScoreCard(BaseModel):
    task_success: float = Field(ge=0.0, le=1.0)
    spec_compliance: float = Field(ge=0.0, le=1.0)
    maintainability: float = Field(ge=0.0, le=1.0)
    time_to_solution: float = Field(ge=0.0, le=1.0)

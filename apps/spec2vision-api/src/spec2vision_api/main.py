from fastapi import FastAPI

from spec2vision_api.routes.evaluations import router as evaluations_router
from spec2vision_api.routes.runs import router as runs_router
from spec2vision_api.routes.specs import router as specs_router

# AI-ANCHOR: api: service bootstrap
app = FastAPI(title="Spec2Vision API", version="0.1.0")
app.include_router(specs_router, prefix="/v1")
app.include_router(runs_router, prefix="/v1")
app.include_router(evaluations_router, prefix="/v1")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "spec2vision-api"}

from fastapi.testclient import TestClient

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_api.main import app
from spec2vision_api.services import orchestration_service as orchestration_module
from spec2vision_api.services.orchestration_service import OrchestrationService


def _valid_spec_payload() -> dict[str, object]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-900",
            "title": "API Lifecycle Demo",
            "objective": "Detect defects in real-time",
            "type": "detection",
        },
        "domain": {
            "vertical": "industrial-inspection",
            "constraints": ["real-time operation"],
            "assumptions": ["stable camera"],
        },
        "data": {
            "modalities": ["image"],
            "datasets": [
                {"name": "demo", "split": "train", "annotation_type": "bbox"},
                {"name": "demo", "split": "val", "annotation_type": "bbox"},
            ],
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "detect", "postprocess", "evaluate"],
            "model_family": "yolo",
            "output_contract": ["detections_json"],
        },
        "quality": {
            "metrics": ["mAP@0.5", "latency_p95_ms"],
            "business_metrics": ["missed_defect_rate"],
        },
        "deliverables": {
            "required_artifacts": [
                "model_training_script",
                "inference_service",
                "test_suite",
                "evaluation_report",
            ]
        },
    }


def test_run_lifecycle_end_to_end() -> None:
    service = OrchestrationService(llm_client=DeterministicMockLLMClient())
    orchestration_module._SERVICE = service
    service.reset()
    client = TestClient(app)

    validate_response = client.post(
        "/v1/specs/validate",
        json={"spec": _valid_spec_payload(), "source_format": "auto"},
    )
    assert validate_response.status_code == 200
    assert validate_response.json()["valid"] is True

    create_response = client.post(
        "/v1/runs",
        json={"task_id": "task-900", "spec": _valid_spec_payload(), "dry_run": True},
    )
    assert create_response.status_code == 200
    run_id = create_response.json()["run_id"]
    assert run_id.startswith("run-")

    run_response = client.get(f"/v1/runs/{run_id}")
    assert run_response.status_code == 200
    payload = run_response.json()["run"]
    assert payload["task_id"] == "task-900"
    assert len(payload["role_progression"]) == 6
    assert payload["verification_report"] is not None
    assert payload["evaluation_report"] is not None

    evaluation_response = client.get(f"/v1/runs/{run_id}/evaluation")
    assert evaluation_response.status_code == 200
    assert evaluation_response.json()["evaluation_report"] is not None

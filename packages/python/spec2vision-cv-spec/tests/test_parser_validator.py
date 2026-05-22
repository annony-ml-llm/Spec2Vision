from spec2vision_cv_spec import has_errors, parse_cv_spec, validate_contract


def test_parse_and_validate_valid_spec() -> None:
    payload = """
version: cv-spec/v0.1
task:
  id: task-001
  title: Demo Task
  objective: Detect objects
  type: detection
domain:
  vertical: retail
  constraints:
    - fixed camera
data:
  modalities:
    - image
  datasets:
    - name: demo
      split: train
      annotation_type: bbox
    - name: demo
      split: val
      annotation_type: bbox
pipeline:
  stages:
    - ingest
    - preprocess
    - detect
    - evaluate
quality:
  metrics:
    - mAP@0.5
    - latency_p95_ms
deliverables:
  required_artifacts:
    - model_training_script
    - inference_service
    - test_suite
    - evaluation_report
"""
    spec = parse_cv_spec(payload, source_format="yaml")
    findings = validate_contract(spec)
    assert not has_errors(findings)


def test_validate_contract_reports_missing_blocks() -> None:
    findings = validate_contract({"version": "cv-spec/v0.1"})
    assert has_errors(findings)
    codes = {finding.code for finding in findings}
    assert "CVSPEC_MISSING_BLOCK" in codes

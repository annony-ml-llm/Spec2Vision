from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from spec2vision_cv_spec import parse_cv_spec, validate_contract


def _resolve_repo_file(relative_path: str) -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / relative_path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"unable to resolve repository file: {relative_path}")


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"expected mapping payload in {path}")
    return payload


def test_paper_task_catalog_and_specs_parse() -> None:
    catalog_path = _resolve_repo_file("specs/tasks/paper/catalog.yaml")
    catalog = _load_yaml(catalog_path)
    tasks = catalog.get("tasks", [])
    assert isinstance(tasks, list)
    assert len(tasks) == 17

    task_ids = set()
    task_types = set()
    # AI-ANCHOR: cv-spec-tests: paper bundle should stay failure-saturating and lightweight.
    for entry in tasks:
        assert isinstance(entry, dict)
        task_ids.add(str(entry.get("id", "")).strip())
        task_types.add(str(entry.get("task_type", "")).strip())
        assert str(entry.get("dataset_reference", "")).strip()
        spec_path_value = str(entry.get("spec_path", "")).strip()
        assert spec_path_value
        spec_path = _resolve_repo_file(spec_path_value)
        normalized = parse_cv_spec(spec_path.read_text(encoding="utf-8"), "yaml")
        findings = validate_contract(normalized)
        assert all(finding.severity != "error" for finding in findings)
        assert str(entry.get("cv_spec_task_type", "")).strip() == str(
            normalized.get("task", {}).get("type", "")
        ).strip()

        validity = normalized.get("x-validity_criteria")
        assert isinstance(validity, list) and validity
        assert all(isinstance(line, str) and line.strip() for line in validity)

    assert {
        "paper-011",
        "paper-012",
        "paper-013",
        "paper-014",
        "paper-015",
        "paper-016",
        "paper-017",
    } <= task_ids
    assert {
        "detection",
        "segmentation",
        "inspection",
        "classification",
        "tracking",
        "pose-estimation",
        "scene-text-spotting",
        "anomaly-segmentation",
        "instance-segmentation",
        "lane-detection",
        "depth-estimation",
        "stereo-disparity-estimation",
        "optical-flow",
        "temporal-action-recognition",
        "video-object-segmentation",
        "3d-detection",
        "scene-parsing",
    } <= task_types

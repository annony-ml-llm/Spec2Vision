from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spec2vision_agent_runtime.roles.data_validator import DataValidatorRole
from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity


def _write_fake_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-image-bytes")


def _write_fake_point_cloud(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"pointcloud-bytes")


def _spec_with_paths(train_path: Path, val_path: Path) -> dict[str, Any]:
    return {
        "version": "cv-spec/v0.1",
        "task": {"id": "task-data-001", "type": "classification"},
        "data": {
            "modalities": ["image"],
            "datasets": [
                {
                    "name": "demo",
                    "split": "train",
                    "path": str(train_path),
                    "annotation_type": "class",
                },
                {
                    "name": "demo",
                    "split": "val",
                    "path": str(val_path),
                    "annotation_type": "class",
                },
            ],
        },
    }


def _execute(
    role: DataValidatorRole, artifact_root: Path, normalized_spec: dict[str, Any]
):
    return role.execute(
        run_id="run-data-001",
        task_id="task-data-001",
        normalized_spec=normalized_spec,
        artifact_root=artifact_root,
        context="runtime context",
        attempt_index=0,
        max_retries=2,
        spec_version="cv-spec/v0.1",
        prompt="data validator prompt",
        context_keys=tuple(sorted(normalized_spec.keys())),
        round_index=1,
        incoming_handoff=None,
    )


def test_data_validator_detects_tiny_synthetic_dataset(tmp_path: Path) -> None:
    role = DataValidatorRole()
    artifact_root = tmp_path / "runs" / "run-data-001" / "roles"

    train_root = tmp_path / "synthetic" / "train"
    val_root = tmp_path / "synthetic" / "val"
    _write_fake_image(train_root / "cat" / "sample_001.jpg")
    _write_fake_image(train_root / "dog" / "sample_002.jpg")
    _write_fake_image(val_root / "cat" / "sample_101.jpg")

    result = _execute(role, artifact_root, _spec_with_paths(train_root, val_root))

    assert result.status == "success"
    assert set(result.artifacts) == {
        "data_validator/dataset_report.json",
        "data_validator/sample_index.jsonl",
        "data_validator/warnings.md",
    }

    report = json.loads(
        (artifact_root / "data_validator/dataset_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["dataset_count"] == 2
    assert report["missing_splits"] == []
    assert all(item["format"] == "imagefolder" for item in report["datasets"])

    sample_index_path = artifact_root / "data_validator/sample_index.jsonl"
    lines = [
        line
        for line in sample_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines
    first = json.loads(lines[0])
    assert Path(first["path"]).exists()


def test_data_validator_missing_dataset_path_triggers_error_finding(
    tmp_path: Path,
) -> None:
    role = DataValidatorRole()
    artifact_root = tmp_path / "runs" / "run-data-missing" / "roles"

    missing_root = tmp_path / "does_not_exist"
    spec = _spec_with_paths(missing_root, missing_root / "val")
    result = _execute(role, artifact_root, spec)

    assert result.status == "failed"
    findings = result.metadata.get("findings")
    assert isinstance(findings, list)
    assert findings
    error_findings = [
        finding
        for finding in findings
        if isinstance(finding, Finding) and finding.severity == FindingSeverity.ERROR
    ]
    assert error_findings
    assert any(finding.category == "DATASET_MISSING" for finding in error_findings)
    assert any(
        str(missing_root) in " ".join(finding.evidence_refs)
        for finding in error_findings
    )

    warnings_text = (artifact_root / "data_validator/warnings.md").read_text(
        encoding="utf-8"
    )
    assert "DATASET_MISSING" in warnings_text


def test_data_validator_checks_declared_expected_layout(tmp_path: Path) -> None:
    role = DataValidatorRole()
    artifact_root = tmp_path / "runs" / "run-data-layout" / "roles"
    train_root = tmp_path / "layout" / "train"
    val_root = tmp_path / "layout" / "val"
    _write_fake_image(train_root / "images" / "sample_train.jpg")
    _write_fake_image(val_root / "images" / "sample_val.jpg")
    spec = _spec_with_paths(train_root, val_root)
    for dataset in spec["data"]["datasets"]:
        dataset["dataset_id"] = "demo-dataset"
        dataset["expected_layout"] = {"required_dirs": ["images", "labels"]}

    result = _execute(role, artifact_root, spec)
    findings = result.metadata.get("findings")
    assert isinstance(findings, list)
    assert any(
        isinstance(item, Finding) and item.category == "DATASET_LAYOUT_INVALID"
        for item in findings
    )


def test_data_validator_accepts_point_cloud_datasets(tmp_path: Path) -> None:
    role = DataValidatorRole()
    artifact_root = tmp_path / "runs" / "run-data-pointcloud" / "roles"
    train_root = tmp_path / "lidar" / "train"
    val_root = tmp_path / "lidar" / "val"
    _write_fake_point_cloud(train_root / "pointcloud" / "sample_0001.bin")
    _write_fake_point_cloud(val_root / "pointcloud" / "sample_0001.bin")
    (train_root / "labels").mkdir(parents=True, exist_ok=True)
    (val_root / "labels").mkdir(parents=True, exist_ok=True)
    (train_root / "calibration").mkdir(parents=True, exist_ok=True)
    (val_root / "calibration").mkdir(parents=True, exist_ok=True)
    (train_root / "labels" / "sample_0001.txt").write_text("", encoding="utf-8")
    (val_root / "labels" / "sample_0001.txt").write_text("", encoding="utf-8")
    (train_root / "calibration" / "sample_0001.txt").write_text("", encoding="utf-8")
    (val_root / "calibration" / "sample_0001.txt").write_text("", encoding="utf-8")

    spec = _spec_with_paths(train_root, val_root)
    spec["task"]["type"] = "3d-detection"
    spec["data"]["modalities"] = ["point-cloud"]
    for dataset in spec["data"]["datasets"]:
        dataset["annotation_type"] = "boxes3d"
        dataset["dataset_id"] = "kitti-3d-detection"
        dataset["expected_layout"] = {
            "required_dirs": ["pointcloud", "labels", "calibration"],
            "required_files": [
                "pointcloud/sample_0001.bin",
                "labels/sample_0001.txt",
                "calibration/sample_0001.txt",
            ],
        }

    result = _execute(role, artifact_root, spec)

    assert result.status == "success"
    report = json.loads(
        (artifact_root / "data_validator/dataset_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert all(item["format"] == "pointcloud" for item in report["datasets"])
    assert all(int(item["sample_count"]) >= 1 for item in report["datasets"])

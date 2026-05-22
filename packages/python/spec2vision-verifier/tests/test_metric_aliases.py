from __future__ import annotations

from spec2vision_verifier.rules import run_verification_checks


def _base_spec() -> dict[str, object]:
    return {
        "task": {"objective": "segmentation"},
        "pipeline": {"stages": ["ingest", "preprocess", "segment", "evaluate"]},
        "quality": {"metrics": ["miou", "p95 latency ms"]},
        "data": {
            "modalities": ["image"],
            "datasets": [{"split": "train"}, {"split": "val"}],
        },
        "deliverables": {
            "required_artifacts": ["test_suite", "evaluation_report"],
        },
    }


def test_metric_aliases_satisfy_segmentation_and_latency_checks() -> None:
    findings = run_verification_checks(_base_spec())
    codes = {finding.code for finding in findings}
    assert "VRF_SEGMENTATION_METRIC_MISSING" not in codes
    assert "VRF_LATENCY_METRIC_MISSING" not in codes


def test_metric_aliases_satisfy_detection_and_tracking_checks() -> None:
    spec = _base_spec()
    spec["task"] = {"objective": "tracking and detection"}
    spec["pipeline"] = {"stages": ["ingest", "preprocess", "track", "evaluate"]}
    spec["quality"] = {"metrics": ["map50", "idf-1", "latency p95 ms"]}
    findings = run_verification_checks(spec)
    codes = {finding.code for finding in findings}
    assert "VRF_DETECTION_METRIC_MISSING" not in codes
    assert "VRF_TRACKING_METRIC_MISSING" not in codes
    assert "VRF_LATENCY_METRIC_MISSING" not in codes


def test_metric_aliases_satisfy_classification_and_temporal_action_checks() -> None:
    classification_spec = {
        "task": {
            "objective": "classify wildlife species from images",
            "type": "classification",
        },
        "pipeline": {"stages": ["ingest", "preprocess", "classify", "evaluate"]},
        "quality": {"metrics": ["f1 macro", "top1 accuracy", "latency p95 ms"]},
        "data": {
            "modalities": ["image"],
            "datasets": [{"split": "train"}, {"split": "val"}],
        },
        "deliverables": {
            "required_artifacts": ["test_suite", "evaluation_report"],
        },
    }
    temporal_action_spec = {
        "task": {
            "objective": "classify short actions from cctv clips",
            "type": "temporal-action-recognition",
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "recognize_actions", "evaluate"],
            "structured_outputs": [{"name": "clip_action_scores_json"}],
        },
        "quality": {
            "metrics": ["top1 accuracy", "f1 macro", "latency p95 ms"],
            "metric_contracts": [{"name": "top1_accuracy"}],
        },
        "data": {
            "modalities": ["video"],
            "datasets": [{"split": "train"}, {"split": "val"}],
        },
        "deliverables": {
            "required_artifacts": ["test_suite", "evaluation_report"],
        },
    }

    classification_codes = {
        finding.code for finding in run_verification_checks(classification_spec)
    }
    temporal_action_codes = {
        finding.code for finding in run_verification_checks(temporal_action_spec)
    }

    assert "VRF_NATIVE_TASK_METRIC_MISSING" not in classification_codes
    assert "VRF_LATENCY_METRIC_MISSING" not in classification_codes
    assert "VRF_NATIVE_TASK_METRIC_MISSING" not in temporal_action_codes
    assert "VRF_STRUCTURED_OUTPUTS_REQUIRED" not in temporal_action_codes
    assert "VRF_METRIC_CONTRACTS_REQUIRED" not in temporal_action_codes
    assert "VRF_VIDEO_MODALITY_RECOMMENDED" not in temporal_action_codes


def test_metric_aliases_satisfy_native_wave1_family_checks() -> None:
    spec = {
        "task": {"objective": "dense video object segmentation", "type": "video-object-segmentation"},
        "pipeline": {
            "stages": ["ingest", "preprocess", "segment_video_objects", "evaluate"],
            "structured_outputs": [{"name": "sequence_object_masks"}],
        },
        "quality": {
            "metrics": ["j_and_f", "latency p95 ms"],
            "metric_contracts": [{"name": "j_and_f"}],
        },
        "data": {
            "modalities": ["video"],
            "datasets": [{"split": "train"}, {"split": "val"}],
        },
        "deliverables": {
            "required_artifacts": ["test_suite", "evaluation_report"],
        },
    }
    findings = run_verification_checks(spec)
    codes = {finding.code for finding in findings}
    assert "VRF_NATIVE_TASK_METRIC_MISSING" not in codes
    assert "VRF_STRUCTURED_OUTPUTS_REQUIRED" not in codes
    assert "VRF_METRIC_CONTRACTS_REQUIRED" not in codes


def test_metric_aliases_satisfy_native_anomaly_and_instance_family_checks() -> None:
    anomaly_spec = {
        "task": {
            "objective": "localize sparse industrial anomalies",
            "type": "anomaly-segmentation",
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "segment_anomalies", "evaluate"],
            "structured_outputs": [{"name": "anomaly_masks"}],
        },
        "quality": {
            "metrics": ["pixel_auroc", "miou", "latency p95 ms"],
            "metric_contracts": [{"name": "pixel_auroc"}],
        },
        "data": {
            "modalities": ["image"],
            "datasets": [{"split": "train"}, {"split": "val"}],
        },
        "deliverables": {
            "required_artifacts": ["test_suite", "evaluation_report"],
        },
    }
    instance_spec = {
        "task": {
            "objective": "segment per-instance road-user masks",
            "type": "instance-segmentation",
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "segment_instances", "evaluate"],
            "structured_outputs": [{"name": "instance_masks"}],
        },
        "quality": {
            "metrics": ["apmask", "apsmall", "latency p95 ms"],
            "metric_contracts": [{"name": "AP_mask"}],
        },
        "data": {
            "modalities": ["image"],
            "datasets": [{"split": "train"}, {"split": "val"}],
        },
        "deliverables": {
            "required_artifacts": ["test_suite", "evaluation_report"],
        },
    }

    anomaly_codes = {finding.code for finding in run_verification_checks(anomaly_spec)}
    instance_codes = {
        finding.code for finding in run_verification_checks(instance_spec)
    }

    assert "VRF_NATIVE_TASK_METRIC_MISSING" not in anomaly_codes
    assert "VRF_STRUCTURED_OUTPUTS_REQUIRED" not in anomaly_codes
    assert "VRF_METRIC_CONTRACTS_REQUIRED" not in anomaly_codes
    assert "VRF_NATIVE_TASK_METRIC_MISSING" not in instance_codes
    assert "VRF_STRUCTURED_OUTPUTS_REQUIRED" not in instance_codes
    assert "VRF_METRIC_CONTRACTS_REQUIRED" not in instance_codes


def test_metric_aliases_satisfy_native_wave2_family_checks() -> None:
    spec = {
        "task": {
            "objective": "detect metric 3d road-user boxes from lidar scans",
            "type": "3d-detection",
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "detect_3d", "evaluate"],
            "structured_outputs": [{"name": "detections_3d_json"}],
        },
        "quality": {
            "metrics": ["ap_3d", "ap_bev", "latency p95 ms"],
            "metric_contracts": [{"name": "ap_3d"}],
        },
        "data": {
            "modalities": ["point-cloud"],
            "datasets": [{"split": "train"}, {"split": "val"}],
        },
        "deliverables": {
            "required_artifacts": ["test_suite", "evaluation_report"],
        },
    }
    findings = run_verification_checks(spec)
    codes = {finding.code for finding in findings}
    assert "VRF_NATIVE_TASK_METRIC_MISSING" not in codes
    assert "VRF_STRUCTURED_OUTPUTS_REQUIRED" not in codes
    assert "VRF_METRIC_CONTRACTS_REQUIRED" not in codes
    assert "VRF_POINT_CLOUD_MODALITY_RECOMMENDED" not in codes

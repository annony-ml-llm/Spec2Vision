from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spec2vision_cv_spec import normalize_task_type
from spec2vision_verifier.findings import VerificationFinding

SUPPORTED_MODALITIES = {"image", "video", "point-cloud"}
REQUIRED_STAGE_CHAIN = ("ingest", "preprocess", "evaluate")
CLASSIFICATION_METRICS = {"f1_macro", "top1_accuracy", "top5_accuracy"}
DETECTION_METRICS = {"mAP@0.5", "mAP@0.5:0.95", "precision", "recall"}
SEGMENTATION_METRICS = {"IoU", "mIoU", "dice"}
TRACKING_METRICS = {"IDF1", "MOTA", "MOTP"}
POSE_METRICS = {"oks_ap", "pck", "pckh"}
SCENE_TEXT_METRICS = {"hmean_det", "cer", "word_accuracy", "one_minus_ned"}
ANOMALY_SEGMENTATION_METRICS = {"pixel_auroc", "mIoU", "dice"}
INSTANCE_SEGMENTATION_METRICS = {"AP_mask", "AP_small"}
LANE_DETECTION_METRICS = {"f1_lane", "precision_lane", "recall_lane"}
DEPTH_METRICS = {"abs_rel", "rmse", "delta1"}
STEREO_DISPARITY_METRICS = {"d1_all", "epe_disp", "bad3"}
OPTICAL_FLOW_METRICS = {"epe", "fl_all"}
TEMPORAL_ACTION_RECOGNITION_METRICS = {"top1_accuracy", "f1_macro"}
VIDEO_OBJECT_SEGMENTATION_METRICS = {"j_mean", "f_mean", "j_and_f"}
DETECTION_3D_METRICS = {"ap_3d", "ap_bev", "orientation_score"}
_CANONICAL_METRICS = {
    *CLASSIFICATION_METRICS,
    *DETECTION_METRICS,
    *SEGMENTATION_METRICS,
    *TRACKING_METRICS,
    *POSE_METRICS,
    *SCENE_TEXT_METRICS,
    *ANOMALY_SEGMENTATION_METRICS,
    *INSTANCE_SEGMENTATION_METRICS,
    *LANE_DETECTION_METRICS,
    *DEPTH_METRICS,
    *STEREO_DISPARITY_METRICS,
    *OPTICAL_FLOW_METRICS,
    *TEMPORAL_ACTION_RECOGNITION_METRICS,
    *VIDEO_OBJECT_SEGMENTATION_METRICS,
    *DETECTION_3D_METRICS,
    "latency_p95_ms",
}
_TASK_METRIC_EXPECTATIONS = {
    "classification": CLASSIFICATION_METRICS,
    "detection": DETECTION_METRICS,
    "segmentation": SEGMENTATION_METRICS,
    "tracking": TRACKING_METRICS,
    "pose-estimation": POSE_METRICS,
    "scene-text-spotting": SCENE_TEXT_METRICS,
    "anomaly-segmentation": ANOMALY_SEGMENTATION_METRICS,
    "instance-segmentation": INSTANCE_SEGMENTATION_METRICS,
    "lane-detection": LANE_DETECTION_METRICS,
    "depth-estimation": DEPTH_METRICS,
    "stereo-disparity-estimation": STEREO_DISPARITY_METRICS,
    "optical-flow": OPTICAL_FLOW_METRICS,
    "temporal-action-recognition": TEMPORAL_ACTION_RECOGNITION_METRICS,
    "video-object-segmentation": VIDEO_OBJECT_SEGMENTATION_METRICS,
    "3d-detection": DETECTION_3D_METRICS,
}
_TASK_STAGE_HINTS = {
    "classification": ("classify", "classification"),
    "pose-estimation": ("pose", "keypoint", "estimate_pose"),
    "scene-text-spotting": ("spot_text", "detect_text", "recognize_text", "text"),
    "anomaly-segmentation": (
        "segment_anomalies",
        "anomaly_segment",
        "anomaly",
    ),
    "instance-segmentation": (
        "segment_instances",
        "instance_segment",
        "instance",
    ),
    "lane-detection": ("detect_lanes", "fit_lanes", "lane"),
    "depth-estimation": ("estimate_depth", "predict_depth", "depth"),
    "stereo-disparity-estimation": (
        "estimate_disparity",
        "stereo_match",
        "disparity",
    ),
    "optical-flow": ("estimate_flow", "compute_flow", "flow"),
    "temporal-action-recognition": (
        "recognize_actions",
        "classify_actions",
        "temporal_action",
    ),
    "video-object-segmentation": (
        "segment_video_objects",
        "propagate_masks",
        "video_object",
        "vos",
    ),
    "3d-detection": ("detect_3d", "pointcloud_detect", "bev_detect", "lidar"),
}
_METRIC_ALIAS_BY_KEY = {
    "miou": "mIoU",
    "meaniou": "mIoU",
    "iou": "IoU",
    "dice": "dice",
    "dicecoef": "dice",
    "dicecoefficient": "dice",
    "map05": "mAP@0.5",
    "map50": "mAP@0.5",
    "map05095": "mAP@0.5:0.95",
    "f1macro": "f1_macro",
    "top1accuracy": "top1_accuracy",
    "top5accuracy": "top5_accuracy",
    "idf1": "IDF1",
    "mota": "MOTA",
    "motp": "MOTP",
    "latencyp95ms": "latency_p95_ms",
    "p95latencyms": "latency_p95_ms",
    "oksap": "oks_ap",
    "pck": "pck",
    "pckh": "pckh",
    "hmeandet": "hmean_det",
    "wordaccuracy": "word_accuracy",
    "oneminusned": "one_minus_ned",
    "pixelauroc": "pixel_auroc",
    "apmask": "AP_mask",
    "apsmall": "AP_small",
    "f1lane": "f1_lane",
    "precisionlane": "precision_lane",
    "recalllane": "recall_lane",
    "absrel": "abs_rel",
    "rmse": "rmse",
    "delta1": "delta1",
    "d1all": "d1_all",
    "epedisp": "epe_disp",
    "bad3": "bad3",
    "epe": "epe",
    "flall": "fl_all",
    "jmean": "j_mean",
    "fmean": "f_mean",
    "jandf": "j_and_f",
    "ap3d": "ap_3d",
    "apbev": "ap_bev",
    "orientationscore": "orientation_score",
}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def _metric_lookup_key(metric: str) -> str:
    return "".join(char for char in metric.lower() if char.isalnum())


def _normalize_metric(metric: str) -> str:
    stripped = metric.strip()
    if not stripped:
        return ""
    key = _metric_lookup_key(stripped)
    if key in _METRIC_ALIAS_BY_KEY:
        return _METRIC_ALIAS_BY_KEY[key]
    for canonical in _CANONICAL_METRICS:
        if key == _metric_lookup_key(canonical):
            return canonical
    return stripped


def _append(
    findings: list[VerificationFinding],
    *,
    severity: str,
    code: str,
    path: str,
    message: str,
    suggested_fix: str | None = None,
) -> None:
    findings.append(
        VerificationFinding(
            severity=severity,
            code=code,
            path=path,
            message=message,
            suggested_fix=suggested_fix,
            source="verification-rules",
        )
    )


# AI-ANCHOR: verifier: baseline contract checks
def run_verification_checks(spec: Mapping[str, Any]) -> list[VerificationFinding]:
    findings: list[VerificationFinding] = []

    task = _as_mapping(spec.get("task"))
    objective = str(task.get("objective", "")).lower()
    task_type = normalize_task_type(task.get("type"))
    stages = [
        str(stage).strip().lower()
        for stage in _as_list(_as_mapping(spec.get("pipeline")).get("stages"))
    ]
    metrics = [
        _normalize_metric(str(metric))
        for metric in _as_list(_as_mapping(spec.get("quality")).get("metrics"))
        if str(metric).strip()
    ]
    modalities = [
        str(modality)
        for modality in _as_list(_as_mapping(spec.get("data")).get("modalities"))
    ]
    datasets = _as_list(_as_mapping(spec.get("data")).get("datasets"))
    pipeline = _as_mapping(spec.get("pipeline"))
    structured_outputs = _as_list(pipeline.get("structured_outputs"))
    metric_contracts = _as_list(_as_mapping(spec.get("quality")).get("metric_contracts"))
    deliverables = set(
        _as_list(_as_mapping(spec.get("deliverables")).get("required_artifacts"))
    )

    if not stages:
        _append(
            findings,
            severity="error",
            code="VRF_PIPELINE_EMPTY",
            path="pipeline.stages",
            message="pipeline.stages is empty",
            suggested_fix="Define pipeline stages from ingest to evaluate.",
        )
    else:
        seen: set[str] = set()
        duplicates: set[str] = set()
        for stage in stages:
            if stage in seen:
                duplicates.add(stage)
            seen.add(stage)
        for stage in sorted(duplicates):
            _append(
                findings,
                severity="warning",
                code="VRF_STAGE_DUPLICATE",
                path="pipeline.stages",
                message=f"stage '{stage}' appears multiple times",
                suggested_fix="Remove duplicate stages to keep flow deterministic.",
            )

    for required_stage in REQUIRED_STAGE_CHAIN:
        if required_stage not in stages:
            _append(
                findings,
                severity="error",
                code="VRF_STAGE_REQUIRED_MISSING",
                path="pipeline.stages",
                message=f"required stage '{required_stage}' is missing",
                suggested_fix="Include the required stage in pipeline.stages.",
            )

    if stages:
        for first, second in (("ingest", "preprocess"), ("preprocess", "evaluate")):
            if (
                first in stages
                and second in stages
                and stages.index(first) > stages.index(second)
            ):
                _append(
                    findings,
                    severity="error",
                    code="VRF_STAGE_ORDER_INVALID",
                    path="pipeline.stages",
                    message=f"stage '{first}' must appear before '{second}'",
                    suggested_fix="Reorder pipeline stages to maintain logical flow.",
                )

    if "tracking" in objective and "track" not in " ".join(stages):
        _append(
            findings,
            severity="warning",
            code="VRF_TRACKING_STAGE_MISSING",
            path="pipeline.stages",
            message="tracking objective is present but no tracking stage was found",
            suggested_fix="Add a tracking stage for tracking-focused tasks.",
        )

    if (
        "detection" in objective
        and task_type not in {"3d-detection", "lane-detection", "scene-text-spotting"}
        and not set(metrics).intersection(DETECTION_METRICS)
    ):
        _append(
            findings,
            severity="warning",
            code="VRF_DETECTION_METRIC_MISSING",
            path="quality.metrics",
            message="detection objective without a detection quality metric",
            suggested_fix="Include mAP/precision/recall for detection tasks.",
        )

    if "segmentation" in objective and not set(metrics).intersection(
        SEGMENTATION_METRICS
    ):
        _append(
            findings,
            severity="warning",
            code="VRF_SEGMENTATION_METRIC_MISSING",
            path="quality.metrics",
            message="segmentation objective without segmentation metrics",
            suggested_fix="Include IoU, mIoU, or Dice for segmentation tasks.",
        )

    if "tracking" in objective and not set(metrics).intersection(TRACKING_METRICS):
        _append(
            findings,
            severity="warning",
            code="VRF_TRACKING_METRIC_MISSING",
            path="quality.metrics",
            message="tracking objective without tracking metrics",
            suggested_fix="Include IDF1 or MOTA for tracking tasks.",
        )

    expected_metric_family = _TASK_METRIC_EXPECTATIONS.get(task_type)
    if expected_metric_family and not set(metrics).intersection(expected_metric_family):
        _append(
            findings,
            severity="warning",
            code="VRF_NATIVE_TASK_METRIC_MISSING",
            path="quality.metrics",
            message=(
                f"task.type '{task_type}' is present without its expected evaluator metric family"
            ),
            suggested_fix=(
                "Add benchmark-standard metrics for the declared task family."
            ),
        )

    if "latency_p95_ms" not in metrics:
        _append(
            findings,
            severity="warning",
            code="VRF_LATENCY_METRIC_MISSING",
            path="quality.metrics",
            message="latency_p95_ms metric is missing",
            suggested_fix="Add latency_p95_ms for production-readiness checks.",
        )

    for idx, modality in enumerate(modalities):
        if modality not in SUPPORTED_MODALITIES:
            _append(
                findings,
                severity="warning",
                code="VRF_MODALITY_UNSUPPORTED",
                path=f"data.modalities[{idx}]",
                message=f"unsupported modality '{modality}'",
                suggested_fix=f"Use supported modalities: {', '.join(sorted(SUPPORTED_MODALITIES))}",
            )

    if task_type in {
        "tracking",
        "optical-flow",
        "temporal-action-recognition",
        "video-object-segmentation",
    } and "video" not in modalities:
        _append(
            findings,
            severity="warning",
            code="VRF_VIDEO_MODALITY_RECOMMENDED",
            path="data.modalities",
            message=f"task.type '{task_type}' is usually declared over video inputs",
            suggested_fix="Use data.modalities: [video] when the task depends on frame-to-frame continuity.",
        )

    if task_type == "3d-detection" and "point-cloud" not in modalities:
        _append(
            findings,
            severity="warning",
            code="VRF_POINT_CLOUD_MODALITY_RECOMMENDED",
            path="data.modalities",
            message="task.type '3d-detection' is usually declared over point-cloud inputs",
            suggested_fix="Use data.modalities: [point-cloud] when the task depends on LiDAR or scan geometry.",
        )

    splits = {
        str(_as_mapping(dataset).get("split", "")).lower() for dataset in datasets
    }
    if "train" not in splits or "val" not in splits:
        _append(
            findings,
            severity="warning",
            code="VRF_DATA_SPLITS_INCOMPLETE",
            path="data.datasets",
            message="train/val split coverage is incomplete",
            suggested_fix="Provide at least train and val splits for benchmarkability.",
        )

    if "test_suite" not in deliverables:
        _append(
            findings,
            severity="error",
            code="VRF_DELIVERABLE_TEST_SUITE_MISSING",
            path="deliverables.required_artifacts",
            message="required deliverable 'test_suite' is missing",
            suggested_fix="Add test_suite to required artifacts.",
        )

    if "evaluation_report" not in deliverables:
        _append(
            findings,
            severity="error",
            code="VRF_DELIVERABLE_EVAL_REPORT_MISSING",
            path="deliverables.required_artifacts",
            message="required deliverable 'evaluation_report' is missing",
            suggested_fix="Add evaluation_report to required artifacts.",
        )

    if task_type in {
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
    }:
        if not structured_outputs:
            _append(
                findings,
                severity="error",
                code="VRF_STRUCTURED_OUTPUTS_REQUIRED",
                path="pipeline.structured_outputs",
                message=(
                    f"task.type '{task_type}' requires typed structured outputs"
                ),
                suggested_fix="Declare pipeline.structured_outputs with task-appropriate output families.",
            )
        if not metric_contracts:
            _append(
                findings,
                severity="error",
                code="VRF_METRIC_CONTRACTS_REQUIRED",
                path="quality.metric_contracts",
                message=f"task.type '{task_type}' requires typed metric contracts",
                suggested_fix="Declare quality.metric_contracts for primary and secondary evaluator semantics.",
            )

    expected_stage_tokens = _TASK_STAGE_HINTS.get(task_type, ())
    if expected_stage_tokens and not any(
        any(token in stage for token in expected_stage_tokens) for stage in stages
    ):
        _append(
            findings,
            severity="warning",
            code="VRF_NATIVE_STAGE_SIGNAL_WEAK",
            path="pipeline.stages",
            message=f"task.type '{task_type}' lacks an explicit task-family stage signal",
            suggested_fix="Use a stage name that makes the task-family operation explicit.",
        )

    if not any(
        stage
        in {
            "detect",
            "segment",
            "classify",
            "track",
            "estimate_pose",
            "spot_text",
            "segment_anomalies",
            "segment_instances",
            "detect_lanes",
            "estimate_depth",
            "estimate_disparity",
            "estimate_flow",
            "recognize_actions",
            "segment_video_objects",
            "detect_3d",
        }
        for stage in stages
    ):
        _append(
            findings,
            severity="warning",
            code="VRF_TASK_STAGE_ABSENT",
            path="pipeline.stages",
            message="no core CV task stage signal was found",
            suggested_fix="Add the core stage that matches the task objective.",
        )

    return findings

from __future__ import annotations

import re
from typing import Any


CANONICAL_TASK_TYPES = (
    "classification",
    "detection",
    "segmentation",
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
)

TASK_TYPE_NORMALIZATION_ORDER = (
    "video-object-segmentation",
    "3d-detection",
    "optical-flow",
    "stereo-disparity-estimation",
    "depth-estimation",
    "temporal-action-recognition",
    "lane-detection",
    "scene-text-spotting",
    "pose-estimation",
    "instance-segmentation",
    "anomaly-segmentation",
    "tracking",
    "segmentation",
    "detection",
    "classification",
)

_TASK_TYPE_ALIAS_MAP: dict[str, set[str]] = {
    "classification": {
        "classify",
        "classifier",
        "top1",
        "top5",
        "accuracy",
        "f1",
        "macro",
        "micro",
        "logit",
        "softmax",
        "inspection",
        "label",
    },
    "detection": {
        "detect",
        "detector",
        "bbox",
        "boxes",
        "yolo",
        "retinanet",
        "fasterrcnn",
        "map",
        "ap",
    },
    "segmentation": {
        "segment",
        "segmenter",
        "mask",
        "miou",
        "dice",
        "pixel",
        "auroc",
        "unet",
        "deeplab",
    },
    "tracking": {
        "track",
        "tracker",
        "trajectory",
        "trajectories",
        "mota",
        "idf1",
        "bytetrack",
        "deepsort",
        "reid",
        "identity",
        "switch",
    },
    "pose-estimation": {
        "pose",
        "keypoint",
        "keypoints",
        "joint",
        "joints",
        "skeleton",
        "hrnet",
        "oks",
        "pck",
        "pckh",
    },
    "scene-text-spotting": {
        "ocr",
        "text",
        "transcript",
        "transcripts",
        "spotting",
        "scene",
        "dbnet",
        "crnn",
        "hmean",
        "cer",
        "wer",
        "ned",
    },
    "anomaly-segmentation": {
        "anomaly",
        "anomalymask",
        "pixelauroc",
        "kolektor",
        "surfaceanomaly",
    },
    "instance-segmentation": {
        "instance",
        "maskrcnn",
        "apmask",
        "apsmall",
    },
    "lane-detection": {
        "lane",
        "lanes",
        "polyline",
        "polylines",
        "lanedetect",
        "laneatt",
        "clrnet",
        "culane",
        "tusimple",
        "f1lane",
        "precisionlane",
        "recalllane",
    },
    "depth-estimation": {
        "depth",
        "monocular",
        "absrel",
        "rmse",
        "delta1",
        "dpt",
        "monodepth",
        "depthanything",
    },
    "stereo-disparity-estimation": {
        "stereo",
        "disparity",
        "raftstereo",
        "psmnet",
        "gcnet",
        "d1all",
        "epedisp",
        "bad3",
    },
    "optical-flow": {
        "optical",
        "flow",
        "epe",
        "flall",
        "raft",
        "motion",
    },
    "temporal-action-recognition": {
        "temporalaction",
        "actionrecognition",
        "hmdb51",
        "x3d",
        "clipaction",
        "confidencetimeline",
    },
    "video-object-segmentation": {
        "vos",
        "xmem",
        "stm",
        "davis",
        "propagate",
        "propagation",
        "jandf",
        "jf",
        "jmean",
        "fmean",
    },
    "3d-detection": {
        "3d",
        "lidar",
        "pointcloud",
        "pointpillars",
        "pointpillar",
        "centerpoint",
        "ap3d",
        "apbev",
        "bev",
        "orientationscore",
    },
}
_COMPACT_CANONICAL_TASK_TYPES = {
    "".join(char for char in canonical if char.isalnum()): canonical
    for canonical in CANONICAL_TASK_TYPES
}

STRUCTURED_SEMANTICS_REQUIRED_TASK_TYPES = frozenset(
    {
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
    }
)

STRUCTURED_OUTPUT_FAMILIES_BY_TASK_TYPE = {
    "classification": frozenset({"class-scores"}),
    "detection": frozenset({"detections"}),
    "segmentation": frozenset({"semantic-mask", "instance-masks", "anomaly-mask"}),
    "tracking": frozenset({"track-trajectories"}),
    "pose-estimation": frozenset({"keypoints"}),
    "scene-text-spotting": frozenset({"text-regions", "text-transcripts"}),
    "anomaly-segmentation": frozenset({"anomaly-mask"}),
    "instance-segmentation": frozenset({"instance-masks"}),
    "lane-detection": frozenset({"lane-polylines"}),
    "depth-estimation": frozenset({"depth-map"}),
    "stereo-disparity-estimation": frozenset({"disparity-map"}),
    "optical-flow": frozenset({"flow-field"}),
    "temporal-action-recognition": frozenset({"class-scores"}),
    "video-object-segmentation": frozenset({"video-object-masks"}),
    "3d-detection": frozenset({"detections-3d"}),
}


def _tokenize(text: str) -> set[str]:
    return {token for token in re.split(r"[^a-z0-9]+", text.lower()) if token}


def normalize_task_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if text in CANONICAL_TASK_TYPES:
        return text
    compact = "".join(char for char in text if char.isalnum())
    if compact in _COMPACT_CANONICAL_TASK_TYPES:
        return _COMPACT_CANONICAL_TASK_TYPES[compact]
    tokens = _tokenize(text)
    for canonical in TASK_TYPE_NORMALIZATION_ORDER:
        aliases = _TASK_TYPE_ALIAS_MAP[canonical]
        if canonical in tokens or compact in aliases or bool(aliases & tokens):
            return canonical
    return ""


def task_type_alias_map_payload() -> dict[str, list[str]]:
    return {
        canonical: sorted(aliases)
        for canonical, aliases in sorted(_TASK_TYPE_ALIAS_MAP.items())
    }


def task_type_requires_structured_semantics(task_type: Any) -> bool:
    normalized = normalize_task_type(task_type)
    return normalized in STRUCTURED_SEMANTICS_REQUIRED_TASK_TYPES


def structured_output_families_for_task_type(task_type: Any) -> frozenset[str]:
    normalized = normalize_task_type(task_type)
    return STRUCTURED_OUTPUT_FAMILIES_BY_TASK_TYPE.get(normalized, frozenset())

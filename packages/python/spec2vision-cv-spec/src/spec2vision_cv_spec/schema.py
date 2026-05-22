from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# AI-ANCHOR: cv-spec: dataset layout contract
class DatasetLayoutContract(BaseModel):
    required_dirs: list[str] = Field(default_factory=list)
    required_files: list[str] = Field(default_factory=list)


# AI-ANCHOR: cv-spec: dataset contract
class DatasetContract(BaseModel):
    name: str
    dataset_id: str | None = None
    split: str
    path: str | None = None
    annotation_type: str | None = None
    expected_layout: DatasetLayoutContract | None = None
    expected_size: int | None = None
    known_issues: list[str] = Field(default_factory=list)
    quality_risks: list[str] = Field(default_factory=list)


# AI-ANCHOR: cv-spec: stage contract
class PipelineStage(BaseModel):
    stage: str
    input_type: str
    output_type: str
    success_criteria: list[str] = Field(default_factory=list)


class TaskContract(BaseModel):
    id: str
    title: str
    objective: str
    type: Literal[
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
    ]


class DomainContract(BaseModel):
    vertical: str
    constraints: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class DataContract(BaseModel):
    modalities: list[Literal["image", "video", "point-cloud"]] = Field(
        default_factory=list
    )
    datasets: list[DatasetContract] = Field(default_factory=list)


class StructuredOutputContract(BaseModel):
    name: str
    family: Literal[
        "class-scores",
        "detections",
        "detections-3d",
        "semantic-mask",
        "instance-masks",
        "anomaly-mask",
        "track-trajectories",
        "keypoints",
        "lane-polylines",
        "text-regions",
        "text-transcripts",
        "depth-map",
        "disparity-map",
        "flow-field",
        "video-object-masks",
    ]
    structure: Literal[
        "class-score-vector",
        "bbox-set",
        "box3d-set",
        "dense-raster",
        "instance-mask-set",
        "trajectory-set",
        "keypoint-set",
        "polyline-set",
        "text-region-set",
        "text-transcript-set",
        "dense-vector-field",
        "sequence-mask-set",
    ]
    temporal_scope: Literal["image", "frame", "clip", "sequence", "scan"]
    granularity: (
        Literal[
            "per-label",
            "per-box",
            "per-3d-box",
            "per-lane",
            "per-mask",
            "per-instance",
            "per-keypoint-set",
            "per-text-region",
            "per-pixel",
            "per-flow-vector",
            "per-sequence-object",
        ]
        | None
    ) = None


class PipelineContract(BaseModel):
    stages: list[str] = Field(default_factory=list)
    model_family: str | None = None
    output_contract: list[str] = Field(default_factory=list)
    structured_outputs: list[StructuredOutputContract] = Field(default_factory=list)


class MetricContract(BaseModel):
    name: str
    family: Literal[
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
    ]
    role: Literal["primary", "secondary"]
    direction: Literal["maximize", "minimize"]
    summary_scope: Literal["dataset", "frame", "clip", "sequence"] | None = None
    unit: str | None = None


class QualityContract(BaseModel):
    metrics: list[str] = Field(default_factory=list)
    business_metrics: list[str] = Field(default_factory=list)
    metric_contracts: list[MetricContract] = Field(default_factory=list)


class DeliverablesContract(BaseModel):
    required_artifacts: list[str] = Field(default_factory=list)


class CVSpecContract(BaseModel):
    version: Literal["cv-spec/v0.1"]
    task: TaskContract
    domain: DomainContract
    data: DataContract
    pipeline: PipelineContract
    quality: QualityContract
    deliverables: DeliverablesContract

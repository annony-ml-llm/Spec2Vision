from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spec2vision_verifier.findings import VerificationFinding


# AI-ANCHOR: verifier: meta-agent interface
def analyze_logic(
    spec_text: str, spec: Mapping[str, Any] | None = None
) -> list[VerificationFinding]:
    findings: list[VerificationFinding] = []
    spec_lower = spec_text.lower()

    if "segmentation" in spec_lower and "yolo" in spec_lower:
        findings.append(
            VerificationFinding(
                severity="warning",
                code="META_SEGMENTATION_YOLO_MISMATCH",
                path="pipeline.model_family",
                message="YOLO may be suboptimal for segmentation-first tasks",
                suggested_fix="Consider a segmentation-native architecture",
                source="verification-meta-agent",
            )
        )

    if "classification" in spec_lower and "track" in spec_lower:
        findings.append(
            VerificationFinding(
                severity="warning",
                code="META_CLASSIFICATION_TRACKING_MISMATCH",
                path="pipeline.stages",
                message="tracking appears in a classification-oriented task",
                suggested_fix="Confirm whether object tracking is truly required.",
                source="verification-meta-agent",
            )
        )

    if "point-cloud" in spec_lower and "yolo" in spec_lower:
        findings.append(
            VerificationFinding(
                severity="warning",
                code="META_POINTCLOUD_2D_MODEL_MISMATCH",
                path="pipeline.model_family",
                message="2D detector family referenced for point-cloud modality",
                suggested_fix="Use a 3D-native detector for point-cloud tasks.",
                source="verification-meta-agent",
            )
        )

    if "multi-camera" in spec_lower and "calibration" not in spec_lower:
        findings.append(
            VerificationFinding(
                severity="warning",
                code="META_MULTICAMERA_CALIBRATION_MISSING",
                path="domain.constraints",
                message="multi-camera setup detected without calibration constraints",
                suggested_fix="Add calibration constraints and synchronization assumptions.",
                source="verification-meta-agent",
            )
        )

    if "real-time" in spec_lower and "latency_p95_ms" not in spec_lower:
        findings.append(
            VerificationFinding(
                severity="error",
                code="META_REALTIME_LATENCY_MISSING",
                path="quality.metrics",
                message="real-time requirement without latency metric",
                suggested_fix="Add latency_p95_ms to quality metrics.",
                source="verification-meta-agent",
            )
        )

    if spec is not None:
        pipeline = spec.get("pipeline", {}) if isinstance(spec, Mapping) else {}
        stages = pipeline.get("stages", []) if isinstance(pipeline, Mapping) else []
        if isinstance(stages, list):
            stages_lower = {str(stage).lower() for stage in stages}
            if "detect" in stages_lower and "postprocess" not in stages_lower:
                findings.append(
                    VerificationFinding(
                        severity="info",
                        code="META_POSTPROCESS_RECOMMENDED",
                        path="pipeline.stages",
                        message="detection stage present without postprocess stage",
                        suggested_fix="Add postprocess to encode filtering and business rules.",
                        source="verification-meta-agent",
                    )
                )

    return findings

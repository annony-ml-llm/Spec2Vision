from __future__ import annotations

from spec2vision_cv_spec import (
    normalize_task_type,
    task_type_requires_structured_semantics,
)


def test_normalize_task_type_handles_native_metric_aliases() -> None:
    assert normalize_task_type("abs_rel") == "depth-estimation"
    assert normalize_task_type("fl_all") == "optical-flow"
    assert normalize_task_type("oks_ap") == "pose-estimation"
    assert normalize_task_type("hmean_det") == "scene-text-spotting"
    assert normalize_task_type("pixel_auroc") == "anomaly-segmentation"
    assert normalize_task_type("AP_mask") == "instance-segmentation"
    assert normalize_task_type("j_and_f") == "video-object-segmentation"
    assert normalize_task_type("f1_lane") == "lane-detection"
    assert normalize_task_type("d1_all") == "stereo-disparity-estimation"
    assert normalize_task_type("ap_3d") == "3d-detection"
    assert normalize_task_type("temporal action recognition") == "temporal-action-recognition"


def test_structured_semantics_requirement_flags_native_families() -> None:
    assert task_type_requires_structured_semantics("pose-estimation") is True
    assert task_type_requires_structured_semantics("scene-text-spotting") is True
    assert task_type_requires_structured_semantics("anomaly-segmentation") is True
    assert task_type_requires_structured_semantics("instance-segmentation") is True
    assert task_type_requires_structured_semantics("lane-detection") is True
    assert task_type_requires_structured_semantics("depth-estimation") is True
    assert task_type_requires_structured_semantics("stereo-disparity-estimation") is True
    assert task_type_requires_structured_semantics("optical-flow") is True
    assert task_type_requires_structured_semantics("temporal-action-recognition") is True
    assert task_type_requires_structured_semantics("video-object-segmentation") is True
    assert task_type_requires_structured_semantics("3d-detection") is True
    assert task_type_requires_structured_semantics("segmentation") is False

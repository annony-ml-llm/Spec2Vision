from __future__ import annotations

from spec2vision_cv_spec import evaluate_semantic_alignment_from_spec


def _normalized_spec() -> dict[str, object]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "paper-001",
            "title": "Aerial Small Object Detection",
            "objective": "Detect small vehicles in aerial imagery",
            "type": "detection",
        },
        "domain": {
            "vertical": "mobility",
            "constraints": ["image inference"],
        },
        "data": {
            "modalities": ["image"],
        },
    }


def test_semantic_alignment_from_spec_marks_aligned_output() -> None:
    result = evaluate_semantic_alignment_from_spec(
        normalized_spec=_normalized_spec(),
        generated_text=(
            "The detector processes aerial image tiles and detects vehicles. "
            "The image pipeline returns detections for small-object mobility cases."
        ),
    )

    assert result["status"] == "aligned"
    assert result["aligned"] is True
    assert result["anchor_source"] == "normalized_cv_spec"
    assert result["domain_requirement_relaxed"] in {True, False}


def test_semantic_alignment_from_spec_marks_misaligned_output() -> None:
    result = evaluate_semantic_alignment_from_spec(
        normalized_spec=_normalized_spec(),
        generated_text="Audio transcription pipeline with speech decoding outputs.",
    )

    assert result["status"] == "misaligned"
    assert result["aligned"] is False


def test_semantic_alignment_from_spec_handles_empty_output() -> None:
    result = evaluate_semantic_alignment_from_spec(
        normalized_spec=_normalized_spec(),
        generated_text="",
    )

    assert result["status"] == "unavailable"
    assert result["aligned"] is None


def test_semantic_alignment_relaxes_domain_requirement_when_objective_overlap_is_strong() -> (
    None
):
    result = evaluate_semantic_alignment_from_spec(
        normalized_spec=_normalized_spec(),
        generated_text=(
            "The aerial detector finds small vehicles and returns detections. "
            "Small-object vehicle detection runs on image tiles."
        ),
    )

    assert result["status"] == "aligned"
    assert result["aligned"] is True
    assert result["objective_overlap_ratio"] >= 0.5

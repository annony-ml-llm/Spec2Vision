from __future__ import annotations

import hashlib

from spec2vision_ctx import (
    ContextAssembler,
    ContextLayer,
    build_default_layers,
    sort_layers,
)


def _normalized_spec() -> dict[str, object]:
    return {
        "task": {
            "id": "task-context-001",
            "type": "detection",
            "title": "Context Determinism",
        },
        "domain": {
            "constraints": [
                "latency_ms <= 50",
                "map50 >= 0.7",
            ]
        },
        "data": {
            "datasets": [{"name": "demo", "split": "train"}],
            "modalities": ["image"],
        },
    }


def test_context_manifest_is_deterministic() -> None:
    assembler = ContextAssembler(max_chars_per_layer=4000, max_total_chars=20000)
    layers = build_default_layers(
        spec=_normalized_spec(),
        run_history=[{"run_id": "run-1", "status": "completed"}],
        failure_patterns=[{"code": "SCHEMA_MISMATCH", "count": 1}],
        role_instructions="You are the Architect role. Keep outputs deterministic.",
    )

    first = assembler.assemble_with_manifest(
        run_id="run-context-001",
        role="architect",
        prompt_template_id="prompts/architect.md",
        prompt_template_version="phase2-v1",
        layers=layers,
    )
    second = assembler.assemble_with_manifest(
        run_id="run-context-001",
        role="architect",
        prompt_template_id="prompts/architect.md",
        prompt_template_version="phase2-v1",
        layers=layers,
    )

    assert first.context_text == second.context_text
    assert first.context_manifest.model_dump(
        mode="json",
        by_alias=True,
        round_trip=True,
        exclude_computed_fields=True,
    ) == second.context_manifest.model_dump(
        mode="json",
        by_alias=True,
        round_trip=True,
        exclude_computed_fields=True,
    )
    assert [layer.layer_id for layer in first.context_manifest.layers] == [
        "task",
        "domain",
        "data",
        "history",
        "known_failure_patterns",
        "role_instructions",
    ]


def test_context_manifest_records_truncation_and_hash(tmp_path) -> None:
    assembler = ContextAssembler(max_chars_per_layer=64, max_total_chars=180)
    layers = build_default_layers(
        spec=_normalized_spec(),
        run_history=[
            {"run_id": f"run-{index}", "status": "failed"} for index in range(8)
        ],
        failure_patterns=[
            {"code": "TOOL_FAILURE", "message": "pytest missing"} for _ in range(8)
        ],
        role_instructions="ROLE_INSTRUCTIONS " * 30,
    )

    assembled = assembler.assemble_with_manifest(
        run_id="run-context-002",
        role="generator",
        prompt_template_id="prompts/generator.md",
        prompt_template_version="phase2-v1",
        layers=layers,
    )
    manifest = assembled.context_manifest
    assert len(assembled.context_text) <= manifest.max_total_chars
    assert manifest.total_char_count_after <= manifest.max_total_chars
    assert any(item.truncated for item in manifest.layers)
    expected_total_before = len(
        "\n\n".join(
            f"## {layer.name}\n{layer.content}" for layer in sort_layers(layers)
        )
    )
    assert manifest.total_char_count_before == expected_total_before
    for item in manifest.layers:
        assert item.char_count_after <= item.char_count_before
        assert item.truncated == (item.char_count_after < item.char_count_before)

    context_path = tmp_path / "context.txt"
    context_path.write_text(assembled.context_text, encoding="utf-8", newline="\n")
    expected_sha = hashlib.sha256(context_path.read_bytes()).hexdigest()
    assert manifest.context_sha256 == expected_sha


def test_assemble_matches_manifest_output_and_total_budget() -> None:
    assembler = ContextAssembler(max_chars_per_layer=20, max_total_chars=30)
    layers = [
        ContextLayer(name="task", priority=10, source="spec", content="A" * 20),
        ContextLayer(name="domain", priority=20, source="spec", content="B" * 20),
    ]
    direct_text = assembler.assemble(layers)
    assembled = assembler.assemble_with_manifest(
        run_id="run-context-003",
        role="architect",
        prompt_template_id="spec2vision.prompts.architect",
        prompt_template_version="1.0.0",
        layers=layers,
    )
    assert direct_text == assembled.context_text
    assert len(direct_text) <= 30

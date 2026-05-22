from __future__ import annotations

import json
import re

from spec2vision_agent_kit.prompts import (
    ROLE_PROMPT_TEMPLATES,
    render_role_prompt_with_manifest,
)


def _normalized_spec() -> dict[str, object]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-prompt-001",
            "type": "detection",
            "title": "Prompt Determinism",
        },
        "data": {
            "datasets": [{"name": "demo", "split": "train"}],
            "modalities": ["image"],
        },
    }


def test_role_prompt_rendering_is_deterministic() -> None:
    rendered_a = render_role_prompt_with_manifest(
        "architect",
        normalized_spec=_normalized_spec(),
        context="## task\n{...}",
        run_metadata={"run_id": "run-001", "task_id": "task-prompt-001", "round": 1},
        include_render_timestamp=False,
    )
    rendered_b = render_role_prompt_with_manifest(
        "architect",
        normalized_spec=_normalized_spec(),
        context="## task\n{...}",
        run_metadata={"run_id": "run-001", "task_id": "task-prompt-001", "round": 1},
        include_render_timestamp=False,
    )

    assert rendered_a.prompt_text == rendered_b.prompt_text
    assert rendered_a.prompt_manifest == rendered_b.prompt_manifest


def test_prompt_manifests_are_stable_and_parseable() -> None:
    semver_pattern = re.compile(r"^\d+\.\d+\.\d+$")
    for role in sorted(ROLE_PROMPT_TEMPLATES):
        rendered = render_role_prompt_with_manifest(
            role,
            normalized_spec=_normalized_spec(),
            context="deterministic context",
            run_metadata={
                "run_id": "run-parseable-001",
                "task_id": "task-prompt-001",
                "role": role,
            },
            include_render_timestamp=False,
        )
        manifest = rendered.prompt_manifest
        manifest_json = json.dumps(manifest, ensure_ascii=True, sort_keys=True)
        reparsed = json.loads(manifest_json)

        assert reparsed["template_id"] == ROLE_PROMPT_TEMPLATES[role].template_id
        assert semver_pattern.match(str(reparsed["version"]))
        assert len(str(reparsed["template_source_sha256"])) == 64
        assert len(str(reparsed["rendered_prompt_sha256"])) == 64

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from spec2vision_cv_spec import parse_cv_spec


def _resolve_repo_file(relative_path: str) -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / relative_path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"unable to resolve repository file: {relative_path}")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_normalized_spec_validates_against_frozen_json_schema() -> None:
    # AI-ANCHOR: cv-spec-tests: ensure normalized parser output satisfies frozen schema semantics.
    schema_path = _resolve_repo_file("specs/schema/cv-spec.schema.json")
    template_path = _resolve_repo_file(
        "specs/templates/spec2vision-task-template/spec.template.yaml"
    )
    schema = _load_json(schema_path)
    payload = template_path.read_text(encoding="utf-8")
    normalized = parse_cv_spec(payload, source_format="yaml")

    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(normalized), key=lambda item: item.json_path)
    assert errors == []


def test_all_task_specs_validate_against_frozen_json_schema() -> None:
    schema_path = _resolve_repo_file("specs/schema/cv-spec.schema.json")
    tasks_root = _resolve_repo_file("specs/tasks")
    schema = _load_json(schema_path)
    validator = jsonschema.Draft202012Validator(schema)

    spec_paths = sorted(tasks_root.glob("task-*/spec.yaml"))
    assert spec_paths, "expected at least one concrete task spec"

    # AI-ANCHOR: cv-spec-tests: concrete task corpus must remain schema-compatible.
    for spec_path in spec_paths:
        normalized = parse_cv_spec(spec_path.read_text(encoding="utf-8"), "yaml")
        errors = sorted(
            validator.iter_errors(normalized),
            key=lambda item: item.json_path,
        )
        assert errors == [], f"{spec_path} failed schema validation: {errors}"


def test_all_paper_task_specs_validate_against_frozen_json_schema() -> None:
    schema_path = _resolve_repo_file("specs/schema/cv-spec.schema.json")
    tasks_root = _resolve_repo_file("specs/tasks/paper")
    schema = _load_json(schema_path)
    validator = jsonschema.Draft202012Validator(schema)

    spec_paths = sorted(tasks_root.glob("paper-*/spec.yaml"))
    assert spec_paths, "expected paper task specs"

    # AI-ANCHOR: cv-spec-tests: the paper benchmark should remain schema-valid
    # as native task-family coverage expands beyond the original proxy suite.
    for spec_path in spec_paths:
        normalized = parse_cv_spec(spec_path.read_text(encoding="utf-8"), "yaml")
        errors = sorted(
            validator.iter_errors(normalized),
            key=lambda item: item.json_path,
        )
        assert errors == [], f"{spec_path} failed schema validation: {errors}"


def test_schema_allows_controlled_extension_fields_only() -> None:
    schema_path = _resolve_repo_file("specs/schema/cv-spec.schema.json")
    template_path = _resolve_repo_file(
        "specs/templates/spec2vision-task-template/spec.template.yaml"
    )
    schema = _load_json(schema_path)
    normalized = parse_cv_spec(template_path.read_text(encoding="utf-8"), "yaml")
    validator = jsonschema.Draft202012Validator(schema)

    with_extensions = json.loads(json.dumps(normalized))
    with_extensions["x-owner"] = "research-team"
    with_extensions["task"]["x-priority"] = "high"
    assert list(validator.iter_errors(with_extensions)) == []

    invalid = json.loads(json.dumps(normalized))
    invalid["task"]["owner"] = "missing-prefix"
    errors = list(validator.iter_errors(invalid))
    assert errors

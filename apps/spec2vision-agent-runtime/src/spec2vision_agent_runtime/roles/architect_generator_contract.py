from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

CANONICAL_GENERATOR_MODULE_ORDER: tuple[str, ...] = (
    "main",
    "data",
    "pipeline",
    "model",
    "eval",
    "train",
)

_ENTRYPOINT_HINTS = {
    "app",
    "controller",
    "entry",
    "entrypoint",
    "main",
    "orchestrator",
    "runner",
}
_DATA_HINTS = {
    "data",
    "dataloader",
    "dataset",
    "ingest",
    "input",
    "loader",
    "reader",
    "source",
}
_PIPELINE_HINTS = {
    "augment",
    "augmentation",
    "feature",
    "features",
    "normalize",
    "pipeline",
    "postprocess",
    "postprocessor",
    "preprocess",
    "preprocessor",
    "transform",
    "transforms",
}
_MODEL_HINTS = {
    "backbone",
    "classify",
    "classification",
    "classifier",
    "decoder",
    "detect",
    "detector",
    "encoder",
    "head",
    "infer",
    "inference",
    "model",
    "network",
    "predict",
    "segment",
    "segmentation",
    "segmenter",
    "track",
    "tracker",
    "tracking",
}
_EVAL_HINTS = {
    "eval",
    "evaluate",
    "evaluation",
    "evaluator",
    "metric",
    "metrics",
    "score",
    "scoring",
    "validate",
    "validation",
    "validator",
}
_TRAIN_HINTS = {
    "fit",
    "optim",
    "optimizer",
    "train",
    "trainer",
    "training",
}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def normalize_module_id(raw_id: str) -> str:
    lowered = str(raw_id).strip().lower()
    normalized = re.sub(r"[^a-z0-9_]+", "_", lowered).strip("_")
    return normalized


def _tokenize_module_id(module_id: str) -> list[str]:
    return [
        token
        for token in re.split(r"[^a-z0-9]+", normalize_module_id(module_id))
        if token
    ]


def canonical_generator_module_for_id(module_id: str) -> str | None:
    normalized = normalize_module_id(module_id)
    if not normalized:
        return None
    if normalized in {"entrypoint", "main"}:
        return "main"
    if normalized in {"data", "model", "pipeline", "eval", "train"}:
        return normalized

    tokens = _tokenize_module_id(normalized)
    if not tokens:
        return None

    # AI-ANCHOR: architect-generator-contract-priority-map: deterministic
    # precedence avoids ambiguous role->file assignments when a module id
    # contains hints for multiple canonical generator files.
    if any(token in _ENTRYPOINT_HINTS for token in tokens):
        return "main"
    if any(token in _DATA_HINTS for token in tokens):
        return "data"
    if any(token in _TRAIN_HINTS for token in tokens):
        return "train"
    if any(token in _EVAL_HINTS for token in tokens):
        return "eval"
    if any(token in _MODEL_HINTS for token in tokens):
        return "model"
    if any(token in _PIPELINE_HINTS for token in tokens):
        return "pipeline"
    return None


def _merge_unique_strings(items: list[str], additions: list[Any]) -> None:
    seen = set(items)
    for candidate in additions:
        value = str(candidate).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        items.append(value)


def compile_architect_generator_contract(
    *,
    task_id: str,
    spec_version: str,
    module_map: Mapping[str, Any],
    interfaces: Mapping[str, Any],
    fail_on_unmappable_modules: bool = True,
) -> dict[str, Any]:
    nodes = _as_list(module_map.get("nodes"))
    edges = _as_list(module_map.get("edges"))
    if not nodes:
        raise ValueError(
            "architect->generator contract compilation failed: module_map.nodes is empty"
        )

    module_aliases: dict[str, str] = {}
    unmappable_module_ids: list[str] = []
    node_descriptions: dict[str, list[str]] = {}
    source_node_ids: list[str] = []
    for node in nodes:
        mapping = _as_mapping(node)
        raw_id = normalize_module_id(str(mapping.get("id", "")))
        if not raw_id:
            continue
        source_node_ids.append(raw_id)
        mapped = canonical_generator_module_for_id(raw_id)
        if mapped is None:
            if raw_id not in unmappable_module_ids:
                unmappable_module_ids.append(raw_id)
            continue
        module_aliases[raw_id] = mapped
        description = str(mapping.get("description", "")).strip()
        if description:
            node_descriptions.setdefault(mapped, [])
            if description not in node_descriptions[mapped]:
                node_descriptions[mapped].append(description)

    contracts = _as_mapping(_as_mapping(interfaces).get("contracts"))
    unmappable_contract_modules: list[str] = []
    for contract_module in sorted(contracts):
        raw_id = normalize_module_id(contract_module)
        if not raw_id:
            continue
        if raw_id in module_aliases:
            continue
        mapped = canonical_generator_module_for_id(raw_id)
        if mapped is None:
            if raw_id not in unmappable_contract_modules:
                unmappable_contract_modules.append(raw_id)
            continue
        module_aliases[raw_id] = mapped

    if fail_on_unmappable_modules and (
        unmappable_module_ids or unmappable_contract_modules
    ):
        unresolved = sorted(set(unmappable_module_ids + unmappable_contract_modules))
        raise ValueError(
            "architect->generator contract compilation failed: unmappable module ids "
            f"{unresolved}"
        )

    include_train = "train" in set(module_aliases.values())
    canonical_modules = ["main", "data", "pipeline", "model", "eval"]
    if include_train:
        canonical_modules.append("train")

    canonical_nodes: list[dict[str, str]] = []
    for module_id in canonical_modules:
        description = "; ".join(node_descriptions.get(module_id, []))
        canonical_nodes.append(
            {
                "id": module_id,
                "kind": "module",
                "description": description,
            }
        )

    canonical_edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for edge in edges:
        mapping = _as_mapping(edge)
        src_raw = normalize_module_id(str(mapping.get("from", "")))
        dst_raw = normalize_module_id(str(mapping.get("to", "")))
        interface_name = str(mapping.get("interface", "")).strip()
        src = module_aliases.get(src_raw)
        dst = module_aliases.get(dst_raw)
        if src is None or dst is None:
            continue
        edge_key = (src, dst, interface_name)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        canonical_edges.append(
            {
                "from": src,
                "to": dst,
                "interface": interface_name,
            }
        )

    canonical_contracts: dict[str, dict[str, Any]] = {}
    for source_module, payload in sorted(contracts.items()):
        mapped_module = module_aliases.get(normalize_module_id(source_module))
        if mapped_module is None:
            continue
        contract_payload = _as_mapping(payload)
        canonical = canonical_contracts.setdefault(
            mapped_module,
            {"inputs": [], "outputs": [], "source_modules": []},
        )
        _merge_unique_strings(
            canonical["inputs"], _as_list(contract_payload.get("inputs"))
        )
        _merge_unique_strings(
            canonical["outputs"], _as_list(contract_payload.get("outputs"))
        )
        if source_module not in canonical["source_modules"]:
            canonical["source_modules"].append(source_module)

    llm_owned_paths = [
        f"generator/src/<project_name>/{module_id}.py"
        for module_id in canonical_modules
    ]
    remapped_aliases = {
        source: target
        for source, target in sorted(module_aliases.items())
        if source != target
    }

    return {
        "task_id": task_id,
        "spec_version": spec_version,
        "include_train": include_train,
        "source_module_ids": sorted(set(source_node_ids)),
        "module_aliases": dict(sorted(module_aliases.items())),
        "remapped_aliases": remapped_aliases,
        "unmappable_module_ids": sorted(set(unmappable_module_ids)),
        "unmappable_contract_modules": sorted(set(unmappable_contract_modules)),
        "canonical_modules": canonical_modules,
        "canonical_module_map": {
            "nodes": canonical_nodes,
            "edges": canonical_edges,
        },
        "canonical_interfaces": {"contracts": canonical_contracts},
        "generator_file_contract": {
            "required_python_modules": canonical_modules,
            "llm_owned_paths": llm_owned_paths,
        },
    }

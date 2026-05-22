from __future__ import annotations

import hashlib

from pydantic import BaseModel, Field

from spec2vision_ctx.budget import enforce_budget
from spec2vision_ctx.layers import ContextLayer, sort_layers


class ContextLayerManifest(BaseModel):
    layer_id: str
    char_count_before: int = Field(ge=0)
    char_count_after: int = Field(ge=0)
    truncated: bool = False


class ContextManifest(BaseModel):
    run_id: str
    role: str
    prompt_template_id: str
    prompt_template_version: str
    prompt_manifest_path: str | None = None
    layers: list[ContextLayerManifest]
    total_char_count_before: int = Field(ge=0)
    total_char_count_after: int = Field(ge=0)
    max_chars_per_layer: int = Field(ge=0)
    max_total_chars: int = Field(ge=0)
    context_sha256: str


class AssembledContext(BaseModel):
    context_text: str
    context_manifest: ContextManifest


# AI-ANCHOR: ctx: layered context assembler
class ContextAssembler:
    def __init__(
        self,
        *,
        max_chars_per_layer: int = 12000,
        max_total_chars: int = 48000,
    ) -> None:
        self._max_chars_per_layer = max_chars_per_layer
        self._max_total_chars = max_total_chars

    def assemble(self, layers: list[ContextLayer]) -> str:
        context_text, _, _, _ = self._assemble_layers(layers)
        return context_text

    def _assemble_layers(
        self,
        layers: list[ContextLayer],
    ) -> tuple[str, list[ContextLayerManifest], int, int]:
        # AI-ANCHOR: ctx: single deterministic assembly path keeps text and manifest counts consistent.
        ordered = sort_layers(layers)
        prepared: list[tuple[str, str, int, str, str]] = []
        for layer in ordered:
            per_layer_bounded = enforce_budget(layer.content, self._max_chars_per_layer)
            header = f"## {layer.name}\n"
            prepared.append(
                (
                    layer.name,
                    layer.content,
                    len(layer.content),
                    header,
                    f"{header}{per_layer_bounded}",
                )
            )

        total_before = len(
            "\n\n".join(
                f"{header}{raw_content}" for _, raw_content, _, header, _ in prepared
            )
        )
        final_sections: list[str] = []
        layer_manifest: list[ContextLayerManifest] = []
        used = 0

        for layer_id, _, before_count, header, section_text in prepared:
            sep_len = 0 if not final_sections else 2
            remaining_total = self._max_total_chars - used
            if remaining_total <= sep_len:
                layer_manifest.append(
                    ContextLayerManifest(
                        layer_id=layer_id,
                        char_count_before=before_count,
                        char_count_after=0,
                        truncated=(before_count > 0),
                    )
                )
                continue

            available_for_section = remaining_total - sep_len
            final_section = (
                section_text
                if len(section_text) <= available_for_section
                else enforce_budget(section_text, available_for_section)
            )
            if not final_section:
                layer_manifest.append(
                    ContextLayerManifest(
                        layer_id=layer_id,
                        char_count_before=before_count,
                        char_count_after=0,
                        truncated=(before_count > 0),
                    )
                )
                continue

            final_sections.append(final_section)
            used += sep_len + len(final_section)

            after_count = (
                len(final_section) - len(header)
                if final_section.startswith(header)
                else 0
            )
            layer_manifest.append(
                ContextLayerManifest(
                    layer_id=layer_id,
                    char_count_before=before_count,
                    char_count_after=after_count,
                    truncated=(after_count < before_count),
                )
            )

        context_text = "\n\n".join(final_sections)
        return context_text, layer_manifest, total_before, len(context_text)

    def assemble_with_manifest(
        self,
        *,
        run_id: str,
        role: str,
        prompt_template_id: str,
        prompt_template_version: str,
        layers: list[ContextLayer],
    ) -> AssembledContext:
        # AI-ANCHOR: ctx: deterministic manifest captures per-layer and total truncation effects.
        context_text, layer_manifest, total_before, total_after = self._assemble_layers(
            layers
        )
        context_sha = hashlib.sha256(context_text.encode("utf-8")).hexdigest()
        manifest = ContextManifest(
            run_id=run_id,
            role=role,
            prompt_template_id=prompt_template_id,
            prompt_template_version=prompt_template_version,
            layers=layer_manifest,
            total_char_count_before=total_before,
            total_char_count_after=total_after,
            max_chars_per_layer=self._max_chars_per_layer,
            max_total_chars=self._max_total_chars,
            context_sha256=context_sha,
        )
        return AssembledContext(context_text=context_text, context_manifest=manifest)

from __future__ import annotations


# AI-ANCHOR: ctx: budget policy helpers
def enforce_budget(
    text: str, max_chars: int, *, suffix: str = "\n...[truncated]"
) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[: max_chars - len(suffix)] + suffix


def enforce_total_budget(chunks: list[str], max_total_chars: int) -> list[str]:
    if max_total_chars <= 0:
        return []
    result: list[str] = []
    used = 0
    for chunk in chunks:
        if used >= max_total_chars:
            break
        remaining = max_total_chars - used
        bounded = enforce_budget(chunk, remaining)
        if not bounded:
            break
        result.append(bounded)
        used += len(bounded)
    return result

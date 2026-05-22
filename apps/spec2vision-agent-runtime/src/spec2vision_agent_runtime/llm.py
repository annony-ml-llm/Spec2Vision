from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib import error, request


_TRANSIENT_HTTP_CODES: set[int] = {408, 425, 429, 500, 502, 503, 504}
_DEFAULT_PROVIDER = "qwen"
_DEFAULT_RETRY_MAX_ATTEMPTS = 4
_DEFAULT_RETRY_BASE_DELAY_SECONDS = 1.0
_DEFAULT_RETRY_MAX_DELAY_SECONDS = 8.0
_DEFAULT_RETRY_JITTER_RATIO = 0.25
_ENDPOINT_PROVIDERS: set[str] = {"qwen", "glm", "gemma"}
_HF_LOCAL_PROVIDERS: set[str] = {"qwen"}
_STRUCTURED_OUTPUT_ROLES: set[str] = {
    "architect",
    "generator",
    "tester",
    "critic",
    "verification_meta",
}
_ROLE_TEMPERATURE_DEFAULTS: dict[str, float] = {
    "architect": 0.1,
    "generator": 0.0,
    "tester": 0.0,
    "verification_meta": 0.1,
}
_ROLE_TOP_P_DEFAULTS: dict[str, float] = {
    "architect": 0.9,
    "generator": 0.85,
    "tester": 0.85,
    "verification_meta": 0.9,
}
_RETRYABLE_ERROR_TOKENS: tuple[str, ...] = (
    "429",
    "5xx",
    "connection aborted",
    "connection failure",
    "connection refused",
    "connection reset",
    "gateway timeout",
    "overloaded",
    "rate limit",
    "reset by peer",
    "service unavailable",
    "temporary failure",
    "temporarily unavailable",
    "throttle",
    "throttl",
    "timeout",
    "timed out",
    "too many requests",
    "try again",
)
_NON_RETRYABLE_ERROR_TOKENS: tuple[str, ...] = (
    "api key",
    "authentication",
    "authorization",
    "bad request",
    "credential",
    "forbidden",
    "invalid request",
    "malformed",
    "model not found",
    "not configured",
    "permission",
    "schema",
    "unauthorized",
    "unsupported model",
    "wrong endpoint",
)


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _estimate_tokens(text: str, *, chars_per_token: int) -> int:
    if not text:
        return 0
    divisor = max(1, int(chars_per_token))
    return (len(text) + divisor - 1) // divisor


def _coerce_int(value: str | None, *, default: int) -> int:
    if value is None:
        return default
    stripped = value.strip()
    if not stripped:
        return default
    try:
        return int(stripped)
    except ValueError:
        return default


def _coerce_float(value: str | None, *, default: float) -> float:
    if value is None:
        return default
    stripped = value.strip()
    if not stripped:
        return default
    try:
        return float(stripped)
    except ValueError:
        return default


def _bounded_excerpt(text: str, *, max_chars: int = 300) -> str:
    candidate = text.strip()
    if len(candidate) <= max_chars:
        return candidate
    return f"{candidate[: max_chars - 3]}..."


def _coerce_seed(value: str | None) -> int | str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if stripped[0] == "-" and stripped[1:].isdigit():
        return int(stripped)
    if stripped.isdigit():
        return int(stripped)
    return stripped


def _render_prompt(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().lower() or "user"
        content = str(message.get("content", ""))
        lines.append(f"[{role}]")
        lines.append(content)
        lines.append("")
    return "\n".join(lines).strip()


def _normalize_messages(
    messages: Sequence[dict[str, str] | tuple[str, str]],
) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, tuple):
            if len(message) != 2:
                raise ValueError("tuple messages must be shaped as (role, content)")
            role, content = message
            normalized.append(
                {
                    "role": str(role).strip().lower() or "user",
                    "content": str(content),
                }
            )
            continue
        if not isinstance(message, dict):
            raise TypeError("messages must be list[dict[str, str] | tuple[str, str]]")
        role = str(message.get("role", "user")).strip().lower() or "user"
        content = str(message.get("content", ""))
        normalized.append({"role": role, "content": content})
    if not normalized:
        raise ValueError("messages must contain at least one message")
    return normalized


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        value = content.get("text")
        return "" if value is None else str(value)
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
                continue
            if isinstance(item, dict):
                item_type = str(item.get("type", "text")).strip().lower()
                if item_type == "text" and item.get("text") is not None:
                    chunks.append(str(item["text"]))
                    continue
                if item.get("content") is not None:
                    chunks.append(str(item["content"]))
        return "\n".join(chunk for chunk in chunks if chunk)
    return str(content)


def _extract_chat_completion_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if isinstance(message, dict):
        return _extract_text_from_content(message.get("content")).strip()
    if first.get("text") is not None:
        return str(first.get("text")).strip()
    return ""


def _usage_from_payload(payload: Any) -> LLMUsage | None:
    if not isinstance(payload, dict):
        return None
    prompt_tokens = payload.get("prompt_tokens")
    completion_tokens = payload.get("completion_tokens")
    total_tokens = payload.get("total_tokens")
    if not all(
        isinstance(item, int)
        for item in (prompt_tokens, completion_tokens, total_tokens)
    ):
        return None
    return LLMUsage(
        prompt_tokens=int(prompt_tokens),
        completion_tokens=int(completion_tokens),
        total_tokens=int(total_tokens),
        estimated=False,
    )


def _env_flag_enabled(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _normalize_role_name(metadata: Mapping[str, Any] | None) -> str:
    if metadata is None:
        return ""
    raw = metadata.get("role")
    if raw is None:
        return ""
    return str(raw).strip().lower()


def _coerce_response_format(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    response_type = str(value.get("type", "")).strip().lower()
    if response_type not in {"json_object", "json_schema"}:
        return None
    normalized: dict[str, Any] = {"type": response_type}
    if response_type == "json_schema":
        schema_payload = value.get("json_schema")
        if isinstance(schema_payload, Mapping):
            normalized["json_schema"] = dict(schema_payload)
    return normalized


class LLMClientError(RuntimeError):
    """Base LLM client error."""

    def __init__(
        self,
        message: str,
        *,
        retry_metadata: Mapping[str, Any] | None = None,
        call_record: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_metadata = {} if retry_metadata is None else dict(retry_metadata)
        self.call_record = {} if call_record is None else dict(call_record)


class LLMNotConfiguredError(LLMClientError):
    """Raised when provider/model transport is missing or unsupported."""


class LLMTransientError(LLMClientError):
    """Raised for transient provider faults that should be retried."""


@dataclass(frozen=True, slots=True)
class LLMUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "total_tokens": int(self.total_tokens),
            "estimated": bool(self.estimated),
        }


@dataclass(frozen=True, slots=True)
class LLMConfig:
    provider: str
    model: str
    base_url: str | None
    api_key: str | None
    transport: str | None
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | str | None
    timeout_seconds: float
    token_estimate_chars_per_token: int
    retry_max_attempts: int
    retry_base_delay_seconds: float
    retry_max_delay_seconds: float
    retry_jitter_ratio: float

    @classmethod
    def from_env(cls) -> LLMConfig:
        provider = (
            os.getenv("LLM_PROVIDER", _DEFAULT_PROVIDER).strip().lower()
            or _DEFAULT_PROVIDER
        )
        model = os.getenv("LLM_MODEL", "").strip()
        base_url = (
            os.getenv("LLM_BASE_URL", "").strip()
            or os.getenv("LLM_ENDPOINT", "").strip()
            or None
        )
        api_key = (
            os.getenv("LLM_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
            or None
        )
        transport = os.getenv("LLM_TRANSPORT", "").strip().lower() or None
        return cls(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            transport=transport,
            temperature=_coerce_float(os.getenv("TEMPERATURE"), default=0.2),
            top_p=_coerce_float(os.getenv("TOP_P"), default=0.95),
            max_tokens=max(1, _coerce_int(os.getenv("MAX_TOKENS"), default=1024)),
            seed=_coerce_seed(os.getenv("SEED")),
            timeout_seconds=max(
                1.0, _coerce_float(os.getenv("LLM_TIMEOUT_SECONDS"), default=120.0)
            ),
            token_estimate_chars_per_token=max(
                1, _coerce_int(os.getenv("TOKEN_ESTIMATE_CHARS_PER_TOKEN"), default=4)
            ),
            retry_max_attempts=max(
                1,
                _coerce_int(
                    os.getenv("LLM_RETRY_MAX_ATTEMPTS"),
                    default=_DEFAULT_RETRY_MAX_ATTEMPTS,
                ),
            ),
            retry_base_delay_seconds=max(
                0.0,
                _coerce_float(
                    os.getenv("LLM_RETRY_BASE_DELAY_SECONDS"),
                    default=_DEFAULT_RETRY_BASE_DELAY_SECONDS,
                ),
            ),
            retry_max_delay_seconds=max(
                0.0,
                _coerce_float(
                    os.getenv("LLM_RETRY_MAX_DELAY_SECONDS"),
                    default=_DEFAULT_RETRY_MAX_DELAY_SECONDS,
                ),
            ),
            retry_jitter_ratio=max(
                0.0,
                _coerce_float(
                    os.getenv("LLM_RETRY_JITTER_RATIO"),
                    default=_DEFAULT_RETRY_JITTER_RATIO,
                ),
            ),
        )

    def snapshot(self) -> dict[str, Any]:
        # AI-ANCHOR: runtime-llm: per-run snapshots exclude secrets but preserve decoding settings for reproducibility.
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "transport": self.transport,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "timeout_seconds": self.timeout_seconds,
            "api_key_configured": bool(self.api_key),
            "token_estimate_chars_per_token": self.token_estimate_chars_per_token,
            "retry_max_attempts": self.retry_max_attempts,
            "retry_base_delay_seconds": self.retry_base_delay_seconds,
            "retry_max_delay_seconds": self.retry_max_delay_seconds,
            "retry_jitter_ratio": self.retry_jitter_ratio,
        }


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    usage: LLMUsage
    latency_ms: float
    provider: str
    model: str
    transport: str
    call_record: dict[str, Any]


def llm_retry_summary_from_call_record(
    call_record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    retry_payload = (
        call_record.get("retry", {}) if isinstance(call_record, Mapping) else {}
    )
    retry_mapping = retry_payload if isinstance(retry_payload, Mapping) else {}
    delay_schedule_raw = retry_mapping.get("delay_schedule_seconds", [])
    delay_schedule = (
        [float(item) for item in delay_schedule_raw if isinstance(item, int | float)]
        if isinstance(delay_schedule_raw, list)
        else []
    )
    return {
        "llm_retry_attempts": int(retry_mapping.get("retry_attempts") or 0),
        "llm_retryable": bool(retry_mapping.get("retryable") or False),
        "llm_retry_exhausted": bool(retry_mapping.get("retry_exhausted") or False),
        "llm_succeeded_after_retry": bool(
            retry_mapping.get("succeeded_after_retry") or False
        ),
        "llm_failure_classification": str(
            retry_mapping.get("failure_classification") or "none"
        ),
        "llm_last_error_type": str(retry_mapping.get("last_error_type") or ""),
        "llm_last_error_message_excerpt": str(
            retry_mapping.get("last_error_message_excerpt") or ""
        ),
        "llm_retry_delay_schedule_used": delay_schedule,
    }


def aggregate_llm_retry_summary_from_responses(
    responses: Sequence[LLMResponse],
) -> dict[str, Any]:
    if not responses:
        return llm_retry_summary_from_call_record({})
    retry_attempts = 0
    retryable = False
    retry_exhausted = False
    succeeded_after_retry = False
    failure_classification = "none"
    last_error_type = ""
    last_error_message_excerpt = ""
    delay_schedule: list[float] = []
    for response in responses:
        summary = llm_retry_summary_from_call_record(response.call_record)
        retry_attempts += int(summary["llm_retry_attempts"])
        retryable = retryable or bool(summary["llm_retryable"])
        retry_exhausted = retry_exhausted or bool(summary["llm_retry_exhausted"])
        succeeded_after_retry = succeeded_after_retry or bool(
            summary["llm_succeeded_after_retry"]
        )
        if summary["llm_failure_classification"] != "none":
            failure_classification = str(summary["llm_failure_classification"])
        if summary["llm_last_error_type"]:
            last_error_type = str(summary["llm_last_error_type"])
        if summary["llm_last_error_message_excerpt"]:
            last_error_message_excerpt = str(summary["llm_last_error_message_excerpt"])
        delay_schedule.extend(
            float(item) for item in summary["llm_retry_delay_schedule_used"]
        )
    return {
        "llm_retry_attempts": retry_attempts,
        "llm_retryable": retryable,
        "llm_retry_exhausted": retry_exhausted,
        "llm_succeeded_after_retry": succeeded_after_retry,
        "llm_failure_classification": failure_classification,
        "llm_last_error_type": last_error_type,
        "llm_last_error_message_excerpt": last_error_message_excerpt,
        "llm_retry_delay_schedule_used": delay_schedule,
    }


def _root_error(exc: BaseException) -> BaseException:
    return exc.__cause__ if exc.__cause__ is not None else exc


def _error_type_name(exc: BaseException) -> str:
    return type(_root_error(exc)).__name__


def _retryable_error_message(exc: BaseException) -> str:
    parts = [str(exc)]
    cause = exc.__cause__
    if cause is not None and str(cause):
        parts.append(str(cause))
    return " | ".join(part for part in parts if part)


def _is_retryable_llm_error(exc: BaseException) -> bool:
    if isinstance(exc, LLMTransientError):
        return True
    if isinstance(exc, LLMNotConfiguredError):
        return False
    normalized = _retryable_error_message(exc).strip().lower()
    if any(token in normalized for token in _NON_RETRYABLE_ERROR_TOKENS):
        return False
    return any(token in normalized for token in _RETRYABLE_ERROR_TOKENS)


def _retry_delay_seconds(*, config: LLMConfig, retry_index: int) -> float:
    base_delay = float(config.retry_base_delay_seconds) * float(2**retry_index)
    capped_delay = min(base_delay, float(config.retry_max_delay_seconds))
    jitter = capped_delay * float(config.retry_jitter_ratio) * random.random()
    return round(capped_delay + jitter, 6)


class LLMClient:
    # AI-ANCHOR: runtime-llm: single boundary for all LLM provider calls and telemetry capture.
    def __init__(self, config: LLMConfig | None = None) -> None:
        self._config = config or LLMConfig.from_env()
        self._hf_model: Any | None = None
        self._hf_tokenizer: Any | None = None

    @property
    def config(self) -> LLMConfig:
        return self._config

    @property
    def config_snapshot(self) -> dict[str, Any]:
        return self._config.snapshot()

    def _resolve_transport(self) -> str:
        configured = self._config.transport
        if configured in {"vllm", "openai_compat", "endpoint"}:
            if not self._config.base_url:
                raise LLMNotConfiguredError(
                    "LLM_TRANSPORT requires LLM_BASE_URL/LLM_ENDPOINT to be set."
                )
            return "openai_compat"
        if configured in {"local", "hf", "transformers"}:
            return "hf_local"
        if self._config.base_url:
            return "openai_compat"
        return "hf_local"

    def _resolve_decoding_settings(
        self,
        *,
        metadata: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        role = _normalize_role_name(metadata)
        role_env_key = role.upper().replace("-", "_") if role else ""
        temperature = float(self._config.temperature)
        top_p = float(self._config.top_p)
        max_tokens = int(self._config.max_tokens)
        seed = self._config.seed

        if role in _ROLE_TEMPERATURE_DEFAULTS:
            temperature = float(min(temperature, _ROLE_TEMPERATURE_DEFAULTS[role]))
        if role in _ROLE_TOP_P_DEFAULTS:
            top_p = float(min(top_p, _ROLE_TOP_P_DEFAULTS[role]))

        if role_env_key:
            temperature = _coerce_float(
                os.getenv(f"TEMPERATURE_{role_env_key}"),
                default=temperature,
            )
            top_p = _coerce_float(
                os.getenv(f"TOP_P_{role_env_key}"),
                default=top_p,
            )
            max_tokens = max(
                1,
                _coerce_int(
                    os.getenv(f"MAX_TOKENS_{role_env_key}"),
                    default=max_tokens,
                ),
            )
            role_seed = _coerce_seed(os.getenv(f"SEED_{role_env_key}"))
            if role_seed is not None:
                seed = role_seed

        explicit_response_format = _coerce_response_format(
            metadata.get("response_format") if metadata is not None else None
        )
        response_format: dict[str, Any] | None = explicit_response_format
        if (
            response_format is None
            and role in _STRUCTURED_OUTPUT_ROLES
            and _env_flag_enabled("LLM_ENABLE_STRUCTURED_OUTPUT", default=True)
        ):
            # AI-ANCHOR: runtime-llm-structured-output: request provider-native JSON object mode for schema-heavy roles to reduce malformed payloads before role-level repair fallback.
            response_format = {"type": "json_object"}

        return {
            "role": role,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
            "response_format": response_format,
        }

    def _complete_once(
        self,
        messages: list[dict[str, str]],
        *,
        decoding: Mapping[str, Any],
    ) -> tuple[str, LLMUsage | None, dict[str, Any], str]:
        try:
            provider = self._config.provider.strip().lower() or _DEFAULT_PROVIDER
            if provider not in _ENDPOINT_PROVIDERS:
                raise LLMNotConfiguredError(
                    f"LLM provider '{provider}' is not configured. "
                    f"Phase 2 supports providers: {', '.join(sorted(_ENDPOINT_PROVIDERS))}."
                )
            if not self._config.model.strip():
                raise LLMNotConfiguredError(
                    "LLM_MODEL is required for configured LLM provider."
                )

            transport = self._resolve_transport()
            # AI-ANCHOR: runtime-llm-provider-routing: keep a single deterministic
            # provider/transport matrix so endpoint providers (qwen/glm) share one
            # OpenAI-compatible call path while HF local remains qwen-only.
            if transport == "openai_compat":
                response_text, usage, raw_response = (
                    self._complete_openai_compat_endpoint(
                        messages,
                        decoding=decoding,
                    )
                )
                return response_text, usage, raw_response, transport
            if transport == "hf_local":
                if provider not in _HF_LOCAL_PROVIDERS:
                    raise LLMNotConfiguredError(
                        f"LLM provider '{provider}' does not support hf_local transport. "
                        "Set LLM_BASE_URL/LLM_ENDPOINT for openai_compat transport."
                    )
                response_text, usage, raw_response = self._complete_qwen_local_hf(
                    messages,
                    decoding=decoding,
                )
                return response_text, usage, raw_response, transport
            raise LLMNotConfiguredError(
                f"unsupported LLM transport resolved: {transport}"
            )
        except LLMClientError:
            raise
        except Exception as exc:  # noqa: BLE001
            wrapped_cls = (
                LLMTransientError if _is_retryable_llm_error(exc) else LLMClientError
            )
            raise wrapped_cls(f"unexpected LLM client failure: {exc}") from exc

    def _build_retry_payload(
        self,
        *,
        attempts_used: int,
        retry_events: list[dict[str, Any]],
        retry_delays: list[float],
        succeeded: bool,
    ) -> dict[str, Any]:
        last_failure = retry_events[-1] if retry_events else {}
        retryable = bool(last_failure.get("retryable") or False)
        succeeded_after_retry = succeeded and bool(retry_events)
        failure_classification = (
            "recovered_after_retry"
            if succeeded_after_retry
            else (
                "retry_exhausted"
                if retryable and retry_events
                else ("non_retryable" if retry_events else "none")
            )
        )
        attempt_history = [*retry_events]
        if succeeded:
            attempt_history.append(
                {
                    "attempt_number": attempts_used,
                    "status": "success",
                    "retryable": False,
                }
            )
        return {
            "max_attempts": int(self._config.retry_max_attempts),
            "attempts_used": attempts_used,
            "retry_attempts": max(0, attempts_used - 1),
            "retryable": retryable or succeeded_after_retry,
            "retry_exhausted": bool(retryable and not succeeded),
            "succeeded_after_retry": succeeded_after_retry,
            "failure_classification": failure_classification,
            "last_error_type": str(last_failure.get("error_type") or ""),
            "last_error_message_excerpt": str(
                last_failure.get("error_message_excerpt") or ""
            ),
            "delay_schedule_seconds": [float(item) for item in retry_delays],
            "attempt_history": attempt_history,
            "policy": {
                "base_delay_seconds": float(self._config.retry_base_delay_seconds),
                "max_delay_seconds": float(self._config.retry_max_delay_seconds),
                "jitter_ratio": float(self._config.retry_jitter_ratio),
            },
        }

    def _build_call_record(
        self,
        *,
        transport: str,
        started_at: str,
        ended_at: str,
        latency_ms: float,
        messages: list[dict[str, str]],
        rendered_prompt: str,
        decoding: Mapping[str, Any],
        response_text: str,
        usage: LLMUsage,
        metadata_payload: Mapping[str, Any],
        raw_response: Mapping[str, Any],
        error_text: str | None,
        retry_payload: Mapping[str, Any],
        status: str,
    ) -> dict[str, Any]:
        return {
            "provider": self._config.provider,
            "model": self._config.model,
            "transport": transport,
            "status": status,
            "started_at": started_at,
            "ended_at": ended_at,
            "latency_ms": latency_ms,
            "messages": messages,
            "rendered_prompt": rendered_prompt,
            "decoding_params": dict(decoding),
            "response_text": response_text,
            "usage": usage.to_dict(),
            "metadata": dict(metadata_payload),
            "raw_response": dict(raw_response),
            "error": error_text,
            "retry": dict(retry_payload),
        }

    def complete(
        self,
        *,
        messages: Sequence[dict[str, str] | tuple[str, str]],
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        metadata_payload = {} if metadata is None else dict(metadata)
        normalized_messages = _normalize_messages(messages)
        rendered_prompt = _render_prompt(normalized_messages)
        decoding = self._resolve_decoding_settings(metadata=metadata_payload)
        retry_events: list[dict[str, Any]] = []
        retry_delays: list[float] = []

        # AI-ANCHOR: runtime-llm-transient-retry: retry only transient provider
        # availability failures with bounded exponential backoff and jitter while
        # preserving machine-readable retry history for both successes and failures.
        for attempt_number in range(
            1, max(1, int(self._config.retry_max_attempts)) + 1
        ):
            started_at = _utc_now_iso()
            start_perf = time.perf_counter()
            response_text = ""
            usage: LLMUsage | None = None
            transport = "unknown"
            raw_response: dict[str, Any] = {}
            error_text: str | None = None

            try:
                response_text, usage, raw_response, transport = self._complete_once(
                    normalized_messages,
                    decoding=decoding,
                )
            except LLMClientError as exc:
                end_perf = time.perf_counter()
                ended_at = _utc_now_iso()
                latency_ms = (end_perf - start_perf) * 1000
                retryable = _is_retryable_llm_error(exc)
                error_text = (
                    _bounded_excerpt(
                        _retryable_error_message(exc),
                        max_chars=600,
                    )
                    or type(exc).__name__
                )
                retry_events.append(
                    {
                        "attempt_number": attempt_number,
                        "status": "failed",
                        "retryable": retryable,
                        "error_type": _error_type_name(exc),
                        "error_message_excerpt": error_text,
                        "latency_ms": latency_ms,
                        "transport": transport,
                    }
                )
                if retryable and attempt_number < int(self._config.retry_max_attempts):
                    delay_seconds = _retry_delay_seconds(
                        config=self._config,
                        retry_index=attempt_number - 1,
                    )
                    retry_delays.append(delay_seconds)
                    time.sleep(delay_seconds)
                    continue

                failure_usage = LLMUsage(
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    estimated=False,
                )
                retry_payload = self._build_retry_payload(
                    attempts_used=attempt_number,
                    retry_events=retry_events,
                    retry_delays=retry_delays,
                    succeeded=False,
                )
                call_record = self._build_call_record(
                    transport=transport,
                    started_at=started_at,
                    ended_at=ended_at,
                    latency_ms=latency_ms,
                    messages=normalized_messages,
                    rendered_prompt=rendered_prompt,
                    decoding=decoding,
                    response_text="",
                    usage=failure_usage,
                    metadata_payload=metadata_payload,
                    raw_response=raw_response,
                    error_text=error_text,
                    retry_payload=retry_payload,
                    status="failed",
                )
                failure_label = (
                    "retryable LLM call failed after exhausting retries"
                    if bool(retry_payload["retry_exhausted"])
                    else "non-retryable LLM call failed"
                )
                error_cls = (
                    type(exc)
                    if not retryable and isinstance(exc, LLMClientError)
                    else LLMClientError
                )
                raise error_cls(
                    f"{failure_label}: {error_text}",
                    retry_metadata=retry_payload,
                    call_record=call_record,
                ) from exc
            end_perf = time.perf_counter()
            ended_at = _utc_now_iso()
            latency_ms = (end_perf - start_perf) * 1000

            if usage is None:
                prompt_tokens = _estimate_tokens(
                    rendered_prompt,
                    chars_per_token=self._config.token_estimate_chars_per_token,
                )
                completion_tokens = _estimate_tokens(
                    response_text,
                    chars_per_token=self._config.token_estimate_chars_per_token,
                )
                usage = LLMUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    estimated=True,
                )

            retry_payload = self._build_retry_payload(
                attempts_used=attempt_number,
                retry_events=retry_events,
                retry_delays=retry_delays,
                succeeded=True,
            )
            call_record = self._build_call_record(
                transport=transport,
                started_at=started_at,
                ended_at=ended_at,
                latency_ms=latency_ms,
                messages=normalized_messages,
                rendered_prompt=rendered_prompt,
                decoding=decoding,
                response_text=response_text,
                usage=usage,
                metadata_payload=metadata_payload,
                raw_response=raw_response,
                error_text=None,
                retry_payload=retry_payload,
                status="succeeded",
            )
            return LLMResponse(
                text=response_text,
                usage=usage,
                latency_ms=latency_ms,
                provider=self._config.provider,
                model=self._config.model,
                transport=transport,
                call_record=call_record,
            )

        raise LLMClientError("LLM retry loop terminated unexpectedly")

    def _complete_openai_compat_endpoint(
        self,
        messages: list[dict[str, str]],
        *,
        decoding: Mapping[str, Any],
    ) -> tuple[str, LLMUsage | None, dict[str, Any]]:
        if not self._config.base_url:
            raise LLMNotConfiguredError(
                "openai_compat transport requires LLM_BASE_URL/LLM_ENDPOINT."
            )
        # AI-ANCHOR: runtime-llm-openai-compat: endpoint providers use one
        # canonical /chat/completions HTTP contract for deterministic telemetry.
        endpoint = f"{self._config.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": float(decoding["temperature"]),
            "top_p": float(decoding["top_p"]),
            "max_tokens": int(decoding["max_tokens"]),
            "stream": False,
        }
        if decoding.get("seed") is not None:
            payload["seed"] = decoding["seed"]
        response_format = decoding.get("response_format")
        if isinstance(response_format, Mapping):
            payload["response_format"] = dict(response_format)
        req = request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **(
                    {}
                    if not self._config.api_key
                    else {"Authorization": f"Bearer {self._config.api_key}"}
                ),
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self._config.timeout_seconds) as response:  # noqa: S310
                body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            if int(exc.code) in _TRANSIENT_HTTP_CODES:
                raise LLMTransientError(
                    f"transient endpoint error {exc.code}: {details}"
                ) from exc
            raise LLMClientError(f"endpoint error {exc.code}: {details}") from exc
        except error.URLError as exc:
            raise LLMTransientError(f"endpoint connection failure: {exc}") from exc
        except TimeoutError as exc:
            raise LLMTransientError(f"endpoint timeout: {exc}") from exc
        except OSError as exc:
            if _is_retryable_llm_error(exc):
                raise LLMTransientError(f"endpoint transport failure: {exc}") from exc
            raise LLMClientError(f"endpoint transport failure: {exc}") from exc

        try:
            response_payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMClientError("endpoint returned non-JSON response") from exc
        if not isinstance(response_payload, dict):
            raise LLMClientError("endpoint response must be JSON object")
        text = _extract_chat_completion_text(response_payload)
        if not text:
            raise LLMClientError("endpoint response missing completion text")
        usage = _usage_from_payload(response_payload.get("usage"))
        return text, usage, response_payload

    def _complete_qwen_local_hf(
        self,
        messages: list[dict[str, str]],
        *,
        decoding: Mapping[str, Any],
    ) -> tuple[str, LLMUsage | None, dict[str, Any]]:
        try:
            # AI-ANCHOR: runtime-llm-optional-deps: local HF backend resolves heavy optional deps dynamically to keep static type/lint checks independent from runtime extras.
            import importlib

            torch_module = importlib.import_module("torch")
            transformers_module = importlib.import_module("transformers")
            AutoModelForCausalLM = getattr(
                transformers_module,
                "AutoModelForCausalLM",
            )
            AutoTokenizer = getattr(transformers_module, "AutoTokenizer")
        except Exception as exc:  # noqa: BLE001
            raise LLMNotConfiguredError(
                "local qwen requires installed 'transformers' and 'torch' packages."
            ) from exc

        if self._hf_model is None or self._hf_tokenizer is None:
            try:
                # AI-ANCHOR: runtime-llm: local transformers fallback enables offline qwen runs when endpoint is unavailable.
                self._hf_tokenizer = AutoTokenizer.from_pretrained(
                    self._config.model,
                    trust_remote_code=True,
                )
                self._hf_model = AutoModelForCausalLM.from_pretrained(
                    self._config.model,
                    trust_remote_code=True,
                )
                self._hf_model.eval()
            except Exception as exc:  # noqa: BLE001
                raise LLMNotConfiguredError(
                    f"failed to load local model '{self._config.model}': {exc}"
                ) from exc

        tokenizer = self._hf_tokenizer
        model = self._hf_model
        if tokenizer is None or model is None:
            raise LLMClientError("local model/tokenizer not initialized")

        if hasattr(tokenizer, "apply_chat_template"):
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                prompt_text = _render_prompt(messages)
        else:
            prompt_text = _render_prompt(messages)

        inputs = tokenizer(prompt_text, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        if isinstance(decoding.get("seed"), int):
            torch_module.manual_seed(int(decoding["seed"]))
            if torch_module.cuda.is_available():
                torch_module.cuda.manual_seed_all(int(decoding["seed"]))

        temperature = float(decoding["temperature"])
        top_p = float(decoding["top_p"])
        max_tokens = int(decoding["max_tokens"])
        do_sample = temperature > 0.0
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = top_p

        with torch_module.no_grad():
            generated = model.generate(**inputs, **generation_kwargs)
        prompt_length = int(inputs["input_ids"].shape[-1])
        generated_tokens = generated[0][prompt_length:]
        text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        if not text:
            text = tokenizer.decode(generated[0], skip_special_tokens=True).strip()

        completion_tokens = int(generated_tokens.shape[-1])
        usage = LLMUsage(
            prompt_tokens=prompt_length,
            completion_tokens=completion_tokens,
            total_tokens=prompt_length + completion_tokens,
            estimated=False,
        )
        return text, usage, {"transport": "hf_local", "prompt_chars": len(prompt_text)}

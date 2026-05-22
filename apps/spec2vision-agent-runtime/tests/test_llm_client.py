from __future__ import annotations

import io
import json
from typing import Any

import pytest

from spec2vision_agent_runtime.llm import (
    LLMClient,
    LLMConfig,
    LLMClientError,
    LLMNotConfiguredError,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload, ensure_ascii=True).encode("utf-8")

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


def _config(
    *,
    provider: str,
    model: str,
    base_url: str | None,
    transport: str | None = None,
) -> LLMConfig:
    return LLMConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key="test-key",
        transport=transport,
        temperature=0.2,
        top_p=0.95,
        max_tokens=64,
        seed=7,
        timeout_seconds=5.0,
        token_estimate_chars_per_token=4,
        retry_max_attempts=4,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=8.0,
        retry_jitter_ratio=0.25,
    )


def test_complete_glm_endpoint_uses_openai_compat_transport(monkeypatch) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    captured: dict[str, Any] = {}
    response_payload = {
        "choices": [{"message": {"content": "short test poem"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(req.headers)
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse(response_payload)

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    client = LLMClient(
        _config(
            provider="glm",
            model="glm47",
            base_url="https://example.invalid/v1",
            transport=None,
        )
    )

    response = client.complete(messages=[{"role": "user", "content": "write a poem"}])

    assert response.transport == "openai_compat"
    assert response.provider == "glm"
    assert response.model == "glm47"
    assert response.text == "short test poem"
    assert response.usage.estimated is False
    assert response.usage.total_tokens == 18
    assert captured["url"] == "https://example.invalid/v1/chat/completions"
    assert captured["timeout"] == 5.0
    assert captured["payload"]["model"] == "glm47"
    assert captured["payload"]["messages"] == [
        {"role": "user", "content": "write a poem"}
    ]
    assert captured["payload"]["seed"] == 7
    assert "Bearer test-key" in captured["headers"].get("Authorization", "")


def test_complete_generator_role_uses_deterministic_decoding_and_json_mode(
    monkeypatch,
) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    captured: dict[str, Any] = {}
    response_payload = {
        "choices": [{"message": {"content": '{"ok": true}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
    }

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        captured["timeout"] = timeout
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse(response_payload)

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    client = LLMClient(
        _config(
            provider="glm",
            model="glm47",
            base_url="https://example.invalid/v1",
            transport=None,
        )
    )

    response = client.complete(
        messages=[{"role": "user", "content": "emit json"}],
        metadata={"role": "generator"},
    )

    assert response.transport == "openai_compat"
    assert captured["payload"]["temperature"] == 0.0
    assert captured["payload"]["top_p"] == 0.85
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert response.call_record["decoding_params"]["role"] == "generator"
    assert response.call_record["decoding_params"]["response_format"] == {
        "type": "json_object"
    }


def test_complete_role_specific_temperature_override_from_env(monkeypatch) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    captured: dict[str, Any] = {}
    response_payload = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
    }

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse(response_payload)

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    monkeypatch.setenv("TEMPERATURE_GENERATOR", "0.15")
    monkeypatch.setenv("TOP_P_GENERATOR", "0.7")
    client = LLMClient(
        _config(
            provider="glm",
            model="glm47",
            base_url="https://example.invalid/v1",
            transport=None,
        )
    )

    response = client.complete(
        messages=[{"role": "user", "content": "emit json"}],
        metadata={"role": "generator"},
    )

    assert captured["payload"]["temperature"] == 0.15
    assert captured["payload"]["top_p"] == 0.7
    assert response.call_record["decoding_params"]["temperature"] == 0.15
    assert response.call_record["decoding_params"]["top_p"] == 0.7


def test_complete_glm_hf_local_transport_is_not_supported() -> None:
    client = LLMClient(
        _config(
            provider="glm",
            model="glm47",
            base_url=None,
            transport="local",
        )
    )

    with pytest.raises(LLMNotConfiguredError) as exc_info:
        client.complete(messages=[("user", "test")])

    assert "does not support hf_local transport" in str(exc_info.value)


def test_complete_unknown_provider_lists_supported_choices() -> None:
    client = LLMClient(
        _config(
            provider="unsupported-provider",
            model="anything",
            base_url="http://example.invalid/v1",
            transport="openai_compat",
        )
    )

    with pytest.raises(LLMNotConfiguredError) as exc_info:
        client.complete(messages=[("user", "test")])

    message = str(exc_info.value)
    assert "supports providers" in message
    assert "glm" in message
    assert "qwen" in message


def test_complete_retries_transient_failure_then_succeeds(monkeypatch) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    attempts = {"count": 0}
    sleep_calls: list[float] = []
    response_payload = {
        "choices": [{"message": {"content": "ok after retry"}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
    }

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        del req, timeout
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise llm_module.error.URLError("timed out")
        return _FakeHTTPResponse(response_payload)

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(llm_module.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(llm_module.random, "random", lambda: 0.0)
    client = LLMClient(
        _config(
            provider="glm",
            model="glm47",
            base_url="https://example.invalid/v1",
        )
    )

    response = client.complete(messages=[{"role": "user", "content": "retry me"}])

    assert attempts["count"] == 2
    assert sleep_calls == [1.0]
    assert response.text == "ok after retry"
    assert response.call_record["retry"]["retry_attempts"] == 1
    assert response.call_record["retry"]["succeeded_after_retry"] is True
    assert (
        response.call_record["retry"]["failure_classification"]
        == "recovered_after_retry"
    )
    assert response.call_record["retry"]["last_error_type"] == "URLError"


def test_complete_retryable_failure_exhausted_records_retry_metadata(
    monkeypatch,
) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    attempts = {"count": 0}
    sleep_calls: list[float] = []

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        del req, timeout
        attempts["count"] += 1
        raise llm_module.error.URLError("service unavailable")

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(llm_module.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(llm_module.random, "random", lambda: 1.0)
    client = LLMClient(
        _config(
            provider="glm",
            model="glm47",
            base_url="https://example.invalid/v1",
        )
    )

    with pytest.raises(LLMClientError) as exc_info:
        client.complete(messages=[{"role": "user", "content": "still failing"}])

    exc = exc_info.value
    assert attempts["count"] == 4
    assert sleep_calls == [1.25, 2.5, 5.0]
    assert exc.retry_metadata["retry_exhausted"] is True
    assert exc.retry_metadata["retryable"] is True
    assert exc.retry_metadata["retry_attempts"] == 3
    assert exc.retry_metadata["failure_classification"] == "retry_exhausted"
    assert exc.call_record["status"] == "failed"
    assert exc.call_record["retry"]["last_error_type"] == "URLError"


def test_complete_non_retryable_failure_does_not_retry(monkeypatch) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    attempts = {"count": 0}
    sleep_calls: list[float] = []

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        del req, timeout
        attempts["count"] += 1
        raise llm_module.error.HTTPError(
            url="https://example.invalid/v1/chat/completions",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=io.BytesIO(b"invalid request payload"),
        )

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(llm_module.time, "sleep", sleep_calls.append)
    client = LLMClient(
        _config(
            provider="glm",
            model="glm47",
            base_url="https://example.invalid/v1",
        )
    )

    with pytest.raises(LLMClientError) as exc_info:
        client.complete(messages=[{"role": "user", "content": "bad"}])

    exc = exc_info.value
    assert attempts["count"] == 1
    assert sleep_calls == []
    assert exc.retry_metadata["retryable"] is False
    assert exc.retry_metadata["retry_exhausted"] is False
    assert exc.retry_metadata["retry_attempts"] == 0
    assert exc.retry_metadata["failure_classification"] == "non_retryable"
    assert exc.call_record["retry"]["attempts_used"] == 1

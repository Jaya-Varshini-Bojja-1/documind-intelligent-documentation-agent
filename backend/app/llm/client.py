"""Synchronous OpenAI Responses API client with strict structured outputs."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Protocol

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.llm.errors import (
    LLMConfigError,
    LLMProviderError,
    LLMResponseError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})
_MAX_BACKOFF_SECONDS = 8.0


class _ResponsesAPI(Protocol):
    def parse(self, **kwargs: Any) -> Any: ...


class _OpenAIClient(Protocol):
    responses: _ResponsesAPI


class LLMClient:
    """Call the Responses API with application-owned retries and timeouts."""

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float,
        max_retries: int,
        client: _OpenAIClient | None = None,
        sleeper: Callable[[float], None] | None = None,
        usage_recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._client = client
        self._sleeper = sleeper if sleeper is not None else time.sleep
        self._usage_recorder = usage_recorder

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        client: _OpenAIClient | None = None,
        sleeper: Callable[[float], None] | None = None,
        usage_recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> LLMClient:
        resolved = settings if settings is not None else get_settings()
        return cls(
            api_key=resolved.openai_api_key,
            timeout_seconds=resolved.llm_timeout_seconds,
            max_retries=resolved.llm_max_retries,
            client=client,
            sleeper=sleeper,
            usage_recorder=usage_recorder,
        )

    def parse[TModel: BaseModel](
        self,
        *,
        model: str,
        schema: type[TModel],
        instructions: str,
        input_text: str,
    ) -> TModel:
        """Return a validated structured response for one logical LLM call."""
        resolved_model = model.strip()
        self._require_configuration(resolved_model)
        max_attempts = 1 + self._max_retries
        structured_retries_used = 0
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                started = time.perf_counter()
                response = self._get_client().responses.parse(
                    model=resolved_model,
                    instructions=instructions,
                    input=input_text,
                    text_format=schema,
                    timeout=self._timeout_seconds,
                )
                parsed = _validate_parsed_response(response, schema)
                self._record_usage(
                    model=resolved_model,
                    schema_name=schema.__name__,
                    response=response,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
                return parsed
            except LLMResponseError as exc:
                last_error = exc
                can_retry_structured = (
                    self._max_retries > 0
                    and structured_retries_used < 1
                    and attempt < max_attempts
                )
                if not can_retry_structured:
                    logger.warning(
                        "LLM structured output failed",
                        extra={
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                        },
                    )
                    raise
                structured_retries_used += 1
                logger.warning(
                    "LLM structured output failed; retrying",
                    extra={"attempt": attempt, "max_attempts": max_attempts},
                )
            except Exception as exc:
                last_error = exc
                retryable = _is_retryable(exc)
                if not retryable or attempt >= max_attempts:
                    logger.warning(
                        "LLM provider request failed",
                        extra={
                            "attempt": attempt,
                            "retryable": retryable,
                            "error_type": type(exc).__name__,
                            "status_code": getattr(exc, "status_code", None),
                        },
                    )
                    raise _map_provider_error(exc) from exc
                delay = min(0.5 * (2 ** (attempt - 1)), _MAX_BACKOFF_SECONDS)
                logger.warning(
                    "LLM provider request failed; retrying",
                    extra={
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "error_type": type(exc).__name__,
                        "status_code": getattr(exc, "status_code", None),
                    },
                )
                self._sleeper(delay)

        raise LLMProviderError("LLM provider request failed") from last_error

    def _require_configuration(self, model: str) -> None:
        if not self._api_key:
            raise LLMConfigError(
                "OPENAI_API_KEY is required to generate answers. "
                "Set OPENAI_API_KEY in the environment and retry."
            )
        if not model:
            raise LLMConfigError(
                "An LLM model ID is required. Set LLM_FAST_MODEL, "
                "LLM_ANSWER_MODEL, and LLM_JUDGE_MODEL and retry."
            )
        if self._timeout_seconds <= 0:
            raise LLMConfigError("LLM_TIMEOUT_SECONDS must be greater than 0")
        if self._max_retries < 0:
            raise LLMConfigError("LLM_MAX_RETRIES must be at least 0")

    def _record_usage(
        self,
        *,
        model: str,
        schema_name: str,
        response: Any,
        latency_ms: int,
    ) -> None:
        if self._usage_recorder is None:
            return
        usage = _field(response, "usage")
        self._usage_recorder(
            {
                "kind": "llm",
                "model": model,
                "schema_name": schema_name,
                "input_tokens": _optional_token_count(
                    usage, "input_tokens", "prompt_tokens"
                ),
                "output_tokens": _optional_token_count(
                    usage, "output_tokens", "completion_tokens"
                ),
                "total_tokens": _optional_token_count(usage, "total_tokens"),
                "latency_ms": latency_ms,
            }
        )

    def _get_client(self) -> _OpenAIClient:
        if self._client is None:
            self._client = OpenAI(
                api_key=self._api_key,
                timeout=self._timeout_seconds,
                max_retries=0,
            )
        return self._client


def _validate_parsed_response[TModel: BaseModel](
    response: Any, schema: type[TModel]
) -> TModel:
    parsed = _field(response, "output_parsed")
    if parsed is None:
        raise LLMResponseError("LLM response is missing structured output")
    if isinstance(parsed, schema):
        return parsed
    try:
        return schema.model_validate(parsed)
    except ValidationError as exc:
        raise LLMResponseError("LLM structured output failed validation") from exc


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS_CODES or exc.status_code >= 500
    return False


def _map_provider_error(exc: Exception) -> LLMTimeoutError | LLMProviderError:
    if isinstance(exc, APITimeoutError):
        return LLMTimeoutError("LLM provider request timed out")
    return LLMProviderError("LLM provider request failed")


def _optional_token_count(usage: Any, *names: str) -> int | None:
    if usage is None:
        return None
    for name in names:
        value = _field(usage, name)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        if value < 0:
            return None
        return value
    return None


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)

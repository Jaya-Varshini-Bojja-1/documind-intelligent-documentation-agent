"""Gemini structured-output client with application-owned retries and timeouts."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Protocol, cast

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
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
_BASE_BACKOFF_SECONDS = 2.0
_MAX_BACKOFF_SECONDS = 8.0
# Gemini's per-minute quotas reset within a minute; longer waits are not worth it.
_MAX_REQUESTED_DELAY_SECONDS = 60.0


class _ModelsAPI(Protocol):
    def generate_content(self, **kwargs: Any) -> Any: ...


class _GeminiClient(Protocol):
    models: _ModelsAPI


class LLMClient:
    """Call Gemini with a JSON schema and validate the reply with Pydantic."""

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float,
        max_retries: int,
        client: _GeminiClient | None = None,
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
        client: _GeminiClient | None = None,
        sleeper: Callable[[float], None] | None = None,
        usage_recorder: Callable[[dict[str, Any]], None] | None = None,
    ) -> LLMClient:
        resolved = settings if settings is not None else get_settings()
        return cls(
            api_key=resolved.gemini_api_key,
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

        for attempt in range(1, max_attempts + 1):
            try:
                started = time.perf_counter()
                response = self._get_client().models.generate_content(
                    model=resolved_model,
                    contents=input_text,
                    config=self._config(instructions, schema),
                )
                parsed = _validate_response(response, schema)
                self._record_usage(
                    model=resolved_model,
                    schema_name=schema.__name__,
                    response=response,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
                return parsed
            except LLMResponseError:
                can_retry = (
                    self._max_retries > 0
                    and structured_retries_used < 1
                    and attempt < max_attempts
                )
                if not can_retry:
                    logger.warning(
                        "LLM structured output failed",
                        extra={"attempt": attempt},
                    )
                    raise
                structured_retries_used += 1
                logger.warning(
                    "LLM structured output failed; retrying",
                    extra={"attempt": attempt, "max_attempts": max_attempts},
                )
            except Exception as exc:
                requested = _requested_delay(exc)
                retryable = _is_retryable(exc) and (
                    requested is None or requested <= _MAX_REQUESTED_DELAY_SECONDS
                )
                if not retryable or attempt >= max_attempts:
                    logger.warning(
                        "LLM provider request failed",
                        extra={
                            "attempt": attempt,
                            "retryable": retryable,
                            "error_type": type(exc).__name__,
                            "status_code": getattr(exc, "code", None),
                        },
                    )
                    raise _map_provider_error(exc) from exc
                backoff = min(
                    _BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)), _MAX_BACKOFF_SECONDS
                )
                delay = backoff if requested is None else max(requested, backoff)
                logger.warning(
                    "LLM provider request failed; retrying",
                    extra={
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "error_type": type(exc).__name__,
                        "status_code": getattr(exc, "code", None),
                        "delay_seconds": delay,
                    },
                )
                self._sleeper(delay)

        raise LLMProviderError("LLM provider request failed")

    def _config(
        self, instructions: str, schema: type[BaseModel]
    ) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=instructions,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            http_options=types.HttpOptions(timeout=int(self._timeout_seconds * 1000)),
        )

    def _require_configuration(self, model: str) -> None:
        if not self._api_key:
            raise LLMConfigError(
                "GEMINI_API_KEY is required to answer questions. "
                "Set GEMINI_API_KEY in the environment and retry."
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
        usage = getattr(response, "usage_metadata", None)
        self._usage_recorder(
            {
                "kind": "llm",
                "model": model,
                "schema_name": schema_name,
                "input_tokens": _token_count(usage, "prompt_token_count"),
                "output_tokens": _token_count(usage, "candidates_token_count"),
                "total_tokens": _token_count(usage, "total_token_count"),
                "latency_ms": latency_ms,
            }
        )

    def _get_client(self) -> _GeminiClient:
        if self._client is None:
            self._client = cast(_GeminiClient, genai.Client(api_key=self._api_key))
        return self._client


def _validate_response[TModel: BaseModel](
    response: Any, schema: type[TModel]
) -> TModel:
    text = getattr(response, "text", None)
    if not text:
        raise LLMResponseError("LLM response is missing structured output")
    try:
        return schema.model_validate_json(text)
    except ValidationError as exc:
        raise LLMResponseError("LLM structured output failed validation") from exc


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code in _RETRYABLE_STATUS_CODES or exc.code >= 500
    return False


def _requested_delay(exc: Exception) -> float | None:
    """Return the wait Gemini asks for in a RetryInfo error detail, if any."""
    if not isinstance(exc, genai_errors.APIError):
        return None
    body = exc.details if isinstance(exc.details, dict) else {}
    error = body.get("error", body)
    for detail in error.get("details") or []:
        if str(detail.get("@type", "")).endswith("RetryInfo"):
            try:
                return float(str(detail.get("retryDelay", "")).removesuffix("s"))
            except ValueError:
                return None
    return None


def _map_provider_error(exc: Exception) -> LLMTimeoutError | LLMProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return LLMTimeoutError("LLM provider request timed out")
    return LLMProviderError("LLM provider request failed")


def _token_count(usage: Any, name: str) -> int | None:
    value = getattr(usage, name, None) if usage is not None else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value

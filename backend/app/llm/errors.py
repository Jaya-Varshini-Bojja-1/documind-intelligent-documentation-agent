"""Typed errors for LLM configuration, provider, timeout, and response failures."""

from __future__ import annotations


class LLMError(Exception):
    """Base error for structured-output LLM failures."""


class LLMConfigError(LLMError):
    """Raised when an LLM call is requested without a usable key or model."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM provider call times out after retries are exhausted."""


class LLMProviderError(LLMError):
    """Raised when the LLM provider fails after retries are exhausted."""


class LLMResponseError(LLMError):
    """Raised when a provider response fails structured-output validation."""

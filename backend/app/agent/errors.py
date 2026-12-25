"""Typed errors for Ask validation, configuration, and execution failures."""

from __future__ import annotations


class AskError(Exception):
    """Base error for Ask workflow failures."""


class AskQueryError(AskError):
    """Raised when an Ask question is empty, too long, or otherwise invalid."""


class AskConfigError(AskError):
    """Raised when Ask is requested without usable LLM configuration."""


class AskExecutionError(AskError):
    """Raised when the Ask graph cannot produce a consistent final result."""

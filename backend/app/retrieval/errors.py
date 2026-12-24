"""Typed retrieval errors for query, configuration, and ranking failures."""

from __future__ import annotations


class RetrievalError(Exception):
    """Base error for hybrid retrieval failures."""


class RetrievalQueryError(RetrievalError):
    """Raised when a retrieval query is empty, too long, or unsearchable."""


class RetrievalConfigError(RetrievalError):
    """Raised when retrieval is requested with an incompatible configuration."""

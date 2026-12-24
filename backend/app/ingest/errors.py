"""Typed ingestion preprocessing errors for later HTTP mapping."""

from __future__ import annotations


class IngestError(Exception):
    """Base error for document validation, extraction, and normalization."""


class UnsupportedFormatError(IngestError):
    """Raised for unsupported extensions, content types, or content mismatches."""


class PayloadTooLargeError(IngestError):
    """Raised when an upload exceeds the configured size limit."""


class InvalidDocumentError(IngestError):
    """Raised when a document is empty, malformed, unsafe, or over a parse limit."""


class EmptyDocumentError(InvalidDocumentError):
    """Raised when a document has no usable content."""

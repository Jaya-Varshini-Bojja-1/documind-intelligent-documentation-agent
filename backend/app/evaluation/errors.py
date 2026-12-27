"""Typed evaluation errors."""

from __future__ import annotations


class EvaluationError(Exception):
    """Base error for evaluation dataset, corpus, and run failures."""


class JudgeRepeatError(EvaluationError):
    """Raised when judge repeat configuration is invalid."""


class DatasetError(EvaluationError):
    """Raised when the evaluation dataset or manifest is invalid."""


class SplitIsolationError(EvaluationError):
    """Raised when held-out records are requested without confirmation."""


class CorpusError(EvaluationError):
    """Raised when evaluation corpus ingestion or locator resolution fails."""


class CorpusCleanupError(CorpusError):
    """Raised when a stored original cannot be deleted after its row is gone.

    The database document has already been removed, so no remaining row points
    at a missing file. Recovery information is stored as a failed evaluation
    document whose error message identifies the collection, document, and
    storage path. The exception also carries those identifiers.
    """

    def __init__(
        self,
        *,
        collection_id: object,
        document_id: object,
        storage_path: str,
    ) -> None:
        self.collection_id = collection_id
        self.document_id = document_id
        self.storage_path = storage_path
        super().__init__(
            "Evaluation stored original could not be deleted after the "
            f"database document was removed; recover orphaned file {storage_path} "
            f"for collection {collection_id} document {document_id}"
        )


class LocatorError(EvaluationError):
    """Raised when a gold locator is invalid, unresolved, or ambiguous."""

"""Public response models for collection and document routes."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.repositories import Collection, Document


class CollectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    slug: str
    name: str
    is_default: bool
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_collection(cls, collection: Collection) -> CollectionResponse:
        return cls.model_validate(collection)


class DocumentSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    collection_id: UUID
    filename: str
    content_type: str | None
    byte_size: int | None
    status: str
    error_message: str | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_document(cls, document: Document) -> DocumentSummaryResponse:
        return cls.model_validate(document)


class DocumentDetailResponse(DocumentSummaryResponse):
    extracted_text: str | None = None

    @classmethod
    def from_document(cls, document: Document) -> DocumentDetailResponse:
        return cls.model_validate(document)


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummaryResponse]


class DocumentStatusResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    collection_id: UUID
    status: str
    error_message: str | None
    updated_at: datetime

    @classmethod
    def from_document(cls, document: Document) -> DocumentStatusResponse:
        return cls.model_validate(document)

"""PDF text-layer extraction with page and character limits."""

from __future__ import annotations

from io import BytesIO

from pypdf import PageObject, PdfReader
from pypdf.errors import PdfReadError

from app.ingest.errors import EmptyDocumentError, InvalidDocumentError
from app.ingest.models import ExtractedSection, IngestLimits
from app.ingest.normalize import normalize_text


def parse_pdf(
    content: bytes, limits: IngestLimits
) -> tuple[str, tuple[ExtractedSection, ...]]:
    try:
        reader = PdfReader(BytesIO(content), strict=False)
    except PdfReadError as exc:
        raise InvalidDocumentError("PDF is malformed") from exc
    except Exception as exc:
        raise InvalidDocumentError("PDF is malformed") from exc

    if reader.is_encrypted:
        raise InvalidDocumentError("Encrypted PDFs are not supported")

    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise InvalidDocumentError("PDF is malformed") from exc

    if page_count == 0:
        raise EmptyDocumentError("PDF has no pages")
    if page_count > limits.max_pdf_pages:
        raise InvalidDocumentError("PDF page count exceeded")

    sections: list[ExtractedSection] = []
    extracted_parts: list[str] = []
    total_chars = 0

    for index, page in enumerate(reader.pages, start=1):
        remaining = limits.max_extracted_characters - total_chars
        try:
            raw = _extract_page_text(page, remaining)
        except _CharacterLimitError:
            raise InvalidDocumentError("Extracted character count exceeded") from None
        except InvalidDocumentError:
            raise
        except Exception as exc:
            raise InvalidDocumentError("PDF text extraction failed") from exc
        page_text = normalize_text(raw)
        if not page_text.strip():
            continue
        total_chars += len(page_text)
        if total_chars > limits.max_extracted_characters:
            raise InvalidDocumentError("Extracted character count exceeded")
        extracted_parts.append(page_text)
        sections.append(
            ExtractedSection(
                text=page_text,
                section_kind="body",
                page_number=index,
            )
        )

    if not sections:
        raise EmptyDocumentError("PDF has no extractable text")

    text = normalize_text("\n\n".join(extracted_parts))
    if len(text) > limits.max_extracted_characters:
        raise InvalidDocumentError("Extracted character count exceeded")
    return text, tuple(sections)


class _CharacterLimitError(Exception):
    """Raised by the PDF visitor when the remaining character budget is exhausted."""


def _extract_page_text(page: PageObject, remaining: int) -> str:
    extracted = 0

    def visitor_text(
        text: str,
        _cm: object,
        _tm: object,
        _font: object,
        _size: object,
    ) -> None:
        nonlocal extracted
        extracted += len(text or "")
        if extracted > remaining:
            raise _CharacterLimitError

    raw = page.extract_text(visitor_text=visitor_text) or ""
    if len(raw) > remaining:
        raise _CharacterLimitError
    return raw

"""Citation ID assignment, eligibility checks, and public citation assembly."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from app.agent.schemas import (
    EVIDENCE_GAP_TEXT,
    EvidenceGapReason,
    GeneratedClaim,
    LimitationStatement,
    PublicCitation,
)
from app.agent.state import EvidenceRecord, PackedEvidence

EXCERPT_LIMIT = 280
ALLOWED_EVIDENCE_GAP_REASONS: frozenset[EvidenceGapReason] = frozenset(
    EVIDENCE_GAP_TEXT
)


def assign_citation_ids(
    existing: Sequence[EvidenceRecord],
    new_chunks: Sequence[object],
) -> list[EvidenceRecord]:
    """Append unseen chunks with stable first-seen citation IDs."""
    merged = list(existing)
    seen = {record["chunk"].chunk_id for record in merged}
    next_index = len(merged) + 1
    for chunk in new_chunks:
        chunk_id = chunk.chunk_id  # type: ignore[attr-defined]
        if chunk_id in seen:
            continue
        merged.append(
            {
                "citation_id": f"C{next_index}",
                "chunk": chunk,  # type: ignore[typeddict-item]
            }
        )
        seen.add(chunk_id)
        next_index += 1
    return merged


def records_by_citation_id(
    records: Sequence[EvidenceRecord],
) -> dict[str, EvidenceRecord]:
    return {record["citation_id"]: record for record in records}


def included_citation_ids(pack: PackedEvidence | None) -> set[str]:
    if pack is None:
        return set()
    return {record["citation_id"] for record in pack["included"]}


def citation_ids_are_eligible(
    citation_ids: Sequence[str],
    eligible_ids: Iterable[str],
) -> bool:
    if not citation_ids:
        return False
    if len(citation_ids) != len(set(citation_ids)):
        return False
    allowed = set(eligible_ids)
    return all(citation_id in allowed for citation_id in citation_ids)


def claim_citations_valid(claim: GeneratedClaim, eligible_ids: Iterable[str]) -> bool:
    return citation_ids_are_eligible(claim.citation_ids, eligible_ids)


def evidence_gap_public_text(reason_code: str | None) -> str | None:
    if reason_code not in EVIDENCE_GAP_TEXT:
        return None
    return EVIDENCE_GAP_TEXT[reason_code]  # type: ignore[index]


def normalize_limitation(
    limitation: LimitationStatement,
) -> LimitationStatement | None:
    """Return a publishable limitation, rewriting evidence-gap text from its code."""
    if limitation.kind == "evidence_gap":
        public_text = evidence_gap_public_text(limitation.reason_code)
        if public_text is None or limitation.citation_ids:
            return None
        return limitation.model_copy(
            update={
                "text": public_text,
                "citation_ids": [],
            }
        )
    if limitation.reason_code is not None or not limitation.text.strip():
        return None
    return limitation


def limitation_citations_valid(
    limitation: LimitationStatement,
    eligible_ids: Iterable[str],
) -> bool:
    if limitation.kind == "evidence_gap":
        return limitation.citation_ids == []
    return citation_ids_are_eligible(limitation.citation_ids, eligible_ids)


def limitation_is_publishable(
    limitation: LimitationStatement,
    eligible_ids: Iterable[str],
) -> bool:
    normalized = normalize_limitation(limitation)
    if normalized is None:
        return False
    return limitation_citations_valid(normalized, eligible_ids)


def public_citation(
    record: EvidenceRecord, *, include_excerpt: bool = True
) -> PublicCitation:
    chunk = record["chunk"]
    excerpt = None
    if include_excerpt:
        excerpt = chunk.content[:EXCERPT_LIMIT]
    return PublicCitation(
        citation_id=record["citation_id"],
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        heading_path=chunk.heading_path,
        page_number=chunk.page_number,
        section_kind=chunk.section_kind,
        openapi_method=chunk.openapi_method,
        openapi_path=chunk.openapi_path,
        openapi_operation_id=chunk.openapi_operation_id,
        excerpt=excerpt,
    )

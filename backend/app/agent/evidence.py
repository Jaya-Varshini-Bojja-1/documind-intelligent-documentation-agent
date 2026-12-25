"""Evidence merge and whole-chunk prompt packing."""

from __future__ import annotations

from collections.abc import Sequence

from app.agent.citations import assign_citation_ids, records_by_citation_id
from app.agent.state import EvidenceRecord, OmitReason, PackedEvidence, PackOperation
from app.llm.prompts import format_evidence_block
from app.retrieval.service import EvidenceChunk


def merge_evidence(
    existing: Sequence[EvidenceRecord],
    new_chunks: Sequence[EvidenceChunk],
) -> list[EvidenceRecord]:
    """Keep previously accumulated evidence and append unseen chunks."""
    return assign_citation_ids(existing, new_chunks)


def pack_records(
    records: Sequence[EvidenceRecord],
    *,
    operation: PackOperation,
    budget: int,
) -> PackedEvidence:
    """Pack whole chunks under the character budget without truncating content."""
    included: list[EvidenceRecord] = []
    omitted: list[dict[str, str]] = []
    used = 0

    for record in records:
        chunk = record["chunk"]
        if not chunk.content:
            omitted.append(_omitted(record, "empty_content"))
            continue
        block = format_evidence_block(
            citation_id=record["citation_id"],
            filename=chunk.filename,
            heading_path=chunk.heading_path,
            page_number=chunk.page_number,
            section_kind=chunk.section_kind,
            content=chunk.content,
        )
        separator = 2 if included else 0
        needed = len(block) + separator
        if used + needed > budget:
            omitted.append(_omitted(record, "budget"))
            continue
        included.append(record)
        used += needed

    return {
        "operation": operation,
        "included": included,
        "omitted": omitted,  # type: ignore[typeddict-item]
        "character_count": used,
    }


def pack_grade_evidence(
    accumulated: Sequence[EvidenceRecord],
    *,
    budget: int,
) -> PackedEvidence:
    return pack_records(accumulated, operation="grade", budget=budget)


def pack_generation_evidence(
    grade_pack: PackedEvidence,
    usable_citation_ids: Sequence[str],
    *,
    budget: int,
) -> PackedEvidence:
    by_id = records_by_citation_id(grade_pack["included"])
    candidates: list[EvidenceRecord] = []
    omitted: list[dict[str, str]] = []
    for citation_id in usable_citation_ids:
        record = by_id.get(citation_id)
        if record is None:
            omitted.append(
                {
                    "citation_id": citation_id,
                    "chunk_id": "",
                    "reason": "not_eligible",
                }
            )
            continue
        candidates.append(record)
    packed = pack_records(candidates, operation="generate", budget=budget)
    packed["omitted"] = omitted + list(packed["omitted"])  # type: ignore[typeddict-item]
    return packed


def reuse_generation_pack(generation_pack: PackedEvidence) -> PackedEvidence:
    return {
        "operation": "verify",
        "included": list(generation_pack["included"]),
        "omitted": list(generation_pack["omitted"]),
        "character_count": generation_pack["character_count"],
    }


def packed_blocks(pack: PackedEvidence) -> list[str]:
    blocks: list[str] = []
    for record in pack["included"]:
        chunk = record["chunk"]
        blocks.append(
            format_evidence_block(
                citation_id=record["citation_id"],
                filename=chunk.filename,
                heading_path=chunk.heading_path,
                page_number=chunk.page_number,
                section_kind=chunk.section_kind,
                content=chunk.content,
            )
        )
    return blocks


def _omitted(record: EvidenceRecord, reason: OmitReason) -> dict[str, str]:
    return {
        "citation_id": record["citation_id"],
        "chunk_id": str(record["chunk"].chunk_id),
        "reason": reason,
    }

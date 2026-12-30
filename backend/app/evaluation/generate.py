"""Single-shot evidence packing and answer generation for variants A-C."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from app.agent.citations import (
    claim_citations_valid,
    included_citation_ids,
    limitation_is_publishable,
    normalize_limitation,
    public_citation,
)
from app.agent.evidence import pack_records, packed_blocks
from app.agent.schemas import GeneratedAnswer, PublicCitation
from app.agent.state import EvidenceRecord, PackedEvidence
from app.config import Settings
from app.llm.client import LLMClient
from app.llm.prompts import GENERATE_INSTRUCTIONS, pack_untrusted_evidence
from app.retrieval.service import EvidenceChunk


def generate_from_evidence(
    *,
    collection_id: UUID,
    question: str,
    chunks: list[EvidenceChunk],
    settings: Settings,
    llm: LLMClient,
) -> dict[str, Any]:
    if not chunks:
        return _abstain(collection_id, "insufficient_evidence")
    records: list[EvidenceRecord] = [
        {"citation_id": f"C{index}", "chunk": chunk}
        for index, chunk in enumerate(chunks, start=1)
    ]
    pack = pack_records(
        records,
        operation="generate",
        budget=settings.agent_max_evidence_characters,
    )
    if not pack["included"]:
        return _abstain(collection_id, "insufficient_evidence")
    draft = llm.parse(
        model=settings.llm_answer_model,
        schema=GeneratedAnswer,
        instructions=GENERATE_INSTRUCTIONS,
        input_text=(
            f"Question:\n{question}\n\n{pack_untrusted_evidence(packed_blocks(pack))}"
        ),
    )
    return assemble_generated_answer(
        collection_id=collection_id,
        draft=draft,
        pack=pack,
        retrieved=chunks,
    )


def assemble_generated_answer(
    *,
    collection_id: UUID,
    draft: GeneratedAnswer,
    pack: PackedEvidence,
    retrieved: list[EvidenceChunk],
) -> dict[str, Any]:
    eligible = included_citation_ids(pack)
    kept_claims = [
        claim for claim in draft.claims if claim_citations_valid(claim, eligible)
    ]
    kept_limitations = []
    for limitation in draft.limitations:
        normalized = normalize_limitation(limitation)
        if normalized is not None and limitation_is_publishable(normalized, eligible):
            kept_limitations.append(normalized)
    if not kept_claims:
        result = _abstain(collection_id, "insufficient_evidence")
        result["retrieved"] = [_chunk_payload(chunk) for chunk in retrieved]
        return result
    used_ids: list[str] = []
    for claim in kept_claims:
        for citation_id in claim.citation_ids:
            if citation_id not in used_ids:
                used_ids.append(citation_id)
    records = {record["citation_id"]: record for record in pack["included"]}
    citations = [
        public_citation(records[citation_id]).model_dump(mode="json")
        for citation_id in used_ids
        if citation_id in records
    ]
    answer_parts = [claim.text.strip() for claim in kept_claims if claim.text.strip()]
    answer_parts.extend(
        item.text.strip() for item in kept_limitations if item.text.strip()
    )
    dropped = len(kept_claims) < len(draft.claims)
    status = "partial" if dropped or pack["omitted"] else "answered"
    return {
        "request_id": str(uuid4()),
        "collection_id": str(collection_id),
        "status": status,
        "answer": " ".join(answer_parts).strip(),
        "clarification_question": None,
        "abstention_reason": None,
        "claims": [
            {
                "claim_id": claim.claim_id,
                "text": claim.text,
                "citation_ids": list(claim.citation_ids),
            }
            for claim in kept_claims
        ],
        "citations": citations,
        "retrieved": [_chunk_payload(chunk) for chunk in retrieved],
        "trace": None,
    }


def _chunk_payload(chunk: EvidenceChunk) -> dict[str, Any]:
    return {
        "chunk_id": str(chunk.chunk_id),
        "filename": chunk.filename,
        "heading_path": chunk.heading_path,
        "page_number": chunk.page_number,
        "section_kind": chunk.section_kind,
        "openapi_method": chunk.openapi_method,
        "openapi_path": chunk.openapi_path,
        "openapi_operation_id": chunk.openapi_operation_id,
        "excerpt": chunk.content[:280],
    }


def _abstain(collection_id: UUID, reason: str) -> dict[str, Any]:
    return {
        "request_id": str(uuid4()),
        "collection_id": str(collection_id),
        "status": "abstained",
        "answer": None,
        "clarification_question": None,
        "abstention_reason": reason,
        "claims": [],
        "citations": [],
        "retrieved": [],
        "trace": None,
    }


def citation_chunk_ids(
    citations: list[PublicCitation] | list[dict[str, Any]],
) -> list[str]:
    ids: list[str] = []
    for item in citations:
        if isinstance(item, dict):
            ids.append(str(item["chunk_id"]))
        else:
            ids.append(str(item.chunk_id))
    return ids

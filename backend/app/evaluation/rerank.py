"""Strict LLM listwise reranking with hybrid-order fallback."""

from __future__ import annotations

import time
from typing import Any

from pydantic import ValidationError

from app.agent.evidence import packed_blocks
from app.agent.state import EvidenceRecord
from app.config import Settings
from app.evaluation.prompts import RERANK_INSTRUCTIONS
from app.evaluation.schemas import RerankResult
from app.llm.client import LLMClient
from app.llm.errors import LLMError, LLMResponseError, LLMTimeoutError
from app.llm.prompts import pack_untrusted_evidence
from app.retrieval.service import EvidenceChunk


def rerank_candidates(
    question: str,
    candidates: list[EvidenceChunk],
    *,
    settings: Settings,
    llm: LLMClient,
) -> dict[str, Any]:
    started = time.perf_counter()
    hybrid_ids = [str(chunk.chunk_id) for chunk in candidates]
    if not candidates:
        return {
            "chunks": [],
            "rerank_status": "skipped",
            "rerank_failed": False,
            "rerank_latency_ms": 0,
            "hybrid_chunk_ids": [],
            "selected_chunk_ids": [],
        }
    citation_map = {
        f"C{index}": chunk for index, chunk in enumerate(candidates, start=1)
    }
    records: list[EvidenceRecord] = [
        {"citation_id": citation_id, "chunk": chunk}
        for citation_id, chunk in citation_map.items()
    ]
    try:
        raw = llm.parse(
            model=settings.llm_judge_model,
            schema=RerankResult,
            instructions=RERANK_INSTRUCTIONS,
            input_text=(
                f"Question:\n{question}\n\n"
                f"{
                    pack_untrusted_evidence(
                        packed_blocks(
                            {
                                'included': records,
                                'omitted': [],
                                'operation': 'grade',
                                'character_count': 0,
                            }
                        )
                    )
                }"
            ),
        )
        ordered = _validate_ranking(raw, set(citation_map))
        selected_ids = _complete_ranking(ordered, list(citation_map))
        status = "ok"
        failed = False
    except LLMTimeoutError:
        selected_ids = list(citation_map)
        status = "timeout"
        failed = True
    except (LLMResponseError, ValidationError, ValueError):
        selected_ids = list(citation_map)
        status = "malformed"
        failed = True
    except LLMError:
        selected_ids = list(citation_map)
        status = "provider_error"
        failed = True
    selected = [citation_map[citation_id] for citation_id in selected_ids]
    selected = selected[: settings.retrieval_result_limit]
    return {
        "chunks": selected,
        "rerank_status": status,
        "rerank_failed": failed,
        "rerank_latency_ms": int((time.perf_counter() - started) * 1000),
        "hybrid_chunk_ids": hybrid_ids,
        "selected_chunk_ids": [str(chunk.chunk_id) for chunk in selected],
    }


def _validate_ranking(result: RerankResult, allowed: set[str]) -> list[str]:
    ordered = list(result.ordered_citation_ids)
    if not ordered:
        raise ValueError("Rerank output is empty")
    if len(ordered) != len(set(ordered)):
        raise ValueError("Rerank output contains duplicate citation IDs")
    if any(citation_id not in allowed for citation_id in ordered):
        raise ValueError("Rerank output contains unknown citation IDs")
    return ordered


def _complete_ranking(ordered: list[str], original: list[str]) -> list[str]:
    seen = set(ordered)
    completed = list(ordered)
    for citation_id in original:
        if citation_id not in seen:
            completed.append(citation_id)
    return completed

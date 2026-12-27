"""Non-secret evaluation run snapshots."""

from __future__ import annotations

import hashlib
import inspect
import subprocess
import sys
from typing import Any

from app.agent import citations as citation_helpers
from app.agent import evidence as evidence_helpers
from app.config import REPO_ROOT, Settings
from app.evaluation import prompts as eval_prompts
from app.evaluation.dataset import corpus_sha256, sha256_file
from app.llm import prompts as ask_prompts


def build_snapshot(
    settings: Settings,
    *,
    split: str,
    variants: list[str],
    collection_id: str | None,
    judge_repeats: int,
    schema_versions: list[str],
    timeout_enforcement: str = "process_isolation",
) -> dict[str, Any]:
    snapshot = {
        "git_sha": git_sha(),
        "python_version": sys.version.split()[0],
        "schema_versions": schema_versions,
        "dataset_sha256": sha256_file(settings.eval_dataset_path),
        "corpus_sha256": corpus_sha256(settings.eval_corpus_dir),
        "prompt_hashes": prompt_hashes(),
        "embedding_model": settings.embedding_model,
        "llm_fast_model": settings.llm_fast_model,
        "llm_answer_model": settings.llm_answer_model,
        "llm_judge_model": settings.llm_judge_model,
        "model_parameters": {
            "embedding_dimensions": settings.embedding_dimensions,
            "embedding_timeout_seconds": settings.embedding_timeout_seconds,
            "embedding_max_retries": settings.embedding_max_retries,
            "embedding_batch_size": settings.embedding_batch_size,
            "llm_timeout_seconds": settings.llm_timeout_seconds,
            "llm_max_retries": settings.llm_max_retries,
            "temperature": None,
            "top_p": None,
        },
        "retrieval_settings": {
            "retrieval_fts_candidate_limit": settings.retrieval_fts_candidate_limit,
            "retrieval_vector_candidate_limit": (
                settings.retrieval_vector_candidate_limit
            ),
            "retrieval_result_limit": settings.retrieval_result_limit,
            "retrieval_max_query_characters": settings.retrieval_max_query_characters,
            "eval_rerank_candidate_limit": settings.eval_rerank_candidate_limit,
        },
        "agent_settings": {
            "agent_max_retrieval_attempts": settings.agent_max_retrieval_attempts,
            "agent_max_repair_attempts": settings.agent_max_repair_attempts,
            "agent_graph_recursion_limit": settings.agent_graph_recursion_limit,
            "agent_max_evidence_characters": settings.agent_max_evidence_characters,
            "ask_max_question_characters": settings.ask_max_question_characters,
        },
        "pricing": {
            "eval_price_embedding_input_per_million": (
                settings.eval_price_embedding_input_per_million
            ),
            "eval_price_fast_input_per_million": (
                settings.eval_price_fast_input_per_million
            ),
            "eval_price_fast_output_per_million": (
                settings.eval_price_fast_output_per_million
            ),
            "eval_price_answer_input_per_million": (
                settings.eval_price_answer_input_per_million
            ),
            "eval_price_answer_output_per_million": (
                settings.eval_price_answer_output_per_million
            ),
            "eval_price_judge_input_per_million": (
                settings.eval_price_judge_input_per_million
            ),
            "eval_price_judge_output_per_million": (
                settings.eval_price_judge_output_per_million
            ),
        },
        "split": split,
        "held_out": split == "test",
        "variants": variants,
        "collection_id": collection_id,
        "judge_repeats": judge_repeats,
        "judge_aggregation": "majority_vote_fail_closed_ties",
        "eval_question_timeout_seconds": settings.eval_question_timeout_seconds,
        "timeout_enforcement": timeout_enforcement,
        "implementation_hashes": implementation_hashes(),
    }
    _assert_no_secrets(snapshot, settings)
    return snapshot


def prompt_hashes() -> dict[str, str]:
    payloads = {
        "ANALYZE_INSTRUCTIONS": ask_prompts.ANALYZE_INSTRUCTIONS,
        "GRADE_INSTRUCTIONS": ask_prompts.GRADE_INSTRUCTIONS,
        "GENERATE_INSTRUCTIONS": ask_prompts.GENERATE_INSTRUCTIONS,
        "VERIFY_INSTRUCTIONS": ask_prompts.VERIFY_INSTRUCTIONS,
        "UNTRUSTED_EVIDENCE_RULES": ask_prompts.UNTRUSTED_EVIDENCE_RULES,
        "RERANK_INSTRUCTIONS": eval_prompts.RERANK_INSTRUCTIONS,
        "CORRECTNESS_JUDGE_INSTRUCTIONS": eval_prompts.CORRECTNESS_JUDGE_INSTRUCTIONS,
        "FAITHFULNESS_JUDGE_INSTRUCTIONS": eval_prompts.FAITHFULNESS_JUDGE_INSTRUCTIONS,
        "citation_excerpt_limit": str(citation_helpers.EXCERPT_LIMIT),
        "pack_untrusted_evidence": inspect.getsource(
            ask_prompts.pack_untrusted_evidence
        ),
        "format_evidence_block": inspect.getsource(ask_prompts.format_evidence_block),
    }
    return {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in payloads.items()
    }


def implementation_hashes() -> dict[str, str]:
    payloads = {
        "pack_records": inspect.getsource(evidence_helpers.pack_records),
        "pack_grade_evidence": inspect.getsource(evidence_helpers.pack_grade_evidence),
        "pack_generation_evidence": inspect.getsource(
            evidence_helpers.pack_generation_evidence
        ),
        "reuse_generation_pack": inspect.getsource(
            evidence_helpers.reuse_generation_pack
        ),
        "packed_blocks": inspect.getsource(evidence_helpers.packed_blocks),
        "assign_citation_ids": inspect.getsource(citation_helpers.assign_citation_ids),
        "public_citation": inspect.getsource(citation_helpers.public_citation),
    }
    return {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in payloads.items()
    }


def git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    sha = result.stdout.strip()
    return sha or "unknown"


def applied_schema_versions(connection: Any) -> list[str]:
    rows = connection.execute(
        "SELECT version FROM schema_migrations ORDER BY version"
    ).fetchall()
    return [str(row[0]) for row in rows]


def _assert_no_secrets(snapshot: dict[str, Any], settings: Settings) -> None:
    serialized = str(snapshot)
    secrets = [
        settings.openai_api_key,
        settings.database_url,
    ]
    for secret in secrets:
        if secret and secret in serialized:
            raise RuntimeError("Evaluation snapshot must not contain secrets")
    if "OPENAI_API_KEY" in serialized or "postgresql://" in serialized:
        raise RuntimeError("Evaluation snapshot must not contain secrets")

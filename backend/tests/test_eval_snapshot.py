from __future__ import annotations

from app.evaluation.snapshot import build_snapshot, prompt_hashes

from tests.helpers_ask import make_settings


def test_snapshot_contains_required_fields_and_excludes_secrets(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    snapshot = build_snapshot(
        settings,
        split="dev",
        variants=["A", "B"],
        collection_id="eval",
        judge_repeats=1,
        schema_versions=["001", "002", "003", "004", "005"],
    )
    assert snapshot["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert snapshot["llm_judge_model"] == "judge-model"
    assert snapshot["schema_versions"][-1] == "005"
    assert snapshot["prompt_hashes"]["CORRECTNESS_JUDGE_INSTRUCTIONS"]
    assert snapshot["prompt_hashes"]["FAITHFULNESS_JUDGE_INSTRUCTIONS"]
    assert snapshot["model_parameters"]["temperature"] is None
    serialized = str(snapshot)
    assert "sk-test" not in serialized
    assert "postgresql://" not in serialized
    hashes = prompt_hashes()
    assert hashes["RERANK_INSTRUCTIONS"] != hashes["CORRECTNESS_JUDGE_INSTRUCTIONS"]
    assert snapshot["prompt_hashes"]["pack_untrusted_evidence"]
    assert snapshot["prompt_hashes"]["format_evidence_block"]
    assert snapshot["implementation_hashes"]["pack_records"]
    assert snapshot["implementation_hashes"]["pack_generation_evidence"]
    assert snapshot["judge_aggregation"] == "majority_vote_fail_closed_ties"
    assert snapshot["timeout_enforcement"] == "process_isolation"
    assert snapshot["eval_question_timeout_seconds"] == (
        settings.eval_question_timeout_seconds
    )
    assert snapshot["retrieval_settings"]["eval_rerank_candidate_limit"]
    assert "database_url" not in snapshot
    assert "gemini_api_key" not in snapshot

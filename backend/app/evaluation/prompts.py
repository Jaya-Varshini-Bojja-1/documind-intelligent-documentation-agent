"""Evaluation-only prompts. Distinct from M4 Ask verification instructions."""

from __future__ import annotations

RERANK_INSTRUCTIONS = (
    "You rerank retrieved documentation candidates for a user question. "
    "Return only ordered_citation_ids. Use each supplied candidate citation ID "
    "at most once. Do not invent citation IDs. Order the IDs from most useful "
    "to least useful for answering the question. Return only the required "
    "structured fields."
)

CORRECTNESS_JUDGE_INSTRUCTIONS = (
    "You judge whether a documentation answer is correct. "
    "Compare the system answer with the expected answer and aliases. "
    "Set correct to true only when the supported portion of the system answer "
    "adequately answers the question with the same essential facts, allowing "
    "paraphrase. Set complete to true only when the system answer covers the "
    "expected facts without material omissions. If the system status is partial, "
    "judge whether the supported portion adequately answers the question; do "
    "not mark it correct or incorrect solely because the status is partial. "
    "List missing_expected_facts from the expected answer that are absent. "
    "List contradictions when the system answer conflicts with the expected "
    "answer. Do not use retrieved passages or gold evidence. "
    "Return only the required structured fields."
)

FAITHFULNESS_JUDGE_INSTRUCTIONS = (
    "You judge whether published documentation claims are supported by the "
    "cited excerpts. Use only the supplied claims and excerpts. Do not use any "
    "expected answer or alias list. Mark each claim supported or unsupported. "
    "Set faithful to true only when every published claim is supported by its "
    "cited excerpts. Return only the required structured fields."
)

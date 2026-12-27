# DocuMind evaluation dataset

This directory holds the M5 synthetic corpus and the 45-question evaluation set.

- `corpus/` contains the frozen documentation files ingested into the dedicated `evaluation` collection.
- `dataset/questions.jsonl` contains 20 development questions and 25 held-out test questions.
- `dataset/manifest.json` records dataset and corpus SHA-256 hashes.

Default evaluation commands load only development questions. Held-out execution requires `--split test --confirm-held-out`. Do not use held-out results for prompt, retrieval, or configuration decisions.

`--judge-repeats` defaults to 1 and must be positive. Repeated correctness and faithfulness judgements are persisted individually and aggregated by majority vote, with ties failing closed.

This split is a workflow safeguard for local files, not cryptographic protection.

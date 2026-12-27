from __future__ import annotations

import pytest
from app.evaluation.cli import main
from app.evaluation.dataset import load_execution_questions
from app.evaluation.errors import SplitIsolationError
from app.evaluation.runner import tune_check


def test_cli_run_rejects_test_split_without_confirmation() -> None:
    assert main(["run", "--split", "test"]) == 2


def test_execution_loader_for_test_requires_confirmation() -> None:
    with pytest.raises(SplitIsolationError):
        load_execution_questions(split="test")
    questions = load_execution_questions(split="test", confirm_held_out=True)
    assert len(questions) == 25
    assert set(questions[0].model_dump()) == {"id", "question"}


def test_tune_check_rejects_held_out_results() -> None:
    with pytest.raises(SplitIsolationError):
        tune_check(split="test")
    with pytest.raises(SplitIsolationError):
        tune_check(metrics_source="test")
    tune_check(split="dev")

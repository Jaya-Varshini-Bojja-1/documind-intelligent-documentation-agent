from __future__ import annotations

import pytest
from app.evaluation.dataset import (
    load_development_questions,
    load_execution_questions,
    load_questions,
    validate_dataset,
)
from app.evaluation.errors import DatasetError, SplitIsolationError
from app.evaluation.schemas import EvalQuestion, GoldLocator
from pydantic import ValidationError


def test_validate_dataset_confirms_split_and_hashes() -> None:
    summary = validate_dataset()
    assert summary["question_count"] == 45
    assert summary["dev_count"] == 20
    assert summary["test_count"] == 25


def test_default_loader_returns_only_development_questions() -> None:
    questions = load_questions()
    assert len(questions) == 20
    assert all(item.split == "dev" for item in questions)
    assert all(not item.id.startswith("test-") for item in questions)


def test_execution_questions_omit_gold_fields() -> None:
    questions = load_execution_questions()
    payload = questions[0].model_dump()
    assert set(payload) == {"id", "question"}
    assert "expected_answer" not in payload
    assert "must_include" not in payload
    assert "expected_evidence" not in payload


def test_held_out_load_requires_confirmation() -> None:
    with pytest.raises(SplitIsolationError):
        load_questions(split="test")
    held_out = load_questions(split="test", confirm_held_out=True)
    assert len(held_out) == 25
    assert all(item.split == "test" for item in held_out)


def test_development_tuning_loader_excludes_test_records() -> None:
    questions = load_development_questions()
    assert {item.split for item in questions} == {"dev"}


def test_default_dev_load_does_not_construct_held_out_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed_splits: list[object] = []
    original = EvalQuestion.model_validate

    def tracking_validate(payload: object, *args: object, **kwargs: object):
        if isinstance(payload, dict):
            constructed_splits.append(payload.get("split"))
        return original(payload, *args, **kwargs)

    monkeypatch.setattr(EvalQuestion, "model_validate", tracking_validate)
    questions = load_questions()
    assert len(questions) == 20
    assert constructed_splits
    assert set(constructed_splits) == {"dev"}


def test_execution_loader_does_not_construct_eval_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_validate(*args: object, **kwargs: object):
        raise AssertionError("execution loader must not construct EvalQuestion")

    monkeypatch.setattr(EvalQuestion, "model_validate", fail_validate)
    questions = load_execution_questions()
    assert len(questions) == 20
    assert set(questions[0].model_dump()) == {"id", "question"}


def test_filename_only_locator_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GoldLocator(filename="nimbus-authentication.md")


def test_validate_dataset_rejects_missing_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        settings,
        "eval_manifest_path",
        settings.eval_corpus_dir / "missing.json",
    )
    with pytest.raises(DatasetError):
        validate_dataset(settings)

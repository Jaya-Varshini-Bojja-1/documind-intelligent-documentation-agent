"""Evaluation dataset loading with held-out isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.evaluation.errors import DatasetError, SplitIsolationError
from app.evaluation.schemas import EvalQuestion, ExecutionQuestion, SplitName

EXPECTED_TOTAL = 45
EXPECTED_DEV = 20
EXPECTED_TEST = 25
RESERVED_CORPUS_FILENAME_PREFIX = "__eval_orphan__"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def reject_reserved_corpus_filenames(corpus_dir: Path) -> None:
    if not corpus_dir.is_dir():
        return
    for path in corpus_dir.iterdir():
        if path.is_file() and path.name.startswith(RESERVED_CORPUS_FILENAME_PREFIX):
            raise DatasetError(
                "Evaluation corpus filenames must not use the reserved "
                f"prefix {RESERVED_CORPUS_FILENAME_PREFIX}"
            )


def corpus_sha256(corpus_dir: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in corpus_dir.iterdir() if path.is_file())
    if not files:
        raise DatasetError("Evaluation corpus directory is empty")
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def load_manifest(settings: Settings | None = None) -> dict[str, object]:
    resolved = settings if settings is not None else get_settings()
    path = resolved.eval_manifest_path
    if not path.is_file():
        raise DatasetError(f"Evaluation manifest is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError("Evaluation manifest is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise DatasetError("Evaluation manifest must be a JSON object")
    return payload


def _iter_raw_questions(path: Path) -> list[tuple[int, dict[str, object]]]:
    if not path.is_file():
        raise DatasetError(f"Evaluation dataset is missing: {path}")
    rows: list[tuple[int, dict[str, object]]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"Invalid evaluation question on line {line_number}"
            ) from exc
        if not isinstance(payload, dict):
            raise DatasetError(f"Invalid evaluation question on line {line_number}")
        rows.append((line_number, payload))
    return rows


def _read_all_questions(path: Path) -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_number, payload in _iter_raw_questions(path):
        try:
            question = EvalQuestion.model_validate(payload)
        except ValidationError as exc:
            raise DatasetError(
                f"Invalid evaluation question on line {line_number}"
            ) from exc
        if question.id in seen:
            raise DatasetError(f"Duplicate question id: {question.id}")
        seen.add(question.id)
        questions.append(question)
    return questions


def _read_questions_for_split(path: Path, split: SplitName) -> list[EvalQuestion]:
    """Construct EvalQuestion objects only for the requested split."""
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_number, payload in _iter_raw_questions(path):
        if payload.get("split") != split:
            continue
        try:
            question = EvalQuestion.model_validate(payload)
        except ValidationError as exc:
            raise DatasetError(
                f"Invalid evaluation question on line {line_number}"
            ) from exc
        if question.id in seen:
            raise DatasetError(f"Duplicate question id: {question.id}")
        seen.add(question.id)
        questions.append(question)
    return questions


def validate_dataset(settings: Settings | None = None) -> dict[str, object]:
    resolved = settings if settings is not None else get_settings()
    reject_reserved_corpus_filenames(resolved.eval_corpus_dir)
    questions = _read_all_questions(resolved.eval_dataset_path)
    if len(questions) != EXPECTED_TOTAL:
        raise DatasetError(
            f"Evaluation dataset must contain {EXPECTED_TOTAL} questions"
        )
    dev = [item for item in questions if item.split == "dev"]
    test = [item for item in questions if item.split == "test"]
    if len(dev) != EXPECTED_DEV or len(test) != EXPECTED_TEST:
        raise DatasetError("Evaluation dataset must use a 20/25 development/test split")
    for question in questions:
        if question.expected_behavior == "answer" and not question.expected_evidence:
            raise DatasetError(
                f"Answerable question {question.id} requires gold evidence"
            )
        if question.expected_behavior != "answer" and question.expected_evidence:
            raise DatasetError(f"Question {question.id} must not include gold evidence")
    manifest = load_manifest(resolved)
    dataset_hash = sha256_file(resolved.eval_dataset_path)
    corpus_hash = corpus_sha256(resolved.eval_corpus_dir)
    if manifest.get("dataset_sha256") != dataset_hash:
        raise DatasetError("Dataset hash does not match the manifest")
    if manifest.get("corpus_sha256") != corpus_hash:
        raise DatasetError("Corpus hash does not match the manifest")
    if manifest.get("question_count") != EXPECTED_TOTAL:
        raise DatasetError("Manifest question_count must be 45")
    if manifest.get("dev_count") != EXPECTED_DEV or manifest.get("test_count") != 25:
        raise DatasetError("Manifest split counts must be 20 development and 25 test")
    corpus_files = manifest.get("corpus_files")
    if not isinstance(corpus_files, list) or not corpus_files:
        raise DatasetError("Manifest corpus_files must be a non-empty list")
    actual_files = sorted(
        path.name for path in resolved.eval_corpus_dir.iterdir() if path.is_file()
    )
    if sorted(str(name) for name in corpus_files) != actual_files:
        raise DatasetError("Manifest corpus_files do not match the corpus directory")
    return {
        "question_count": len(questions),
        "dev_count": len(dev),
        "test_count": len(test),
        "dataset_sha256": dataset_hash,
        "corpus_sha256": corpus_hash,
        "dataset_version": manifest.get("dataset_version"),
    }


def load_questions(
    *,
    split: SplitName = "dev",
    confirm_held_out: bool = False,
    settings: Settings | None = None,
) -> list[EvalQuestion]:
    """Load scoring records. Default split is development only."""
    resolved = settings if settings is not None else get_settings()
    if split == "test" and not confirm_held_out:
        raise SplitIsolationError(
            "Held-out test questions require --split test and --confirm-held-out"
        )
    return _read_questions_for_split(resolved.eval_dataset_path, split)


def load_execution_questions(
    *,
    split: SplitName = "dev",
    confirm_held_out: bool = False,
    settings: Settings | None = None,
) -> list[ExecutionQuestion]:
    """Return only question IDs and text for variant execution."""
    resolved = settings if settings is not None else get_settings()
    if split == "test" and not confirm_held_out:
        raise SplitIsolationError(
            "Held-out test questions require --split test and --confirm-held-out"
        )
    questions: list[ExecutionQuestion] = []
    seen: set[str] = set()
    for line_number, payload in _iter_raw_questions(resolved.eval_dataset_path):
        if payload.get("split") != split:
            continue
        question_id = payload.get("id")
        question_text = payload.get("question")
        if not isinstance(question_id, str) or not question_id:
            raise DatasetError(f"Invalid evaluation question on line {line_number}")
        if not isinstance(question_text, str) or not question_text:
            raise DatasetError(f"Invalid evaluation question on line {line_number}")
        if question_id in seen:
            raise DatasetError(f"Duplicate question id: {question_id}")
        seen.add(question_id)
        questions.append(ExecutionQuestion(id=question_id, question=question_text))
    return questions


def load_development_questions(
    settings: Settings | None = None,
) -> list[EvalQuestion]:
    """Tuning and default inspection never receive held-out records."""
    return load_questions(split="dev", confirm_held_out=False, settings=settings)

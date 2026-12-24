from __future__ import annotations

from pathlib import Path

from app.ingest.chunk import (
    MAX_TOKENS,
    OVERLAP_TOKENS,
    TARGET_TOKENS,
    chunk_extraction,
    chunk_sections,
    count_tokens,
)
from app.ingest.extract import preprocess_upload
from app.ingest.models import ExtractedSection, ExtractionResult, IngestLimits

from tests.pdf_bytes import build_text_pdf

FIXTURES = Path(__file__).parent / "fixtures"
LIMITS = IngestLimits(
    max_upload_bytes=10 * 1024 * 1024,
    max_pdf_pages=200,
    max_extracted_characters=1_000_000,
    yaml_max_aliases=50,
    yaml_max_depth=40,
    yaml_max_nodes=20_000,
    yaml_max_expanded_visits=50_000,
)


def _repeat_sentence(sentence: str, count: int) -> str:
    return " ".join(sentence for _ in range(count))


def test_chunk_empty_input_returns_no_chunks() -> None:
    empty = ExtractionResult(text="", sections=(), source_type="text")
    assert chunk_extraction(empty) == ()
    blank = ExtractedSection(text="   \n", section_kind="body")
    assert chunk_sections([blank]) == ()


def test_chunk_short_section_stays_intact() -> None:
    section = ExtractedSection(
        text="Keep collection_id unchanged.",
        section_kind="body",
    )
    chunks = chunk_sections([section])
    assert len(chunks) == 1
    assert chunks[0].ordinal == 0
    assert chunks[0].content == section.text
    assert chunks[0].section_kind == "body"
    assert count_tokens(chunks[0].content) <= TARGET_TOKENS


def test_chunk_oversized_section_splits_with_overlap() -> None:
    text = _repeat_sentence("Tokens expire after 3600 seconds.", 220)
    assert count_tokens(text) > TARGET_TOKENS
    section = ExtractedSection(text=text, section_kind="body")
    chunks = chunk_sections([section])
    assert len(chunks) > 1
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert count_tokens(chunk.content) <= MAX_TOKENS
        assert chunk.section_kind == "body"

    first_tokens = count_tokens(chunks[0].content)
    assert first_tokens <= MAX_TOKENS
    overlap = chunks[1].content[:80]
    assert overlap
    assert overlap in chunks[0].content
    assert count_tokens(chunks[0].content[-200:]) >= 1
    shared = _shared_token_overlap(chunks[0].content, chunks[1].content)
    assert shared >= min(OVERLAP_TOKENS, count_tokens(chunks[0].content))


def test_chunk_preserves_markdown_heading_and_code_metadata() -> None:
    extracted = preprocess_upload(
        "sample.md",
        (FIXTURES / "sample.md").read_bytes(),
        limits=LIMITS,
    )
    chunks = chunk_extraction(extracted)
    assert chunks
    heading_paths = {chunk.heading_path for chunk in chunks}
    assert "Auth" in heading_paths
    assert "Auth > Tokens" in heading_paths
    joined = "\n".join(chunk.content for chunk in chunks)
    assert 'print("keep_code")' in joined
    assert all(chunk.page_number is None for chunk in chunks)
    assert all(count_tokens(chunk.content) <= MAX_TOKENS for chunk in chunks)


def test_chunk_preserves_pdf_page_numbers() -> None:
    extracted = preprocess_upload(
        "guide.pdf",
        build_text_pdf(["Alpha page", "Beta page"]),
        "application/pdf",
        LIMITS,
    )
    chunks = chunk_extraction(extracted)
    assert [chunk.page_number for chunk in chunks] == [1, 2]
    assert chunks[0].content.startswith("Alpha")
    assert chunks[1].content.startswith("Beta")
    assert all(chunk.section_kind == "body" for chunk in chunks)


def test_chunk_preserves_openapi_operation_metadata() -> None:
    extracted = preprocess_upload(
        "openapi.yaml",
        (FIXTURES / "openapi.yaml").read_bytes(),
        "application/yaml",
        LIMITS,
    )
    chunks = chunk_extraction(extracted)
    operations = [
        chunk for chunk in chunks if chunk.section_kind == "openapi_operation"
    ]
    assert {chunk.openapi_operation_id for chunk in operations} >= {
        "listPets",
        "createPet",
        "getPet",
    }
    list_pets = next(
        chunk for chunk in operations if chunk.openapi_operation_id == "listPets"
    )
    assert list_pets.openapi_method == "GET"
    assert list_pets.openapi_path == "/pets"
    assert list_pets.heading_path == "GET /pets"
    schemas = [chunk for chunk in chunks if chunk.section_kind == "openapi_schema"]
    assert any(chunk.heading_path == "Schema Pet" for chunk in schemas)


def test_chunk_does_not_overlap_across_openapi_operations() -> None:
    first = ExtractedSection(
        text=_repeat_sentence("List every pet in the catalog.", 180),
        section_kind="openapi_operation",
        heading_path="GET /pets",
        openapi_method="GET",
        openapi_path="/pets",
        openapi_operation_id="listPets",
    )
    second = ExtractedSection(
        text=_repeat_sentence("Create a pet from the request body.", 180),
        section_kind="openapi_operation",
        heading_path="POST /pets",
        openapi_method="POST",
        openapi_path="/pets",
        openapi_operation_id="createPet",
    )
    chunks = chunk_sections([first, second])
    assert len(chunks) > 2
    list_chunks = [
        chunk for chunk in chunks if chunk.openapi_operation_id == "listPets"
    ]
    create_chunks = [
        chunk for chunk in chunks if chunk.openapi_operation_id == "createPet"
    ]
    assert list_chunks and create_chunks
    assert "Create a pet" not in list_chunks[-1].content
    assert "List every pet" not in create_chunks[0].content


def test_chunk_splits_long_code_block_and_enforces_token_limit() -> None:
    body = "\n".join(f"value_{index} = {index}" for index in range(700))
    text = f"# Config\n\n```python\n{body}\n```\n"
    section = ExtractedSection(
        text=text,
        section_kind="heading",
        heading_path="Config",
    )
    assert count_tokens(text) > MAX_TOKENS
    chunks = chunk_sections([section])
    assert len(chunks) > 1
    assert all(chunk.heading_path == "Config" for chunk in chunks)
    assert all(count_tokens(chunk.content) <= MAX_TOKENS for chunk in chunks)
    joined = "".join(chunk.content for chunk in chunks)
    assert "value_0 = 0" in joined
    assert "value_699 = 699" in joined


def test_chunk_splits_unbroken_token_run() -> None:
    text = "x" * 12000
    assert count_tokens(text) > MAX_TOKENS
    chunks = chunk_sections([ExtractedSection(text=text, section_kind="body")])
    assert len(chunks) > 1
    assert all(count_tokens(chunk.content) <= MAX_TOKENS for chunk in chunks)
    assert all(chunk.content for chunk in chunks)


def test_chunk_output_is_deterministic() -> None:
    extracted = preprocess_upload(
        "openapi.json",
        (FIXTURES / "openapi.json").read_bytes(),
        "application/json",
        LIMITS,
    )
    first = chunk_extraction(extracted)
    second = chunk_extraction(extracted)
    assert first == second
    assert [chunk.ordinal for chunk in first] == list(range(len(first)))


def _unicode_source_text() -> str:
    return "".join(
        f"id{index:04d}-😀-日本語-👨‍👩‍👧‍👦-🇮🇳-café-e\u0301" for index in range(400)
    )


def _reconstruct_overlapping_chunks(text: str, chunks: list[str]) -> str:
    assert chunks
    assert text.startswith(chunks[0])
    rebuilt = chunks[0]
    covered = len(chunks[0])
    for chunk in chunks[1:]:
        match_start = None
        earliest = max(0, covered - len(chunk))
        for start in range(covered, earliest - 1, -1):
            if text.startswith(chunk, start) and start + len(chunk) > covered:
                match_start = start
                break
        assert match_start is not None
        rebuilt += chunk[covered - match_start :]
        covered = match_start + len(chunk)
    assert covered == len(text)
    return rebuilt


def test_chunk_preserves_unicode_source_text() -> None:
    text = _unicode_source_text()
    assert count_tokens(text) > MAX_TOKENS
    section = ExtractedSection(
        text=text,
        section_kind="heading",
        heading_path="Unicode",
    )
    chunks = chunk_sections([section])
    assert len(chunks) > 1
    assert all(chunk.heading_path == "Unicode" for chunk in chunks)
    assert all("\ufffd" not in chunk.content for chunk in chunks)
    assert all(chunk.content in text for chunk in chunks)
    assert all(count_tokens(chunk.content) <= MAX_TOKENS for chunk in chunks)
    rebuilt = _reconstruct_overlapping_chunks(text, [chunk.content for chunk in chunks])
    assert rebuilt == text


def test_chunk_unicode_near_token_window_boundaries() -> None:
    # Flags and ZWJ sequences split across cl100k tokens, including near 500.
    text = "".join(f"{index:04d}🇮🇳👨‍👩‍👧‍👦語😀" for index in range(250)) + "終"
    assert count_tokens(text) > TARGET_TOKENS
    chunks = chunk_sections(
        [ExtractedSection(text=text, section_kind="body", heading_path="Flags")]
    )
    assert len(chunks) > 1
    assert all(chunk.heading_path == "Flags" for chunk in chunks)
    assert all("\ufffd" not in chunk.content for chunk in chunks)
    assert all(count_tokens(chunk.content) <= MAX_TOKENS for chunk in chunks)
    for chunk in chunks:
        chunk.content.encode("utf-8")
        assert chunk.content == chunk.content.encode("utf-8").decode("utf-8")
    rebuilt = _reconstruct_overlapping_chunks(text, [chunk.content for chunk in chunks])
    assert rebuilt == text


def test_chunk_unicode_output_is_deterministic() -> None:
    section = ExtractedSection(
        text=_unicode_source_text(),
        section_kind="body",
        heading_path="Unicode",
    )
    first = chunk_sections([section])
    second = chunk_sections([section])
    assert first == second
    assert [chunk.ordinal for chunk in first] == list(range(len(first)))
    assert all(count_tokens(chunk.content) <= MAX_TOKENS for chunk in first)


def _shared_token_overlap(left: str, right: str) -> int:
    from app.ingest.chunk import get_encoding

    encoding = get_encoding()
    left_tokens = encoding.encode(left)
    right_tokens = encoding.encode(right)
    max_overlap = min(len(left_tokens), len(right_tokens), OVERLAP_TOKENS + 5)
    for size in range(max_overlap, 0, -1):
        if left_tokens[-size:] == right_tokens[:size]:
            return size
    # Character-span overlap may decode to a suffix that is not token-aligned
    # with the next chunk prefix after packing. Fall back to text suffix match.
    for size in range(min(len(left), len(right), 400), 0, -1):
        if right.startswith(left[-size:]):
            return count_tokens(left[-size:])
    return 0

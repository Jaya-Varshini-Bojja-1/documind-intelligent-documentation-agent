from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.ingest.errors import (
    EmptyDocumentError,
    InvalidDocumentError,
    UnsupportedFormatError,
)
from app.ingest.extract import preprocess_upload
from app.ingest.models import IngestLimits
from app.ingest.normalize import normalize_text
from app.ingest.parse_pdf import parse_pdf

from tests.pdf_bytes import build_blank_pdf, build_encrypted_pdf, build_text_pdf

FIXTURES = Path(__file__).parent / "fixtures"
LIMITS = IngestLimits(
    max_upload_bytes=10 * 1024 * 1024,
    max_pdf_pages=3,
    max_extracted_characters=200,
    yaml_max_aliases=50,
    yaml_max_depth=40,
    yaml_max_nodes=20_000,
    yaml_max_expanded_visits=50_000,
)
DEFAULTISH = IngestLimits(
    max_upload_bytes=10 * 1024 * 1024,
    max_pdf_pages=200,
    max_extracted_characters=1_000_000,
    yaml_max_aliases=50,
    yaml_max_depth=40,
    yaml_max_nodes=20_000,
    yaml_max_expanded_visits=50_000,
)


def _read_fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def test_extract_markdown_preserves_code_and_heading_metadata() -> None:
    result = preprocess_upload(
        "sample.md", _read_fixture("sample.md"), limits=DEFAULTISH
    )
    assert result.source_type == "markdown"
    assert "POST /tokens" in result.text
    assert 'print("keep_code")' in result.text
    assert "# this hash is not a heading" in result.text
    heading_paths = [section.heading_path for section in result.sections]
    assert "Auth" in heading_paths
    assert "Auth > Tokens" in heading_paths
    assert all(
        section.heading_path != "Auth > this hash is not a heading"
        for section in result.sections
    )


def test_extract_plain_text() -> None:
    result = preprocess_upload(
        "sample.txt", _read_fixture("sample.txt"), limits=DEFAULTISH
    )
    assert result.source_type == "text"
    assert "collection_id" in result.text
    assert result.sections[0].section_kind == "body"
    assert result.sections[0].heading_path is None


def test_extract_pdf_records_page_numbers() -> None:
    content = build_text_pdf(["Alpha page", "Beta page"])
    result = preprocess_upload("guide.pdf", content, "application/pdf", DEFAULTISH)
    assert "Alpha page" in result.text
    assert "Beta page" in result.text
    assert [section.page_number for section in result.sections] == [1, 2]


def test_extract_openapi_yaml_includes_operations_and_schemas() -> None:
    result = preprocess_upload(
        "openapi.yaml",
        _read_fixture("openapi.yaml"),
        "application/yaml",
        DEFAULTISH,
    )
    assert result.openapi_version == "3.0.3"
    assert "GET /pets" in result.text
    assert "operationId: listPets" in result.text
    assert "Schema: Pet" in result.text
    assert "category" in result.text
    operations = [
        section
        for section in result.sections
        if section.section_kind == "openapi_operation"
    ]
    assert {section.openapi_operation_id for section in operations} >= {
        "listPets",
        "createPet",
        "getPet",
    }
    list_pets = next(
        section for section in operations if section.openapi_operation_id == "listPets"
    )
    assert list_pets.openapi_method == "GET"
    assert list_pets.openapi_path == "/pets"


def test_extract_openapi_json_resolves_local_refs() -> None:
    result = preprocess_upload(
        "openapi.json",
        _read_fixture("openapi.json"),
        "application/json",
        DEFAULTISH,
    )
    assert result.openapi_version == "3.1.0"
    assert "GET /items/{itemId}" in result.text
    assert "operationId: getItem" in result.text
    assert "Schema: Warehouse" in result.text
    assert "city" in result.text


def test_extract_rejects_unsupported_and_mismatched_uploads() -> None:
    with pytest.raises(UnsupportedFormatError):
        preprocess_upload("notes.exe", b"hello", limits=DEFAULTISH)
    with pytest.raises(UnsupportedFormatError):
        preprocess_upload("notes.txt", b"%PDF-1.4\n", "text/plain", DEFAULTISH)


def test_extract_rejects_empty_and_whitespace_documents() -> None:
    with pytest.raises(EmptyDocumentError):
        preprocess_upload("notes.txt", b"", limits=DEFAULTISH)
    with pytest.raises(EmptyDocumentError):
        preprocess_upload("notes.txt", b"   \n\n", limits=DEFAULTISH)
    with pytest.raises(EmptyDocumentError):
        preprocess_upload("guide.md", b"\n\n", limits=DEFAULTISH)


def test_extract_rejects_malformed_pdf_and_empty_text_pdf() -> None:
    with pytest.raises(InvalidDocumentError, match="malformed"):
        preprocess_upload("broken.pdf", b"%PDF-1.4\nnot-a-pdf", limits=DEFAULTISH)
    with pytest.raises(EmptyDocumentError, match="no extractable text"):
        preprocess_upload("blank.pdf", build_blank_pdf(), limits=DEFAULTISH)
    with pytest.raises(InvalidDocumentError, match="Encrypted"):
        preprocess_upload("secret.pdf", build_encrypted_pdf(), limits=DEFAULTISH)


def test_extract_enforces_pdf_page_and_character_limits() -> None:
    too_many_pages = build_text_pdf(["one", "two", "three", "four"])
    with pytest.raises(InvalidDocumentError, match="page count"):
        preprocess_upload("long.pdf", too_many_pages, limits=LIMITS)

    long_text = build_text_pdf(["x" * 250])
    with pytest.raises(InvalidDocumentError, match="character count"):
        preprocess_upload("wide.pdf", long_text, limits=LIMITS)


def test_extract_pdf_stops_when_single_page_exceeds_character_limit() -> None:
    content = build_text_pdf(["y" * 250])
    with pytest.raises(InvalidDocumentError, match="character count"):
        preprocess_upload("single.pdf", content, "application/pdf", LIMITS)


class _BudgetProbePage:
    """Fake page that records whether extraction continued after a limit hit."""

    def __init__(self) -> None:
        self.follow_up_reached = False

    def extract_text(self, visitor_text=None, **_kwargs: object) -> str:
        if visitor_text is not None:
            visitor_text("z" * 25, None, None, None, 12)
            self.follow_up_reached = True
            visitor_text("later", None, None, None, 12)
        # A final-string-only check would accept this short result.
        return "ok"


def test_parse_pdf_stops_before_later_visitor_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = _BudgetProbePage()

    class _FakeReader:
        is_encrypted = False
        pages = [page]

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            return None

    monkeypatch.setattr("app.ingest.parse_pdf.PdfReader", _FakeReader)
    limits = IngestLimits(
        max_upload_bytes=1024,
        max_pdf_pages=10,
        max_extracted_characters=10,
        yaml_max_aliases=50,
        yaml_max_depth=40,
        yaml_max_nodes=20_000,
        yaml_max_expanded_visits=50_000,
    )

    with pytest.raises(InvalidDocumentError, match="character count"):
        parse_pdf(b"%PDF-fake", limits)
    assert page.follow_up_reached is False


def test_extract_rejects_arbitrary_and_invalid_openapi() -> None:
    with pytest.raises(InvalidDocumentError, match="OpenAPI"):
        preprocess_upload("data.json", b'{"hello": "world"}', limits=DEFAULTISH)
    with pytest.raises(InvalidDocumentError, match="paths"):
        preprocess_upload(
            "api.yaml",
            b"openapi: 3.0.3\ninfo:\n  title: Missing paths\n",
            limits=DEFAULTISH,
        )
    with pytest.raises(InvalidDocumentError, match="version"):
        preprocess_upload(
            "api.json",
            b'{"openapi":"2.0","paths":{}}',
            limits=DEFAULTISH,
        )


def test_extract_rejects_remote_openapi_refs() -> None:
    document = b"""
openapi: 3.0.3
info:
  title: Remote
  version: 1.0.0
paths:
  /pets:
    get:
      responses:
        "200":
          description: ok
          content:
            application/json:
              schema:
                $ref: "https://example.test/pet.yaml"
"""
    with pytest.raises(InvalidDocumentError, match="remote \\$ref"):
        preprocess_upload("api.yaml", document, limits=DEFAULTISH)


def test_extract_rejects_unsafe_yaml_and_complex_json() -> None:
    with pytest.raises(InvalidDocumentError, match="malformed or unsafe"):
        preprocess_upload(
            "api.yaml",
            b"!!python/object/apply:os.system ['echo hi']\n",
            limits=DEFAULTISH,
        )

    nested: dict[str, object] = {"openapi": "3.0.3", "paths": {}}
    current = nested
    for _ in range(45):
        child: dict[str, object] = {}
        current["child"] = child
        current = child
    with pytest.raises(InvalidDocumentError, match="depth"):
        preprocess_upload(
            "api.json",
            json.dumps(nested).encode(),
            limits=DEFAULTISH,
        )


def test_normalization_preserves_technical_content() -> None:
    raw = "\ufeffPOST /v1/items\r\n\r\n\r\n\r\nKeep_SnakeCase and `code`.\r\n"
    normalized = normalize_text(raw)
    assert normalized == "POST /v1/items\n\n\nKeep_SnakeCase and `code`."
    markdown = "# Title\n\n```\nline1\n\n\n\nline2\n```\n"
    assert "line1\n\n\n\nline2" in normalize_text(markdown, preserve_fences=True)


def test_extract_openapi_preserves_fenced_code_in_descriptions() -> None:
    document = b"""
openapi: 3.0.3
info:
  title: Fence API
  version: 1.0.0
  description: |
    Example payload:
    ```json
    {
      "id": "pet_1"
    }


    }
    ```
paths:
  /pets:
    get:
      operationId: listPets
      description: |
        Use this snippet:
        ```python
        print("listPets")


        print("done")
        ```
      responses:
        "200":
          description: ok
"""
    result = preprocess_upload("api.yaml", document, "application/yaml", DEFAULTISH)
    assert "```json" in result.text
    assert '"id": "pet_1"' in result.text
    assert "```python" in result.text
    assert 'print("listPets")' in result.text
    assert 'print("listPets")\n\n\nprint("done")' in result.text
    assert '{\n  "id": "pet_1"\n}\n\n\n}' in result.text


def test_extract_openapi_preserves_shared_yaml_references() -> None:
    document = b"""
openapi: 3.0.3
info:
  title: Shared refs
  version: 1.0.0
paths:
  /pets:
    get:
      operationId: listPets
      responses:
        "200":
          description: ok
components:
  schemas:
    Name: &name
      type: string
    Pet:
      type: object
      properties:
        first: *name
        last: *name
"""
    result = preprocess_upload("api.yaml", document, "application/yaml", DEFAULTISH)
    assert "Schema: Name" in result.text
    assert "first:" in result.text
    assert "last:" in result.text
    assert result.text.count("type: string") >= 2


@pytest.mark.parametrize(
    "document",
    [
        b"""
openapi: 3.0.3
info: &info
  title: Cycle
  version: 1.0.0
  description: *info
paths:
  /pets:
    get:
      responses:
        "200":
          description: ok
""",
        b"""
openapi: 3.0.3
info:
  title: Cycle tags
  version: 1.0.0
tags: &tags
  - name: pets
    related: *tags
paths:
  /pets:
    get:
      responses:
        "200":
          description: ok
""",
        b"""
openapi: 3.0.3
info:
  title: Cycle schema
  version: 1.0.0
paths:
  /pets:
    get:
      responses:
        "200":
          description: ok
components:
  schemas:
    Node: &node
      type: object
      properties:
        child: *node
""",
    ],
)
def test_extract_openapi_rejects_recursive_yaml_aliases(document: bytes) -> None:
    with pytest.raises(InvalidDocumentError, match="recursive YAML alias"):
        preprocess_upload("api.yaml", document, "application/yaml", DEFAULTISH)

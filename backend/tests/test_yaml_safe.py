from __future__ import annotations

import json

import pytest
from app.ingest.errors import InvalidDocumentError
from app.ingest.models import IngestLimits
from app.ingest.yaml_safe import load_json_bounded, load_yaml_bounded

LIMITS = IngestLimits(
    max_upload_bytes=10 * 1024 * 1024,
    max_pdf_pages=200,
    max_extracted_characters=1_000_000,
    yaml_max_aliases=5,
    yaml_max_depth=4,
    yaml_max_nodes=20,
    yaml_max_expanded_visits=15,
)


def test_load_yaml_accepts_simple_mapping() -> None:
    document = load_yaml_bounded("openapi: 3.0.3\npaths: {}\n", LIMITS)
    assert document["openapi"] == "3.0.3"
    assert document["paths"] == {}


def test_load_yaml_rejects_python_tags() -> None:
    with pytest.raises(InvalidDocumentError, match="malformed or unsafe"):
        load_yaml_bounded("!!python/object/apply:os.system ['echo hi']\n", LIMITS)


def test_load_yaml_rejects_alias_limit() -> None:
    text = "a: &a [1]\nb: [*a, *a, *a, *a, *a, *a]\n"
    with pytest.raises(InvalidDocumentError, match="alias"):
        load_yaml_bounded(text, LIMITS)


def test_load_yaml_rejects_depth_limit() -> None:
    text = "a:\n  b:\n    c:\n      d:\n        e: 1\n"
    with pytest.raises(InvalidDocumentError, match="depth"):
        load_yaml_bounded(text, LIMITS)


def test_load_yaml_rejects_node_limit() -> None:
    text = "\n".join(f"k{index}: {index}" for index in range(25))
    with pytest.raises(InvalidDocumentError, match="node"):
        load_yaml_bounded(text, LIMITS)


def test_load_yaml_rejects_expanded_visits() -> None:
    text = "a: &a [1, 2, 3, 4]\nb: [*a, *a, *a]\n"
    with pytest.raises(InvalidDocumentError, match="expanded visit"):
        load_yaml_bounded(text, LIMITS)


def test_load_yaml_rejects_extra_document() -> None:
    with pytest.raises(InvalidDocumentError, match="malformed or unsafe"):
        load_yaml_bounded("a: 1\n---\nb: 2\n", LIMITS)


def test_load_yaml_rejects_alias_expanded_depth() -> None:
    limits = IngestLimits(
        max_upload_bytes=10 * 1024 * 1024,
        max_pdf_pages=200,
        max_extracted_characters=1_000_000,
        yaml_max_aliases=50,
        yaml_max_depth=4,
        yaml_max_nodes=20_000,
        yaml_max_expanded_visits=50_000,
    )
    text = "\n".join(
        [
            "n0: &n0",
            "  v: 0",
            "n1: &n1",
            "  child: *n0",
            "n2: &n2",
            "  child: *n1",
            "n3: &n3",
            "  child: *n2",
            "n4: &n4",
            "  child: *n3",
            "n5: &n5",
            "  child: *n4",
        ]
    )
    with pytest.raises(InvalidDocumentError, match="depth"):
        load_yaml_bounded(text, limits)


def test_load_yaml_accepts_recursive_aliases() -> None:
    limits = IngestLimits(
        max_upload_bytes=10 * 1024 * 1024,
        max_pdf_pages=200,
        max_extracted_characters=1_000_000,
        yaml_max_aliases=50,
        yaml_max_depth=40,
        yaml_max_nodes=20_000,
        yaml_max_expanded_visits=50_000,
    )
    document = load_yaml_bounded("node: &node\n  self: *node\n  value: 1\n", limits)
    assert document["node"]["value"] == 1
    assert document["node"]["self"] is document["node"]


def test_load_json_rejects_depth_and_node_limits() -> None:
    nested = 1
    for _ in range(6):
        nested = {"child": nested}
    with pytest.raises(InvalidDocumentError, match="depth"):
        load_json_bounded(json.dumps(nested), LIMITS)

    wide = {f"k{index}": index for index in range(25)}
    with pytest.raises(InvalidDocumentError, match="node"):
        load_json_bounded(json.dumps(wide), LIMITS)


def test_load_json_rejects_malformed_json() -> None:
    with pytest.raises(InvalidDocumentError, match="malformed"):
        load_json_bounded("{", LIMITS)

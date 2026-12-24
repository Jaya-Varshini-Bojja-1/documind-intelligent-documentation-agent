"""Bounded YAML and JSON loading for untrusted OpenAPI documents."""

from __future__ import annotations

import json
from typing import Any

import yaml
from yaml.events import AliasEvent

from app.ingest.errors import InvalidDocumentError
from app.ingest.models import IngestLimits


class BoundedSafeLoader(yaml.SafeLoader):
    """SafeLoader that enforces alias, depth, and node limits while composing."""

    def __init__(
        self,
        stream: str,
        *,
        max_aliases: int,
        max_depth: int,
        max_nodes: int,
    ) -> None:
        super().__init__(stream)
        self.max_aliases = max_aliases
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.alias_count = 0
        self.node_count = 0
        self.depth = 0

    def compose_node(
        self, parent: yaml.nodes.Node | None, index: int
    ) -> yaml.nodes.Node:
        if self.check_event(AliasEvent):
            self.alias_count += 1
            if self.alias_count > self.max_aliases:
                raise InvalidDocumentError("YAML alias count exceeded")
            return super().compose_node(parent, index)

        self.node_count += 1
        if self.node_count > self.max_nodes:
            raise InvalidDocumentError("YAML node count exceeded")

        self.depth += 1
        if self.depth > self.max_depth:
            raise InvalidDocumentError("YAML nesting depth exceeded")
        try:
            node = super().compose_node(parent, index)
        finally:
            self.depth -= 1
        return node


def load_yaml_bounded(text: str, limits: IngestLimits) -> Any:
    """Load a single YAML document with SafeLoader and configured bounds."""
    loader = BoundedSafeLoader(
        text,
        max_aliases=limits.yaml_max_aliases,
        max_depth=limits.yaml_max_depth,
        max_nodes=limits.yaml_max_nodes,
    )
    try:
        document = loader.get_single_data()
    except InvalidDocumentError:
        raise
    except yaml.YAMLError as exc:
        raise InvalidDocumentError("YAML document is malformed or unsafe") from exc
    finally:
        loader.dispose()

    if document is None:
        raise InvalidDocumentError("YAML document is empty")
    enforce_expanded_limits(
        document,
        max_visits=limits.yaml_max_expanded_visits,
        max_depth=limits.yaml_max_depth,
        kind="YAML",
    )
    return document


def load_json_bounded(text: str, limits: IngestLimits) -> Any:
    """Parse JSON and apply the same structural complexity limits as YAML."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidDocumentError("JSON document is malformed") from exc
    enforce_structure_limits(
        document,
        max_depth=limits.yaml_max_depth,
        max_nodes=limits.yaml_max_nodes,
        max_visits=limits.yaml_max_expanded_visits,
        kind="JSON",
    )
    return document


def enforce_expanded_limits(
    document: Any,
    *,
    max_visits: int,
    max_depth: int,
    kind: str,
) -> None:
    """Walk the constructed graph, counting alias reuse and expanded depth."""
    visits = 0
    visiting: set[int] = set()

    def walk(value: Any, depth: int) -> None:
        nonlocal visits
        visits += 1
        if visits > max_visits:
            raise InvalidDocumentError(f"{kind} expanded visit count exceeded")
        if depth > max_depth:
            raise InvalidDocumentError(f"{kind} nesting depth exceeded")
        if isinstance(value, dict):
            marker = id(value)
            if marker in visiting:
                return
            visiting.add(marker)
            for key, item in value.items():
                walk(key, depth + 1)
                walk(item, depth + 1)
            visiting.remove(marker)
        elif isinstance(value, list):
            marker = id(value)
            if marker in visiting:
                return
            visiting.add(marker)
            for item in value:
                walk(item, depth + 1)
            visiting.remove(marker)

    walk(document, 1)


def enforce_expanded_visits(document: Any, max_visits: int, *, kind: str) -> None:
    enforce_expanded_limits(
        document,
        max_visits=max_visits,
        max_depth=10**9,
        kind=kind,
    )


def enforce_structure_limits(
    document: Any,
    *,
    max_depth: int,
    max_nodes: int,
    max_visits: int,
    kind: str,
) -> None:
    nodes = 0

    def walk(value: Any, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise InvalidDocumentError(f"{kind} node count exceeded")
        if depth > max_depth:
            raise InvalidDocumentError(f"{kind} nesting depth exceeded")
        if isinstance(value, dict):
            for key, item in value.items():
                walk(key, depth + 1)
                walk(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                walk(item, depth + 1)

    walk(document, 1)
    enforce_expanded_limits(
        document,
        max_visits=max_visits,
        max_depth=max_depth,
        kind=kind,
    )

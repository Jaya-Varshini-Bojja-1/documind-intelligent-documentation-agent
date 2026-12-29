"""OpenAPI YAML/JSON validation and structured text extraction."""

from __future__ import annotations

import re
from typing import Any

from app.ingest.errors import EmptyDocumentError, InvalidDocumentError
from app.ingest.models import ExtractedSection, IngestLimits
from app.ingest.normalize import decode_utf8, normalize_text
from app.ingest.yaml_safe import load_json_bounded, load_yaml_bounded

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
OPENAPI_3_RE = re.compile(r"^3\.(0|1)(\.\d+)?$")
MAX_REF_DEPTH = 8


def parse_openapi(
    content: bytes,
    extension: str,
    limits: IngestLimits,
) -> tuple[str, tuple[ExtractedSection, ...], str]:
    text = decode_utf8(content)
    if extension == ".json":
        document = load_json_bounded(text, limits)
    else:
        document = load_yaml_bounded(text, limits)

    version = _validate_openapi_document(document)
    _reject_remote_refs(document)
    sections = tuple(_extract_sections(document, version))
    if not sections:
        raise EmptyDocumentError("OpenAPI document has no extractable text")

    extracted = normalize_text(
        "\n\n".join(section.text for section in sections),
        preserve_fences=True,
    )
    if not extracted.strip():
        raise EmptyDocumentError("OpenAPI document has no extractable text")
    if len(extracted) > limits.max_extracted_characters:
        raise InvalidDocumentError("Extracted character count exceeded")
    return extracted, sections, version


def _validate_openapi_document(document: Any) -> str:
    if not isinstance(document, dict):
        raise InvalidDocumentError("OpenAPI document must be an object")
    if "paths" not in document or not isinstance(document["paths"], dict):
        raise InvalidDocumentError("OpenAPI document is missing a paths object")

    if "openapi" in document:
        version = str(document["openapi"]).strip()
        if not OPENAPI_3_RE.match(version):
            raise InvalidDocumentError("Unsupported OpenAPI version")
        return version
    if "swagger" in document:
        version = str(document["swagger"]).strip()
        if version != "2.0":
            raise InvalidDocumentError("Unsupported OpenAPI version")
        return f"swagger {version}"
    raise InvalidDocumentError("Document is not a supported OpenAPI specification")


def _reject_remote_refs(value: Any, visiting: set[int] | None = None) -> None:
    if visiting is None:
        visiting = set()
    if isinstance(value, dict):
        marker = id(value)
        if marker in visiting:
            return
        visiting.add(marker)
        ref = value.get("$ref")
        if isinstance(ref, str) and not ref.startswith("#/"):
            raise InvalidDocumentError("OpenAPI document contains a remote $ref")
        for item in value.values():
            _reject_remote_refs(item, visiting)
        visiting.remove(marker)
    elif isinstance(value, list):
        marker = id(value)
        if marker in visiting:
            return
        visiting.add(marker)
        for item in value:
            _reject_remote_refs(item, visiting)
        visiting.remove(marker)


def _extract_sections(document: dict[str, Any], version: str) -> list[ExtractedSection]:
    sections: list[ExtractedSection] = []
    info_text = _render_info(document, version)
    if info_text.strip():
        sections.append(ExtractedSection(text=info_text, section_kind="openapi_info"))

    paths = document.get("paths", {})
    for path in sorted(paths):
        item = paths[path]
        if not isinstance(item, dict):
            continue
        path_item = _resolve_local(document, item)
        if not isinstance(path_item, dict):
            sections.append(
                ExtractedSection(
                    text=f"Path: {path}\n{_render_value(path_item)}",
                    section_kind="openapi_other",
                    openapi_path=str(path),
                )
            )
            continue
        path_params = path_item.get("parameters")
        for method in HTTP_METHODS:
            operation = path_item.get(method)
            if not isinstance(operation, dict):
                continue
            resolved = _resolve_local(document, operation)
            if not isinstance(resolved, dict):
                resolved = operation
            operation_id = resolved.get("operationId")
            operation_id_text = (
                str(operation_id) if isinstance(operation_id, str) else None
            )
            sections.append(
                ExtractedSection(
                    text=_render_operation(
                        document,
                        str(path),
                        method,
                        resolved,
                        path_params,
                    ),
                    section_kind="openapi_operation",
                    heading_path=f"{method.upper()} {path}",
                    openapi_method=method.upper(),
                    openapi_path=str(path),
                    openapi_operation_id=operation_id_text,
                )
            )

    schemas = _schema_map(document)
    for name in sorted(schemas):
        schema = _resolve_local(document, schemas[name])
        sections.append(
            ExtractedSection(
                text=f"Schema: {name}\n{_render_schema(document, schema)}",
                section_kind="openapi_schema",
                heading_path=f"Schema {name}",
            )
        )

    extras = _render_extras(document)
    if extras.strip():
        sections.append(ExtractedSection(text=extras, section_kind="openapi_other"))
    return sections


def _schema_map(document: dict[str, Any]) -> dict[str, Any]:
    components = document.get("components")
    if isinstance(components, dict) and isinstance(components.get("schemas"), dict):
        return components["schemas"]
    definitions = document.get("definitions")
    if isinstance(definitions, dict):
        return definitions
    return {}


def _render_info(document: dict[str, Any], version: str) -> str:
    raw_info = document.get("info")
    info: dict[str, Any] = raw_info if isinstance(raw_info, dict) else {}
    lines = [f"OpenAPI {version}"]
    for key in ("title", "version", "description", "termsOfService"):
        if key in info and info[key] not in (None, ""):
            lines.append(f"{key}: {_scalar(info[key])}")
    contact = info.get("contact")
    if isinstance(contact, dict):
        lines.append(f"contact: {_render_value(contact)}")
    license_info = info.get("license")
    if isinstance(license_info, dict):
        lines.append(f"license: {_render_value(license_info)}")
    for key in ("host", "basePath", "schemes"):
        if key in document:
            lines.append(f"{key}: {_render_value(document[key])}")
    servers = document.get("servers")
    if isinstance(servers, list) and servers:
        lines.append("servers:")
        for server in servers:
            lines.append(f"  - {_render_value(server)}")
    return "\n".join(lines)


def _render_operation(
    document: dict[str, Any],
    path: str,
    method: str,
    operation: dict[str, Any],
    path_params: Any,
) -> str:
    lines = [f"{method.upper()} {path}"]
    if operation.get("operationId"):
        lines.append(f"operationId: {operation['operationId']}")
    for key in ("summary", "description", "deprecated"):
        if key in operation and operation[key] not in (None, ""):
            lines.append(f"{key}: {_scalar(operation[key])}")
    tags = operation.get("tags")
    if isinstance(tags, list) and tags:
        lines.append("tags: " + ", ".join(_scalar(tag) for tag in tags))

    parameters = []
    if isinstance(path_params, list):
        parameters.extend(path_params)
    if isinstance(operation.get("parameters"), list):
        parameters.extend(operation["parameters"])
    if parameters:
        lines.append("parameters:")
        for parameter in parameters:
            resolved = _resolve_local(document, parameter)
            lines.append(_indent(_render_parameter(document, resolved), 2))

    request_body = operation.get("requestBody")
    if request_body is not None:
        lines.append("requestBody:")
        lines.append(
            _indent(
                _render_request_body(document, _resolve_local(document, request_body)),
                2,
            )
        )

    responses = operation.get("responses")
    if isinstance(responses, dict) and responses:
        lines.append("responses:")
        for status in sorted(responses, key=str):
            response = _resolve_local(document, responses[status])
            lines.append(f"  {status}:")
            lines.append(_indent(_render_response(document, response), 4))
    return "\n".join(lines)


def _render_parameter(document: dict[str, Any], parameter: Any) -> str:
    if not isinstance(parameter, dict):
        return _render_value(parameter)
    lines = []
    for key in ("name", "in", "required", "description"):
        if key in parameter and parameter[key] not in (None, ""):
            lines.append(f"{key}: {_scalar(parameter[key])}")
    if "schema" in parameter:
        lines.append("schema:")
        lines.append(
            _indent(
                _render_schema(document, _resolve_local(document, parameter["schema"])),
                2,
            )
        )
    elif "type" in parameter:
        lines.append(f"type: {_scalar(parameter['type'])}")
    return "\n".join(lines) if lines else _render_value(parameter)


def _render_request_body(document: dict[str, Any], body: Any) -> str:
    if not isinstance(body, dict):
        return _render_value(body)
    lines = []
    for key in ("description", "required"):
        if key in body and body[key] not in (None, ""):
            lines.append(f"{key}: {_scalar(body[key])}")
    content = body.get("content")
    if isinstance(content, dict):
        lines.append("content:")
        for media_type in sorted(content):
            media = content[media_type]
            lines.append(f"  {media_type}:")
            if isinstance(media, dict) and "schema" in media:
                lines.append(
                    _indent(
                        _render_schema(
                            document, _resolve_local(document, media["schema"])
                        ),
                        4,
                    )
                )
            else:
                lines.append(_indent(_render_value(media), 4))
    return "\n".join(lines) if lines else _render_value(body)


def _render_response(document: dict[str, Any], response: Any) -> str:
    if not isinstance(response, dict):
        return _render_value(response)
    lines = []
    if response.get("description"):
        lines.append(f"description: {_scalar(response['description'])}")
    content = response.get("content")
    if isinstance(content, dict):
        lines.append("content:")
        for media_type in sorted(content):
            media = content[media_type]
            lines.append(f"  {media_type}:")
            if isinstance(media, dict) and "schema" in media:
                lines.append(
                    _indent(
                        _render_schema(
                            document, _resolve_local(document, media["schema"])
                        ),
                        4,
                    )
                )
    schema = response.get("schema")
    if schema is not None:
        lines.append("schema:")
        lines.append(
            _indent(_render_schema(document, _resolve_local(document, schema)), 2)
        )
    return "\n".join(lines) if lines else _render_value(response)


def _render_schema(
    document: dict[str, Any],
    schema: Any,
    depth: int = 0,
    visiting: set[int] | None = None,
) -> str:
    if visiting is None:
        visiting = set()
    if depth > MAX_REF_DEPTH:
        return _render_value(schema, visiting)
    schema = _resolve_local(document, schema, depth=depth)
    if not isinstance(schema, dict):
        return _render_value(schema, visiting)

    marker = id(schema)
    if marker in visiting:
        raise InvalidDocumentError("OpenAPI document contains a recursive YAML alias")
    visiting.add(marker)
    try:
        lines: list[str] = []
        if "$ref" in schema:
            lines.append(f"$ref: {schema['$ref']}")
        for key in (
            "title",
            "type",
            "format",
            "description",
            "nullable",
            "enum",
            "required",
            "default",
            "example",
        ):
            if key in schema and schema[key] not in (None, ""):
                lines.append(f"{key}: {_render_value(schema[key], visiting)}")
        properties = schema.get("properties")
        if isinstance(properties, dict):
            lines.append("properties:")
            for name in sorted(properties):
                lines.append(f"  {name}:")
                lines.append(
                    _indent(
                        _render_schema(document, properties[name], depth + 1, visiting),
                        4,
                    )
                )
        items = schema.get("items")
        if items is not None:
            lines.append("items:")
            lines.append(
                _indent(_render_schema(document, items, depth + 1, visiting), 2)
            )
        for key in ("allOf", "anyOf", "oneOf"):
            group = schema.get(key)
            if isinstance(group, list):
                lines.append(f"{key}:")
                for item in group:
                    lines.append("  -")
                    lines.append(
                        _indent(
                            _render_schema(document, item, depth + 1, visiting),
                            4,
                        )
                    )
        additional = schema.get("additionalProperties")
        if additional is not None:
            lines.append("additionalProperties:")
            lines.append(
                _indent(
                    _render_schema(document, additional, depth + 1, visiting),
                    2,
                )
            )
        rendered = "\n".join(lines) if lines else None
    finally:
        visiting.remove(marker)
    if rendered is None:
        return _render_value(schema, visiting)
    return rendered


def _render_extras(document: dict[str, Any]) -> str:
    lines: list[str] = []
    tags = document.get("tags")
    if isinstance(tags, list) and tags:
        lines.append("tags:")
        for tag in tags:
            lines.append(f"  - {_render_value(tag)}")
    external = document.get("externalDocs")
    if isinstance(external, dict):
        lines.append(f"externalDocs: {_render_value(external)}")
    return "\n".join(lines)


def _resolve_local(
    document: dict[str, Any],
    value: Any,
    *,
    depth: int = 0,
    seen: set[str] | None = None,
) -> Any:
    if not isinstance(value, dict) or "$ref" not in value:
        return value
    ref = value["$ref"]
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise InvalidDocumentError("OpenAPI document contains a remote $ref")
    if seen is None:
        seen = set()
    if depth >= MAX_REF_DEPTH or ref in seen:
        return {"$ref": ref}
    target = _lookup_pointer(document, ref)
    if target is None:
        return {"$ref": ref}
    seen.add(ref)
    resolved = _resolve_local(document, target, depth=depth + 1, seen=seen)
    seen.remove(ref)
    if isinstance(resolved, dict):
        merged = dict(resolved)
        for key, item in value.items():
            if key != "$ref":
                merged[key] = item
        return merged
    return resolved


def _lookup_pointer(document: Any, ref: str) -> Any:
    current = document
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and part in current:
            current = current[part]
            continue
        if isinstance(current, list) and part.isdigit():
            index = int(part)
            if 0 <= index < len(current):
                current = current[index]
                continue
        return None
    return current


def _render_value(value: Any, visiting: set[int] | None = None) -> str:
    if visiting is None:
        visiting = set()
    if isinstance(value, dict):
        marker = id(value)
        if marker in visiting:
            raise InvalidDocumentError(
                "OpenAPI document contains a recursive YAML alias"
            )
        visiting.add(marker)
        try:
            if "$ref" in value and len(value) == 1:
                return f"$ref: {value['$ref']}"
            parts = [
                f"{key}: {_render_value(value[key], visiting)}"
                for key in sorted(value, key=str)
            ]
            return "; ".join(parts)
        finally:
            visiting.remove(marker)
    if isinstance(value, list):
        marker = id(value)
        if marker in visiting:
            raise InvalidDocumentError(
                "OpenAPI document contains a recursive YAML alias"
            )
        visiting.add(marker)
        try:
            return ", ".join(_render_value(item, visiting) for item in value)
        finally:
            visiting.remove(marker)
    return _scalar(value, visiting)


def _scalar(value: Any, visiting: set[int] | None = None) -> str:
    if isinstance(value, (dict, list)):
        return _render_value(value, visiting)
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def _indent(text: str, spaces: int) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line if line else line for line in text.split("\n"))

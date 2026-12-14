"""Zero-dependency stdlib JSON Schema Draft 2020-12 validator for the 4 Core IRs + RunManifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DRAFT_2020_12_META_URI = "https://json-schema.org/draft/2020-12/schema"

SCHEMA_FILES: dict[str, str] = {
    "workload_ir": "workload_ir.schema.json",
    "hardware_performance_ir": "hardware_performance_ir.schema.json",
    "mapping_ir": "mapping_ir.schema.json",
    "result_evidence_ir": "result_evidence_ir.schema.json",
    "run_manifest": "run_manifest.schema.json",
}


def schemas_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "schemas"


def load_ir_schema(schema_name: str) -> dict[str, Any]:
    fname = SCHEMA_FILES.get(schema_name, schema_name)
    path = schemas_dir() / fname
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref: {ref}")
    cur: Any = root
    for part in ref[2:].split("/"):
        cur = cur[part]
    if not isinstance(cur, dict):
        raise ValueError(f"$ref {ref} did not resolve to a schema object")
    return cur


def _matches_json_type(instance: Any, expected: str) -> bool:
    if expected == "null":
        return instance is None
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if expected == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "object":
        return isinstance(instance, dict)
    return False


def _validate_node(
    instance: Any,
    schema: dict[str, Any],
    root: dict[str, Any],
    path: str,
    errors: list[str],
) -> None:
    if "$ref" in schema:
        target = _resolve_ref(str(schema["$ref"]), root)
        _validate_node(instance, target, root, path, errors)
        return

    if "anyOf" in schema:
        branches = schema["anyOf"]
        branch_ok = False
        for branch in branches:
            sub_errors: list[str] = []
            _validate_node(instance, branch, root, path, sub_errors)
            if not sub_errors:
                branch_ok = True
                break
        if not branch_ok:
            errors.append(f"{path}: value {instance!r} failed all anyOf branches")
        return

    if "oneOf" in schema:
        branches = schema["oneOf"]
        matched = 0
        for branch in branches:
            sub_errors: list[str] = []
            _validate_node(instance, branch, root, path, sub_errors)
            if not sub_errors:
                matched += 1
        if matched != 1:
            errors.append(f"{path}: value matched {matched} oneOf branches (expected exactly 1)")
        return

    if "type" in schema:
        allowed = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_json_type(instance, t) for t in allowed):
            errors.append(f"{path}: expected type {allowed}, got {type(instance).__name__} ({instance!r})")
            return

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']}")

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: value {instance!r} != const {schema['const']!r}")

    if isinstance(instance, str) and "minLength" in schema and len(instance) < int(schema["minLength"]):
        errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(instance):
            _validate_node(item, item_schema, root, f"{path}[{idx}]", errors)

    if isinstance(instance, dict):
        for req in schema.get("required", ()):
            if req not in instance:
                errors.append(f"{path}: missing required property '{req}'")
        props: dict[str, Any] = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for key, val in instance.items():
            child_path = f"{path}.{key}"
            if key in props:
                _validate_node(val, props[key], root, child_path, errors)
            elif addl is False:
                errors.append(f"{path}: unexpected additional property '{key}'")
            elif isinstance(addl, dict):
                _validate_node(val, addl, root, child_path, errors)


def validate_against_schema(instance: Any, schema: dict[str, Any]) -> list[str]:
    """Validate a JSON-decoded object against a Draft 2020-12 schema using pure stdlib."""
    errors: list[str] = []
    if schema.get("$schema") != DRAFT_2020_12_META_URI:
        errors.append(f"Schema $schema must be {DRAFT_2020_12_META_URI!r}, got {schema.get('$schema')!r}")
    _validate_node(instance, schema, schema, "$", errors)
    return errors

"""A zero-dependency JSON Schema subset validator.

Supported keywords: ``type``, ``required``, ``properties``, ``enum``,
``minimum``, ``maximum``, ``minLength``, ``maxLength``, ``items`` and
``additionalProperties`` (boolean form). Every failure is reported with a
JSON-path-style location such as ``$.items[2].name`` so callers can point
at the exact offending value.
"""
from __future__ import annotations

from typing import Any

from .errors import SchemaValidationError

_TYPE_CHECKS: dict[str, Any] = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "null": lambda v: v is None,
}


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def validate(instance: Any, schema: dict[str, Any] | None, path: str = "$") -> list[str]:
    """Validate ``instance`` against ``schema``; return a list of errors.

    An empty list means the instance is valid. Each error is prefixed with
    its location, e.g. ``$.age: expected integer, got string``.
    """
    errors: list[str] = []
    if not schema:
        return errors

    expected_type = schema.get("type")
    if expected_type is not None:
        check = _TYPE_CHECKS.get(expected_type)
        if check is not None and not check(instance):
            errors.append(
                f"{path}: expected {expected_type}, got {_type_name(instance)}"
            )
            # Further keyword checks assume the declared type; stop here.
            return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} is not in enum {schema['enum']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} is less than minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} is greater than maximum {schema['maximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(
                f"{path}: string length {len(instance)} is less than minLength {schema['minLength']}"
            )
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(
                f"{path}: string length {len(instance)} exceeds maxLength {schema['maxLength']}"
            )

    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}.{key}: required property is missing")
        properties = schema.get("properties", {})
        for key, subschema in properties.items():
            if key in instance:
                errors.extend(validate(instance[key], subschema, f"{path}.{key}"))
        if schema.get("additionalProperties") is False:
            for key in instance:
                if key not in properties:
                    errors.append(f"{path}.{key}: additional property is not allowed")

    if isinstance(instance, list) and "items" in schema:
        for index, item in enumerate(instance):
            errors.extend(validate(item, schema["items"], f"{path}[{index}]"))

    return errors


def validate_or_raise(instance: Any, schema: dict[str, Any] | None, path: str = "$") -> None:
    """Validate and raise :class:`SchemaValidationError` on any failure."""
    errors = validate(instance, schema, path)
    if errors:
        raise SchemaValidationError(errors)

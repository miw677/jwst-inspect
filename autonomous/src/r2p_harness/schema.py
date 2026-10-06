"""We load the record schema beside this module and refuse any table or document that does not match it."""

from __future__ import annotations

import functools
import json
import math
import re
from pathlib import Path

SCHEMA_VERSION = "r2p-records-v1"
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "r2p_v1.json"
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_INT = re.compile(r"^-?[0-9]+$")
_FLOAT = re.compile(r"^[-+]?(([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?|nan|inf)$", re.IGNORECASE)
_BOOL_STRINGS = ("true", "false")
_SCALAR_TYPES = ("hex16", "hex64", "int", "float", "bool")


@functools.lru_cache(maxsize=1)
def load_schema() -> dict:
    """We read the schema file once and check that it declares the version this module implements and names only known types."""
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"schema file missing: {SCHEMA_PATH}")
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        doc = json.load(fh)
    detected = doc.get("schema_version")
    if detected != SCHEMA_VERSION:
        raise ValueError(f"schema version mismatch: file {SCHEMA_PATH} declares {detected!r}, module expects {SCHEMA_VERSION!r}")
    enums = doc["enums"]
    for table, spec in doc["tables"].items():
        cols = spec["columns"]
        if len(cols) != len(set(cols)):
            raise ValueError(f"schema table {table} repeats a column name")
        missing_keys = [k for k in spec["keys"] if k not in cols]
        if missing_keys:
            raise ValueError(f"schema table {table} names key columns absent from its columns: {missing_keys}")
        for column, type_name in spec.get("types", {}).items():
            if column not in cols:
                raise ValueError(f"schema table {table} types column {column!r} absent from its columns")
            if type_name not in _SCALAR_TYPES and type_name not in enums:
                raise ValueError(f"schema table {table} column {column!r} has unknown type {type_name!r}; known {list(_SCALAR_TYPES) + sorted(enums)}")
    print(f"schema loaded path={SCHEMA_PATH} version={detected} tables={len(doc['tables'])} documents={len(doc['documents'])} enums={len(enums)}", flush=True)
    return doc


def tables() -> list[str]:
    """We list every table name the schema defines."""
    return list(load_schema()["tables"])


def documents() -> list[str]:
    """We list every JSON document name the schema defines."""
    return list(load_schema()["documents"])


def columns(table: str) -> list[str]:
    """We return the exact ordered column list of TABLE."""
    return list(_table(table)["columns"])


def keys(table: str) -> list[str]:
    """We return the key columns of TABLE in schema order."""
    return list(_table(table)["keys"])


def types(table: str) -> dict[str, str]:
    """We return the typed columns of TABLE mapped to their type names."""
    return dict(_table(table).get("types", {}))


def enum_values(name: str) -> list[str]:
    """We return the allowed values of the named enumeration."""
    enums = load_schema()["enums"]
    if name not in enums:
        raise ValueError(f"unknown enum {name!r}; known {sorted(enums)}")
    return list(enums[name])


def validate_table(name: str, rows: list[dict]) -> int:
    """We refuse ROWS of table NAME on the first missing column, unknown column, bad typed value or duplicate key, and return the row count."""
    spec = _table(name)
    expected = spec["columns"]
    expected_set = set(expected)
    key_columns = spec["keys"]
    typed = spec.get("types", {})
    if not isinstance(rows, list):
        raise ValueError(f"table {name}: rows must be a list, detected {type(rows).__name__}")
    seen: dict[tuple, int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"table {name} row {index}: expected dict, detected {type(row).__name__}")
        for column in expected:
            if column not in row:
                raise ValueError(f"table {name} row {index}: missing column {column!r}")
        for column in row:
            if column not in expected_set:
                raise ValueError(f"table {name} row {index}: unknown column {column!r}; schema has {len(expected)} columns")
        for column, type_name in typed.items():
            _check_type(name, index, column, type_name, row[column], required=column in key_columns)
        for column in key_columns:
            if _is_missing(row[column]):
                raise ValueError(f"table {name} row {index}: key column {column!r} is empty")
        key = tuple(str(row[column]) for column in key_columns)
        if key in seen:
            raise ValueError(f"table {name} row {index}: duplicate key {dict(zip(key_columns, key))} first seen at row {seen[key]}")
        seen[key] = index
    print(f"schema validate table={name} rows={len(rows)} columns={len(expected)} keys={key_columns} typed={len(typed)} ok", flush=True)
    return len(rows)


def validate_document(name: str, obj: dict) -> dict:
    """We refuse document NAME on the first missing required key, wrong nested shape or disallowed enum value, and return OBJ."""
    spec = _document(name)
    if not isinstance(obj, dict):
        raise ValueError(f"document {name}: expected dict, detected {type(obj).__name__}")
    for key in spec["required_keys"]:
        if key not in obj:
            raise ValueError(f"document {name}: missing required key {key!r}")
    enums = spec.get("enums", {})
    for field, allowed in enums.items():
        if "." not in field and obj[field] not in allowed:
            raise ValueError(f"document {name}: key {field!r} is {obj[field]!r}, allowed {allowed}")
    for field, item_spec in spec.get("items", {}).items():
        _check_items(name, obj, field, item_spec, enums)
    print(f"schema validate document={name} keys={len(obj)} required={len(spec['required_keys'])} ok", flush=True)
    return obj


def _table(table: str) -> dict:
    """We fetch one table spec or name the known tables."""
    doc = load_schema()
    if table not in doc["tables"]:
        raise ValueError(f"unknown table {table!r}; known {sorted(doc['tables'])}")
    return doc["tables"][table]


def _document(name: str) -> dict:
    """We fetch one document spec or name the known documents."""
    doc = load_schema()
    if name not in doc["documents"]:
        raise ValueError(f"unknown document {name!r}; known {sorted(doc['documents'])}")
    return doc["documents"][name]


def _is_missing(value) -> bool:
    """We treat None and the empty string as a missing value."""
    return value is None or (isinstance(value, str) and value == "")


def _check_type(table: str, index: int, column: str, type_name: str, value, required: bool) -> None:
    """We check one typed cell, allowing an empty cell only outside the key columns."""
    if _is_missing(value):
        if required:
            raise ValueError(f"table {table} row {index}: key column {column!r} is empty")
        return
    enums = load_schema()["enums"]
    is_bool = isinstance(value, bool)
    if type_name == "hex16":
        ok = isinstance(value, str) and bool(_HEX16.match(value))
    elif type_name == "hex64":
        ok = isinstance(value, str) and bool(_HEX64.match(value))
    elif type_name == "int":
        ok = (isinstance(value, int) and not is_bool) or (isinstance(value, str) and bool(_INT.match(value)))
    elif type_name == "float":
        ok = (isinstance(value, (int, float)) and not is_bool and not (isinstance(value, float) and math.isnan(value))) or (isinstance(value, str) and bool(_FLOAT.match(value)))
    elif type_name == "bool":
        ok = is_bool or (isinstance(value, str) and value in _BOOL_STRINGS)
    elif type_name in enums:
        ok = isinstance(value, str) and value in enums[type_name]
    else:
        raise ValueError(f"table {table}: column {column!r} has unknown type {type_name!r} in the schema file")
    if not ok:
        raise ValueError(f"table {table} row {index}: column {column!r} expects {type_name}, detected {value!r}")


def _check_items(name: str, obj: dict, field: str, item_spec: dict, enums: dict) -> None:
    """We check a nested object or list of objects named by a dotted FIELD path."""
    parts = field.split(".")
    containers = [obj]
    for part in parts[:-1]:
        next_containers = []
        for container in containers:
            value = container[part]
            next_containers.extend(value if isinstance(value, list) else [value])
        containers = next_containers
    leaf = parts[-1]
    for container in containers:
        value = container.get(leaf)
        if item_spec["kind"] == "object":
            items = [value]
            if not isinstance(value, dict):
                raise ValueError(f"document {name}: key {field!r} expects an object, detected {type(value).__name__}")
        else:
            if not isinstance(value, list):
                raise ValueError(f"document {name}: key {field!r} expects a list, detected {type(value).__name__}")
            items = value
        for position, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"document {name}: {field}[{position}] expects an object, detected {type(item).__name__}")
            for key in item_spec["required_keys"]:
                if key not in item:
                    raise ValueError(f"document {name}: {field}[{position}] missing required key {key!r}")
                allowed = enums.get(f"{field}.{key}")
                if allowed is not None and item[key] not in allowed:
                    raise ValueError(f"document {name}: {field}[{position}].{key} is {item[key]!r}, allowed {allowed}")

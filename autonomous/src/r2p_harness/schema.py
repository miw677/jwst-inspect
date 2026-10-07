"""We load the record schema beside this module and refuse any table or document that does not match it."""

from __future__ import annotations

import collections
import copy
import datetime
import functools
import json
import math
import re
from pathlib import Path

from r2p_harness import base

SCHEMA_VERSION = "r2p-records-v2"
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "r2p_v2.json"
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_INT = re.compile(r"^-?[0-9]+$")
_FLOAT = re.compile(r"^[-+]?(([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?|nan|inf)$", re.IGNORECASE)
_BOOL_STRINGS = ("true", "false")
_SCALAR_TYPES = ("hex16", "hex64", "int", "float", "bool", "timestamp")
_ITEM_KINDS = ("object", "list")
_PASSTHROUGH_KEYS = ("source", "required", "header_digest_table", "header_digest_column", "schema_column")
# the published schema lists these value sets for its readers; each is declared once in base.py and the file must list exactly that set
_BASE_ENUMS = {
    "launch_mode": tuple(base.LAUNCH_MODE_FLAGS),
    "renderer_code_name": tuple(base.RENDERER_CODE_NAMES.values()),
    "freeze_check": base.FREEZE_CHECK_VALUES,
    "capture_kind": base.CAPTURE_KINDS,
}
# the pass-through tables carry each launcher role under its role name, so their required columns are the base role tables
_BASE_REQUIRED = {"step_records": tuple(base.TELEMETRY_ROLES), "episode_records": tuple(base.EPISODE_ROLES)}


@functools.lru_cache(maxsize=1)
def load_schema() -> dict:
    """We read the schema file once and check that it declares the version this module implements and that every table, block and document spec is consistent."""
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"schema file missing: {SCHEMA_PATH}")
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        doc = json.load(fh)
    detected = doc.get("schema_version")
    if detected != SCHEMA_VERSION:
        raise ValueError(f"schema version mismatch: file {SCHEMA_PATH} declares {detected!r}, module expects {SCHEMA_VERSION!r}")
    enums = doc["enums"]
    for name, values in enums.items():
        if not isinstance(values, list) or not values or len(values) != len(set(values)) or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"schema enum {name!r} must be a non-empty list of unique non-empty strings, detected {values!r}")
    for table, spec in doc["tables"].items():
        _check_table_spec(doc, table, spec)
    for name, spec in doc["documents"].items():
        _check_document_spec(doc, name, spec)
    for name, values in _BASE_ENUMS.items():
        if sorted(enums.get(name) or []) != sorted(values):
            raise ValueError(f"schema enum {name!r} in {SCHEMA_PATH} lists {enums.get(name)!r}, detected against the base adapter's {list(values)!r}; base.py declares this value set, so the published schema must list the same values")
    for table, required in _BASE_REQUIRED.items():
        listed = ((doc["tables"].get(table) or {}).get("passthrough") or {}).get("required")
        if listed != list(required):
            raise ValueError(f"schema table {table} in {SCHEMA_PATH} requires launcher columns {listed!r}, detected against the base role names {list(required)!r}; the table carries every role under its role name, so the published schema must require exactly those")
    passthrough_tables = [table for table, spec in doc["tables"].items() if "passthrough" in spec]
    print(f"schema loaded path={SCHEMA_PATH} version={detected} tables={len(doc['tables'])} passthrough_tables={passthrough_tables} documents={len(doc['documents'])} enums={len(enums)}", flush=True)
    return doc


def tables() -> list[str]:
    """We list every table name the schema defines."""
    return list(load_schema()["tables"])


def documents() -> list[str]:
    """We list every JSON document name the schema defines."""
    return list(load_schema()["documents"])


def columns(table: str, header=None) -> list[str]:
    """We return the declared ordered columns of TABLE, which for a pass-through table are its harness prefix, followed by the launcher HEADER verbatim when one is given."""
    spec = _table(table)
    if header is None:
        return list(spec["columns"])
    block = spec.get("passthrough")
    if block is None:
        raise ValueError(f"table {table}: carries no launcher header, detected a header argument of {len(list(header))} columns")
    return list(spec["columns"]) + _check_header(table, block, spec["columns"], header)


def passthrough(table: str) -> dict | None:
    """We return a copy of the pass-through block of TABLE (source, required launcher columns, header digest table and column, launcher schema column), or None for a table whose columns are all declared."""
    block = _table(table).get("passthrough")
    return None if block is None else copy.deepcopy(block)


def launcher_header(table: str, header) -> list[str]:
    """We return the launcher header of a written pass-through TABLE header, refusing one that does not open with the harness prefix or breaks the block."""
    spec = _table(table)
    block = spec.get("passthrough")
    if block is None:
        raise ValueError(f"table {table}: carries no launcher header to split from a written header")
    written = list(header)
    prefix = spec["columns"]
    if written[:len(prefix)] != prefix:
        raise ValueError(f"table {table}: written header opens with {written[:len(prefix)]} instead of the harness prefix {prefix}")
    return _check_header(table, block, prefix, written[len(prefix):])


def keys(table: str) -> list[str]:
    """We return the key columns of TABLE in schema order."""
    return list(_table(table)["keys"])


def types(table: str) -> dict[str, str]:
    """We return the typed columns of TABLE, including typed required launcher columns, mapped to their type names."""
    return dict(_table(table).get("types", {}))


def enum_values(name: str) -> list[str]:
    """We return the allowed values of the named enumeration."""
    enums = load_schema()["enums"]
    if name not in enums:
        raise ValueError(f"unknown enum {name!r}; known {sorted(enums)}")
    return list(enums[name])


def document_versions(name: str) -> dict[str, str]:
    """We return the version keys document NAME is checked on and the value this harness expects for each."""
    return dict(_document(name).get("version_keys", {}))


def validate_table(name: str, rows: list[dict], passthrough: list[str] | None = None) -> int:
    """We refuse ROWS of table NAME on the first bad launcher header, missing column, unknown column, bad typed value or duplicate key, and return the row count."""
    spec = _table(name)
    block = spec.get("passthrough")
    prefix = spec["columns"]
    key_columns = spec["keys"]
    typed = spec.get("types", {})
    if not isinstance(rows, list):
        raise ValueError(f"table {name}: rows must be a list, detected {type(rows).__name__}")
    if passthrough is not None and block is None:
        raise ValueError(f"table {name}: carries no launcher header, detected a passthrough header of {len(list(passthrough))} columns")
    header: list[str] = []
    header_source = "declared"
    if block is not None and passthrough is not None:
        header, header_source = _check_header(name, block, prefix, passthrough), "given"
    elif block is not None and rows:
        # without a given header the first row names it and every later row must carry the same one
        header, header_source = _check_header(name, block, prefix, _row_header(name, prefix, rows[0])), "row 0"
    elif block is not None:
        header_source = "none"
    expected = list(prefix) + header
    expected_set = set(expected)
    context = "" if block is None else f"; the table holds {len(prefix)} prefix columns plus a launcher header of {len(header)} columns taken from {header_source}"
    seen: dict[tuple, int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"table {name} row {index}: expected dict, detected {type(row).__name__}")
        for column in expected:
            if column not in row:
                raise ValueError(f"table {name} row {index}: missing column {column!r}{context}")
        for column in row:
            if column not in expected_set:
                raise ValueError(f"table {name} row {index}: unknown column {column!r}; schema has {len(expected)} columns{context}")
        for column, type_name in typed.items():
            _check_type(name, index, column, type_name, row[column], required=column in key_columns)
        for column in key_columns:
            if _is_missing(row[column]):
                raise ValueError(f"table {name} row {index}: key column {column!r} is empty")
        key = tuple(str(row[column]) for column in key_columns)
        if key in seen:
            raise ValueError(f"table {name} row {index}: duplicate key {dict(zip(key_columns, key))} first seen at row {seen[key]}")
        seen[key] = index
    launcher = "" if block is None else f" prefix={len(prefix)} launcher_header={len(header)} header_source={header_source.replace(' ', '')}"
    print(f"schema validate table={name} rows={len(rows)} columns={len(expected)}{launcher} keys={key_columns} typed={len(typed)} ok", flush=True)
    return len(rows)


def validate_document(name: str, obj: dict) -> dict:
    """We refuse document NAME on a foreign version, then on the first missing required key, wrong nested shape or disallowed enum value, and return OBJ."""
    doc = load_schema()
    spec = _document(name)
    if not isinstance(obj, dict):
        raise ValueError(f"document {name}: expected dict, detected {type(obj).__name__}")
    _check_versions(name, spec, obj)
    for key in spec["required_keys"]:
        if key not in obj:
            raise ValueError(f"document {name}: missing required key {key!r}")
    enums = spec.get("enums", {})
    for field, allowed in enums.items():
        if "." not in field and field in obj:
            values = _enum_list(doc, name, field, allowed)
            if obj[field] not in values:
                raise ValueError(f"document {name}: key {field!r} is {obj[field]!r}, allowed {values}")
    for field, item_spec in spec.get("items", {}).items():
        _check_items(doc, name, obj, field, item_spec, enums)
    print(f"schema validate document={name} keys={len(obj)} required={len(spec['required_keys'])} versions={sorted(spec.get('version_keys', {}))} ok", flush=True)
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


def _check_table_spec(doc: dict, table: str, spec: dict) -> None:
    """We refuse a table spec whose columns repeat, whose pass-through block is malformed, or whose keys and types name unknown columns or types."""
    cols = spec["columns"]
    if not cols or len(cols) != len(set(cols)):
        raise ValueError(f"schema table {table} must list unique columns, detected {cols}")
    required: list[str] = []
    block = spec.get("passthrough")
    if block is not None:
        missing = [key for key in _PASSTHROUGH_KEYS if key not in block]
        if missing:
            raise ValueError(f"schema table {table} passthrough block lacks {missing}; expected keys {list(_PASSTHROUGH_KEYS)}")
        required = block["required"]
        if not required or len(required) != len(set(required)):
            raise ValueError(f"schema table {table} passthrough block must name unique required columns, detected {required}")
        overlap = [column for column in required if column in cols]
        if overlap:
            raise ValueError(f"schema table {table} passthrough block requires prefix columns {overlap}; required launcher columns sit after the prefix")
        target = doc["tables"].get(block["header_digest_table"])
        if target is None or "passthrough" in target:
            raise ValueError(f"schema table {table} passthrough block names digest table {block['header_digest_table']!r}, which is absent or itself pass-through")
        for key in ("header_digest_column", "schema_column"):
            if block[key] not in target["columns"]:
                raise ValueError(f"schema table {table} passthrough {key} {block[key]!r} is absent from table {block['header_digest_table']}")
        digest_type = target.get("types", {}).get(block["header_digest_column"])
        if digest_type != "hex64":
            raise ValueError(f"schema table {table} passthrough digest column {block['header_digest_column']!r} is typed {digest_type!r}, expected 'hex64'")
    known = set(cols) | set(required)
    missing_keys = [k for k in spec["keys"] if k not in known]
    if missing_keys:
        raise ValueError(f"schema table {table} names key columns absent from its columns and required launcher columns: {missing_keys}")
    for column, type_name in spec.get("types", {}).items():
        if column not in known:
            raise ValueError(f"schema table {table} types column {column!r} absent from its columns and required launcher columns")
        if type_name not in _SCALAR_TYPES and type_name not in doc["enums"]:
            raise ValueError(f"schema table {table} column {column!r} has unknown type {type_name!r}; known {list(_SCALAR_TYPES) + sorted(doc['enums'])}")


def _check_document_spec(doc: dict, name: str, spec: dict) -> None:
    """We refuse a document spec whose version keys are not required, whose items have an unknown kind, or whose enumerations name an unknown enum."""
    required = spec["required_keys"]
    if len(required) != len(set(required)):
        raise ValueError(f"schema document {name} repeats a required key: {required}")
    versions = spec.get("version_keys", {})
    unrequired = [key for key in versions if key not in required]
    if unrequired:
        raise ValueError(f"schema document {name} checks version keys {unrequired} that are not required keys")
    if "schema_version" in versions and versions["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema document {name} expects schema_version {versions['schema_version']!r}, module expects {SCHEMA_VERSION!r}")
    for field, item_spec in spec.get("items", {}).items():
        if item_spec.get("kind") not in _ITEM_KINDS:
            raise ValueError(f"schema document {name} item {field!r} has kind {item_spec.get('kind')!r}; known {list(_ITEM_KINDS)}")
        both = sorted(set(item_spec["required_keys"]) & set(item_spec.get("optional_keys", [])))
        if both:
            raise ValueError(f"schema document {name} item {field!r} lists keys as both required and optional: {both}")
    for field, allowed in spec.get("enums", {}).items():
        _enum_list(doc, name, field, allowed)


def _enum_list(doc: dict, name: str, field: str, allowed) -> list:
    """We resolve a document enumeration given inline as a list or by the name of a top-level enum."""
    if isinstance(allowed, str):
        if allowed not in doc["enums"]:
            raise ValueError(f"schema document {name} enumeration {field!r} names unknown enum {allowed!r}; known {sorted(doc['enums'])}")
        return list(doc["enums"][allowed])
    if not isinstance(allowed, list) or not allowed:
        raise ValueError(f"schema document {name} enumeration {field!r} must be a non-empty list or an enum name, detected {allowed!r}")
    return list(allowed)


def _check_header(table: str, block: dict, prefix: list[str], header) -> list[str]:
    """We refuse a launcher header that is not a list of unique non-empty names, repeats a prefix column or lacks a required column, and return it as a list."""
    if isinstance(header, (str, bytes)) or not hasattr(header, "__iter__"):
        raise ValueError(f"table {table}: launcher header must be a sequence of column names, detected {type(header).__name__}")
    names = list(header)
    bad = [column for column in names if not isinstance(column, str) or not column]
    if bad:
        raise ValueError(f"table {table}: launcher header holds empty or non-string column names {bad!r}")
    repeated = sorted(column for column, count in collections.Counter(names).items() if count > 1)
    if repeated:
        raise ValueError(f"table {table}: launcher header repeats columns {repeated}")
    clash = [column for column in names if column in prefix]
    if clash:
        raise ValueError(f"table {table}: launcher header repeats harness prefix columns {clash}; the prefix is {list(prefix)}")
    missing = [column for column in block["required"] if column not in names]
    if missing:
        raise ValueError(f"table {table}: launcher header of {len(names)} columns lacks required columns {missing}; the schema requires {len(block['required'])} from {block['source']}")
    return names


def _row_header(table: str, prefix: list[str], row) -> list[str]:
    """We read the launcher header of one row as its keys outside the harness prefix, in the row's order."""
    if not isinstance(row, dict):
        raise ValueError(f"table {table} row 0: expected dict, detected {type(row).__name__}")
    return [column for column in row if column not in prefix]


def _check_versions(name: str, spec: dict, obj: dict) -> None:
    """We refuse a document written under another schema or seed derivation version before any shape check, naming every differing version."""
    mismatches = [f"{key} {obj[key]!r} differs from this harness {expected!r}" for key, expected in spec.get("version_keys", {}).items() if key in obj and obj[key] != expected]
    if mismatches:
        raise ValueError(f"document {name}: {'; '.join(mismatches)}; a document written by another harness version is refused, never migrated")


def _is_missing(value) -> bool:
    """We treat None and the empty string as a missing value."""
    return value is None or (isinstance(value, str) and value == "")


def _is_offset_timestamp(text: str) -> bool:
    """We accept an ISO-8601 date and time that carries an explicit UTC offset."""
    try:
        parsed = datetime.datetime.fromisoformat(text)
    except ValueError:
        return False
    return parsed.utcoffset() is not None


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
    elif type_name == "timestamp":
        ok = isinstance(value, str) and _is_offset_timestamp(value)
    elif type_name in enums:
        ok = isinstance(value, str) and value in enums[type_name]
    else:
        raise ValueError(f"table {table}: column {column!r} has unknown type {type_name!r} in the schema file")
    if not ok:
        raise ValueError(f"table {table} row {index}: column {column!r} expects {type_name}, detected {value!r}")


def _check_items(doc: dict, name: str, obj: dict, field: str, item_spec: dict, enums: dict) -> None:
    """We check a nested object or list of objects named by a dotted FIELD path, with its required keys and any optional keys present."""
    parts = field.split(".")
    containers = [obj]
    for part in parts[:-1]:
        next_containers = []
        for container in containers:
            if not isinstance(container, dict):
                raise ValueError(f"document {name}: key {field!r} expects objects along its path, detected {type(container).__name__}")
            value = container[part]
            next_containers.extend(value if isinstance(value, list) else [value])
        containers = next_containers
    leaf = parts[-1]
    for container in containers:
        if not isinstance(container, dict):
            raise ValueError(f"document {name}: key {field!r} expects objects along its path, detected {type(container).__name__}")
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
                _check_item_enum(doc, name, field, position, key, item[key], enums)
            for key in item_spec.get("optional_keys", []):
                # an optional key may be absent or null; a present value obeys its enumeration
                if item.get(key) is not None:
                    _check_item_enum(doc, name, field, position, key, item[key], enums)


def _check_item_enum(doc: dict, name: str, field: str, position: int, key: str, value, enums: dict) -> None:
    """We refuse one nested value outside the enumeration declared for FIELD.KEY, when one is declared."""
    allowed = enums.get(f"{field}.{key}")
    if allowed is None:
        return
    values = _enum_list(doc, name, f"{field}.{key}", allowed)
    if value not in values:
        raise ValueError(f"document {name}: {field}[{position}].{key} is {value!r}, allowed {values}")

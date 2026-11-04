"""Standard-library validator for the explicit JSON-Schema subset used here.

Schemas remain ordinary Draft2020-12 JSON Schema for external tooling. This local
implementation uses no resolver, network access, installation or implicit defaults.
"""
from datetime import datetime
import math
import re

KEYS = {'$schema', '$id', 'type', 'additionalProperties', 'properties', 'required',
        'enum', 'const', 'minItems', 'maxItems', 'items', 'uniqueItems', 'minLength',
        'pattern', 'format', 'minimum', 'maximum', 'anyOf'}
TYPES = {'object', 'array', 'string', 'integer', 'number', 'boolean', 'null'}


def check_schema(schema):
    assert isinstance(schema, dict) and set(schema).issubset(KEYS)
    kinds = schema.get('type', [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    assert set(kinds).issubset(TYPES)
    if 'properties' in schema:
        assert schema.get('additionalProperties') is False
        assert set(schema.get('required', [])).issubset(schema['properties'])
        for child in schema['properties'].values():
            check_schema(child)
    if 'items' in schema:
        check_schema(schema['items'])
    for child in schema.get('anyOf', []):
        check_schema(child)
    if 'pattern' in schema:
        re.compile(schema['pattern'])
    assert schema.get('format') in [None, 'date-time']


def validate(value, schema, path='$'):
    if 'anyOf' in schema:
        for choice in schema['anyOf']:
            try:
                validate(value, choice, path)
                return
            except (AssertionError, ValueError, TypeError):
                pass
        raise ValueError(path + ': no allowed shape matches')
    numeric = type(value) in [int, float] and math.isfinite(value)
    matches = {'object': isinstance(value, dict), 'array': isinstance(value, list),
               'string': isinstance(value, str), 'integer': type(value) is int,
               'number': numeric, 'boolean': type(value) is bool, 'null': value is None}
    kinds = schema.get('type', [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    assert not kinds or any(matches[kind] for kind in kinds), path + ': wrong type'
    assert 'const' not in schema or (value == schema['const'] and (type(schema['const']) is not bool or type(value) is bool)), path + ': wrong constant'
    assert 'enum' not in schema or value in schema['enum'], path + ': value outside enum'
    if isinstance(value, dict):
        assert set(schema.get('required', [])).issubset(value), path + ': required fields missing'
        properties = schema.get('properties', {})
        assert schema.get('additionalProperties') is not False or set(value).issubset(properties), path + ': undeclared fields'
        for key, child in value.items():
            if key in properties:
                validate(child, properties[key], path + '.' + key)
    if isinstance(value, list):
        assert len(value) >= schema.get('minItems', 0), path + ': too few items'
        assert len(value) <= schema.get('maxItems', len(value)), path + ': too many items'
        if schema.get('uniqueItems'):
            assert all(item not in value[:index] for index, item in enumerate(value)), path + ': repeated items'
        for index, child in enumerate(value):
            if 'items' in schema:
                validate(child, schema['items'], path + '[' + str(index) + ']')
    if isinstance(value, str):
        assert len(value) >= schema.get('minLength', 0), path + ': empty text'
        assert 'pattern' not in schema or re.search(schema['pattern'], value), path + ': pattern mismatch'
        if schema.get('format') == 'date-time':
            assert datetime.fromisoformat(value.replace('Z', '+00:00')).tzinfo is not None, path + ': timezone required'
    if numeric:
        assert value >= schema.get('minimum', value) and value <= schema.get('maximum', value), path + ': outside numeric limits'

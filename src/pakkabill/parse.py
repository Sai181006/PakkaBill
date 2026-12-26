"""Extract a complete JSON object; never fabricate truncated values."""
from dataclasses import dataclass
import json
from decimal import Decimal

@dataclass
class Parsed:
    raw_text: str
    parsed: dict
    parse_ok: bool
    error: str | None = None

def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result

def parse(raw_text):
    if not isinstance(raw_text, str):
        return Parsed(str(raw_text), {}, False, 'Output is not text')
    decoder = json.JSONDecoder(parse_float=Decimal, object_pairs_hook=_unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite JSON number')))
    start = None
    depth = 0
    quoted = escaped = False
    candidates = []
    for index, char in enumerate(raw_text):
        if start is None:
            if char == '{':
                start, depth, quoted, escaped = index, 1, False, False
            continue
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                candidates.append(raw_text[start:index+1])
                start = None
    if not candidates:
        return Parsed(raw_text, {}, False, 'No complete JSON object; retry once')
    if len(candidates) != 1:
        return Parsed(raw_text, {}, False, 'Multiple JSON objects are ambiguous')
    try:
        result = decoder.decode(candidates[0])
        if not isinstance(result, dict) or not result:
            raise ValueError('No usable fields in output')
        return Parsed(raw_text, result, True)
    except ValueError as exc:
        return Parsed(raw_text, {}, False, str(exc))

def json_safe(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value

def field_value(parsed, field):
    item = parsed.get(field)
    if isinstance(item, dict):
        state = item.get('state', 'unspecified')
        value = item.get('value')
        if state not in ('ok', 'missing', 'unclear'):
            return value, 'unspecified'
        return value, state
    return item, 'missing' if item is None else 'unspecified'


def extraction_ok(parsed):
    from . import FIELDS
    if not isinstance(parsed, dict) or not set(FIELDS) & set(parsed):
        return False
    scalar = (str, int, Decimal)
    for field, item in parsed.items():
        if field not in (*FIELDS, 'subtotal','tax','rounding','cash','change','cgst','sgst','igst','gstin'):
            continue
        if isinstance(item, dict):
            if set(item) - {'value','state'} or 'value' not in item:
                return False
            if item.get('state') not in ('ok','missing','unclear'):
                return False
            item = item['value']
        if item is not None and (not isinstance(item, scalar) or isinstance(item, bool)):
            return False
    return True

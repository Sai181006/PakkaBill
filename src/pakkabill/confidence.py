"""Turn Patram's token probabilities into one confidence value per field. CPU only.

A token row is [end_char, log_probability, runner_up_text, runner_up_log_probability],
where end_char counts characters of the decoded output including that token.
"""
import math
import re

def value_span(raw_text, field):
    """Character range of a field's value in read A, read B or crop JSON; None if absent or null."""
    key = r'"%s"\s*:\s*(?:\{\s*"value"\s*:\s*)?' % re.escape(field)
    match = re.search(key + r'"((?:\\.|[^"\\])*)"', raw_text) or re.search(key + r'(-?\d[\d.,]*)', raw_text)
    return match.span(1) if match and match.group(1) else None

def field_tokens(raw_text, tokens, field):
    span = value_span(raw_text, field)
    if span is None or not tokens:
        return []
    start, rows = 0, []
    for row in tokens:
        if start < span[1] and row[0] > span[0]:
            rows.append(row)
        start = row[0]
    return rows

def field_confidence(raw_text, tokens, field):
    """Probability of the least certain token in the value: one misread letter is enough to be wrong."""
    rows = field_tokens(raw_text, tokens, field)
    return round(math.exp(min(r[1] for r in rows)), 6) if rows else None

def confidences(raw_text, tokens, fields):
    result = {f: field_confidence(raw_text, tokens, f) for f in fields}
    return result if any(v is not None for v in result.values()) else None

def doubt(raw_text, tokens, field):
    """The least certain piece of a value and what Patram nearly wrote instead, for the reason shown to the clerk."""
    rows = field_tokens(raw_text, tokens, field)
    if not rows:
        return None
    worst = min(rows, key=lambda r: r[1])
    position = next(i for i, r in enumerate(tokens) if r is worst)
    start = tokens[position - 1][0] if position else 0
    return {'read': raw_text[start:worst[0]].strip(), 'instead': worst[2].strip(), 'confidence': round(math.exp(worst[1]), 4)}

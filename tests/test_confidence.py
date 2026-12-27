import math
import pytest
from types import SimpleNamespace
from pakkabill.confidence import value_span, field_confidence, field_tokens, confidences

RAW = '{"company": {"value": "TED", "state": "ok"}, "date": {"value": null, "state": "missing"}, "total": {"value": 5.00, "state": "ok"}}'

def one_row_per_character(raw, low=None):
    return [[i + 1, math.log(0.4) if i == low else 0.0, 'O', math.log(0.3)] for i in range(len(raw))]

def test_one_uncertain_letter_sets_the_field_confidence():
    d = RAW.index('TED') + 2
    tokens = one_row_per_character(RAW, low=d)
    assert field_confidence(RAW, tokens, 'company') == pytest.approx(0.4)
    assert field_confidence(RAW, tokens, 'total') == 1.0
    assert len(field_tokens(RAW, tokens, 'company')) == 3

def test_missing_null_and_plain_values():
    assert value_span(RAW, 'date') is None and value_span(RAW, 'address') is None
    b = '{"total": "1.00", "address": "NO \\"5\\" ROAD", "date": ""}'
    start, end = value_span(b, 'address')
    assert b[start:end] == 'NO \\"5\\" ROAD'
    assert value_span(b, 'date') is None
    assert confidences(RAW, [], ('company',)) is None

def test_uncertainty_outside_the_value_is_ignored():
    tokens = one_row_per_character(RAW, low=2)
    assert field_confidence(RAW, tokens, 'company') == 1.0

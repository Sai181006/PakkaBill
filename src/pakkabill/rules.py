from datetime import date
from decimal import Decimal
import re
from .normalise import normalise

PASS = 'pass'
FAIL = 'fail'
NA = 'not_applicable'
TOLERANCE = Decimal('0.05')
# Cash rounding moves a bill by less than one unit. Larger values are another line misread as rounding.
MAX_ROUNDING = Decimal('1.00')

def _get(values, name):
    return normalise(name, values.get(name)).value

def maths(values):
    subtotal, tax, rounding, total = (_get(values, k) for k in ('subtotal','tax','rounding','total'))
    if subtotal is None or total is None:
        return NA
    if subtotal == total:
        return NA
    if tax is None:
        return NA
    if rounding is None or abs(rounding) >= MAX_ROUNDING:
        rounding = Decimal('0.00')
    if abs(subtotal + tax + rounding - total) <= TOLERANCE:
        return PASS
    # Tax already inside the subtotal, with a rounding line: the sum proves nothing.
    if abs(subtotal + rounding - total) <= TOLERANCE:
        return NA
    return FAIL

def cash_math(values):
    cash, change, total = (_get(values,k) for k in ('cash','change','total'))
    if any(v is None for v in (cash,change,total)):
        return NA
    # Some tills print cash or change as negative amounts.
    return PASS if abs(abs(cash) - abs(change) - total) <= TOLERANCE else FAIL

def format_rule(field, value, as_of=date(2026,12,26)):
    if value is None or value == '':
        return NA
    result = normalise(field, value)
    if not result.valid:
        return FAIL
    if field == 'date':
        return PASS if date.fromisoformat(result.value) <= as_of else FAIL
    if field == 'company':
        return PASS if any(c.isalpha() for c in result.value) else FAIL
    if field == 'address':
        return PASS if 5 <= len(result.value) <= 500 else FAIL
    if field == 'total':
        return PASS if result.value >= 0 else FAIL
    return NA

def gst(values):
    cgst, sgst = (_get(values,k) for k in ('cgst','sgst'))
    pair = NA if cgst is None or sgst is None else PASS if cgst == sgst else FAIL
    gstin = values.get('gstin')
    pattern = r'\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]'
    form = NA if gstin is None or gstin == '' else PASS if re.fullmatch(pattern, str(gstin).upper()) else FAIL
    return {'cgst_sgst': pair, 'gstin': form}

def checks(field, values, as_of=date(2026,12,26)):
    result = {'format': format_rule(field, values.get(field), as_of)}
    if field == 'total':
        result.update(maths=maths(values), cash=cash_math(values), **gst(values))
    return result

def combine(checks):
    return FAIL if FAIL in checks.values() else PASS if PASS in checks.values() else NA

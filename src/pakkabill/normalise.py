from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import re
import unicodedata

@dataclass(frozen=True)
class Normalised:
    original: object
    value: object
    valid: bool
    error: str | None = None

def amount(raw):
    if raw is None or raw == '':
        return None
    if isinstance(raw, (float, bool)):
        raise ValueError('Money must be text, integer or Decimal; never float')
    text = str(raw).strip()
    text = re.sub(r'^(?:RM|INR|Rs\.?|MYR|₹|\$)\s*', '', text, flags=re.I)
    text = re.sub(r'/-$', '', text).strip()
    if not re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d{1,2})?', text):
        raise ValueError(f'Invalid amount: {raw}')
    try:
        result = Decimal(text.replace(',', ''))
        return result.quantize(Decimal('0.01'))
    except InvalidOperation as exc:
        raise ValueError('Invalid decimal amount') from exc

def bill_date(raw):
    if raw is None or raw == '':
        return None
    text = str(raw).strip()
    for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%d/%m/%y', '%d-%m-%Y', '%d-%m-%y',
                '%d.%m.%Y', '%d.%m.%y', '%d-%b-%y', '%d-%b-%Y',
                '%d %b %Y', '%d %B %Y', '%d/%b/%Y', '%d/%b/%y'):
        try:
            result = datetime.strptime(text, fmt)
            return result.date().isoformat()
        except ValueError:
            continue
    raise ValueError(f'Invalid calendar date: {raw}')

def text(raw):
    if raw is None or raw == '':
        return None
    value = ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in str(raw).upper())
    return ' '.join(value.split()) or None

def normalise(field, raw):
    try:
        fn = amount if field in ('total','subtotal','tax','rounding','cash','change','cgst','sgst','igst') else bill_date if field == 'date' else text
        value = fn(raw)
        return Normalised(raw, value, value is not None)
    except ValueError as exc:
        return Normalised(raw, None, False, str(exc))

def serialise(value):
    return str(value) if isinstance(value, Decimal) else value

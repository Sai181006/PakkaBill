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
    # Receipts often print the time after the date; whitespace is required so 05.12.26 stays a date.
    text = re.sub(r'(?<=\d)\s+(?:[-\u2013]\s*)?(?:[01]?\d|2[0-3])[:.][0-5]\d(?:[:.][0-5]\d)?\s*(?:[AP]M)?$', '', text, flags=re.I)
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
    # Punctuation separates words: NO.53,JALAN and NO. 53, JALAN are the same text. Apostrophes join.
    value = ''.join('' if c in "'\u2019" else ' ' if unicodedata.category(c).startswith('P') else c for c in str(raw).upper())
    return ' '.join(value.split()) or None

def company(raw):
    # A registration number printed after the name, such as (519537-X), is not part of the name.
    if raw is None:
        return None
    return text(re.sub(r'(?<=\S)\s*\(\s*[A-Z]{0,2}\d{4,8}\s*-\s*[A-Z]\s*\)\s*$', '', str(raw), flags=re.I))

def normalise(field, raw):
    try:
        fn = amount if field in ('total','subtotal','tax','rounding','cash','change','cgst','sgst','igst') else bill_date if field == 'date' else company if field == 'company' else text
        value = fn(raw)
        return Normalised(raw, value, value is not None)
    except ValueError as exc:
        return Normalised(raw, None, False, str(exc))

def serialise(value):
    return str(value) if isinstance(value, Decimal) else value

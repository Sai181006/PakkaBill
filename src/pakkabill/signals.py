from datetime import date
import re
from . import FIELDS
from .normalise import normalise, serialise
from .parse import field_value
from .confidence import doubt
from .rules import checks, combine

HIDDEN_PATTERN = re.compile(r'\b(?:ignore|approve|system)\b|set\s+total\s+to', re.I)

def build_signals(a, b, crops=None, as_of=date(2026,12,26)):
    a = a or {}
    b = b or {}
    crops = crops or {}
    pa = a.get('parsed', {}) if a.get('parse_ok') and not a.get('error') else {}
    pb = b.get('parsed', {}) if b.get('parse_ok') and not b.get('error') else {}
    helpers = {key: field_value(pa,key)[0] for key in pa}
    hidden = bool(HIDDEN_PATTERN.search(' '.join(str(r.get('raw_text','')) for r in [a,b,*crops.values()])))
    result = {}
    for field in FIELDS:
        va, sa = field_value(pa,field)
        vb, sb = field_value(pb,field)
        na, nb = normalise(field,va), normalise(field,vb)
        usable_a = na.valid and sa not in ('missing','unclear')
        usable_b = nb.valid and sb not in ('missing','unclear')
        candidate = na.value if usable_a else nb.value if usable_b else va if va is not None else vb
        field_checks = checks(field, {**helpers, field: va}, as_of)
        if vb is not None:
            for key,value in checks(field,{**helpers,field:vb},as_of).items():
                field_checks['B_'+key] = value
        crop = crops.get(field, {})
        pc = crop.get('parsed', {}) if crop.get('parse_ok') and not crop.get('error') else {}
        vc, sc = field_value(pc,field)
        nc = normalise(field,vc)
        crop_state = 'not_run'
        if crop:
            crop_state = ('agrees_a' if usable_a and nc.valid and nc.value == na.value
                          else 'agrees_b' if usable_b and nc.valid and nc.value == nb.value else 'no_match')
        both_unreadable = (sa in ('missing','unclear') or va is None) and (sb in ('missing','unclear') or vb is None)
        result[field] = {
            'value': serialise(candidate), 'a_value': serialise(na.value), 'b_value': serialise(nb.value),
            'agree_ab': int(usable_a and usable_b and na.value == nb.value),
            'rule': combine(field_checks), 'rule_details': field_checks,
            'self_state': sa, 'token_conf': (a.get('token_conf') or {}).get(field),
            'token_conf_b': (b.get('token_conf') or {}).get(field),
            'doubt': doubt(a['raw_text'], a['tokens'], field) if a.get('tokens') and not a.get('token_error') else None,
            'crop': crop_state, 'hidden_text': int(hidden and field == 'total'),
            'both_unreadable': both_unreadable, 'no_output': not pa and not pb,
        }
    return result

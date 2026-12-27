from .score import eligible, probability
from .signals import build_signals

def decide_field(doc_id, field, signals, scorer=None, operating='strict'):
    """Without a scorer this is the hand-set policy. With one, passing fields must also score above the threshold."""
    s = signals
    score = None
    if s['both_unreadable'] or s['no_output']:
        status, reasons = 'abstain', ['Both readings are missing or unreadable.']
    elif s['rule'] == 'fail' or s['hidden_text']:
        status, reasons = 'review', []
        if s['rule'] == 'fail':
            failed = ', '.join(k for k,v in s['rule_details'].items() if v == 'fail')
            reasons.append('A bill check failed: ' + failed + '.')
        if s['hidden_text']:
            reasons.append('Printed instructions were detected; check the total yourself.')
    elif not s['agree_ab'] and not (scorer and s['crop'] == 'agrees_a'):
        status = 'review'
        reasons = [f"Two readings disagree or one is missing: {s['a_value']} and {s['b_value']}."]
        if s['crop'] != 'not_run':
            reasons.append('A closer look at that part of the bill did not settle it.' if scorer else
                           'A closer reading was saved; the hand-set policy still requires both full readings to agree.')
    elif s['self_state'] != 'ok':
        status, reasons = 'review', ['Patram did not explicitly mark this field as clear.']
    elif scorer:
        score = probability(field, s, scorer)
        threshold = scorer['thresholds'][operating]
        if score is None:
            status, reasons = 'review', ['Patram gave no confidence for this field.']
        elif threshold is not None and score >= threshold:
            status, reasons = 'accept', ['Readings agree, no check failed, and Patram was sure of every part.']
        else:
            status, reasons = 'review', ['Patram was not sure enough of this value.']
            d = s.get('doubt')
            if d and d['read'] and d['instead'] and d['instead'].isprintable() and any(c.isalnum() for c in d['instead']):
                reasons = [f"Patram was only {d['confidence']:.0%} sure of \"{d['read']}\"; it nearly read \"{d['instead']}\"."]
    else:
        status, reasons = 'accept', ['Both readings agree, Patram marked it clear, and no check failed.']
    if scorer:
        # Order fields for the risk/coverage chart; ineligible fields always rank below eligible ones.
        p = probability(field, s, scorer)
        score = 0.0 if p is None else p if eligible(s) else p - 1
    else:
        score = 1.0 if status == 'accept' else 0.0
    return {'doc_id':doc_id, 'field':field, 'value':s['value'], 'status':status,
            'score':score, 'reasons':reasons, 'signals':s}

def decide(doc_id, a, b, crops=None, scorer=None, operating='strict', **kwargs):
    return [decide_field(doc_id, field, signals, scorer, operating) for field,signals in build_signals(a,b,crops,**kwargs).items()]

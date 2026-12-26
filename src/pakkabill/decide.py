from .signals import build_signals

def decide_field(doc_id, field, signals):
    s = signals
    if s['both_unreadable'] or s['no_output']:
        status, reasons = 'abstain', ['Both readings are missing or unreadable.']
    elif s['rule'] == 'fail' or s['hidden_text']:
        status, reasons = 'review', []
        if s['rule'] == 'fail':
            failed = ', '.join(k for k,v in s['rule_details'].items() if v == 'fail')
            reasons.append('A bill check failed: ' + failed + '.')
        if s['hidden_text']:
            reasons.append('Printed instructions were detected; check the total yourself.')
    elif not s['agree_ab']:
        status = 'review'
        reasons = [f"Two readings disagree or one is missing: {s['a_value']} and {s['b_value']}."]
        if s['crop'] != 'not_run':
            reasons.append('A closer reading was saved; the hand-set policy still requires both full readings to agree.')
    elif s['self_state'] != 'ok':
        status, reasons = 'review', ['Patram did not explicitly mark this field as clear.']
    else:
        status, reasons = 'accept', ['Both readings agree, Patram marked it clear, and no check failed.']
    return {'doc_id':doc_id, 'field':field, 'value':s['value'], 'status':status,
            'score':1.0 if status == 'accept' else 0.0, 'reasons':reasons, 'signals':s}

def decide(doc_id, a, b, crops=None, **kwargs):
    return [decide_field(doc_id, field, signals) for field,signals in build_signals(a,b,crops,**kwargs).items()]

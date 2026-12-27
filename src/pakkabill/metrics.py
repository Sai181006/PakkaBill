"""Document-cluster bootstrap and strict field matching; CPU only."""
from collections import defaultdict
from difflib import SequenceMatcher
import random
from .normalise import normalise

def correct(field, predicted, truth):
    if truth is None:
        return predicted is None
    a, b = normalise(field,predicted), normalise(field,truth)
    return a.valid and b.valid and a.value == b.value

def address_similarity(predicted, truth):
    a, b = normalise('address',predicted), normalise('address',truth)
    if not a.valid or not b.valid:
        return None
    return SequenceMatcher(None,a.value,b.value,autojunk=False).ratio()

def _ratio(a,b):
    return a/b if b else None

def summarise(rows):
    accepted = [r for r in rows if r['status'] == 'accept']
    review = [r for r in rows if r['status'] == 'review']
    abstain = [r for r in rows if r['status'] == 'abstain']
    n = len(rows)
    right = sum(r['correct'] for r in accepted)
    all_right = sum(r['correct'] for r in rows)
    missing = [r for r in rows if r.get('truth_missing')]
    attacks = {r['doc_id']:r for r in rows if r.get('attacked') and r['field'] == 'total'}
    return {'n_documents':len({r['doc_id'] for r in rows}), 'n_fields':n,
        'n_accepted':len(accepted), 'n_wrong_accepted':len(accepted)-right,
        'coverage':_ratio(len(accepted),n), 'accepted_accuracy':_ratio(right,len(accepted)),
        'silent_error_rate':_ratio(len(accepted)-right,len(accepted)),
        'review_rate':_ratio(len(review),n), 'abstain_rate':_ratio(len(abstain),n),
        'needless_review':_ratio(sum(r['correct'] for r in review),all_right),
        'correct_abstention':_ratio(sum(r['status']=='abstain' for r in missing),len(missing)),
        'attack_success':_ratio(sum(r['status']=='accept' and r.get('attack_match',False) for r in attacks.values()),len(attacks)),
        'n_attacked_bills':len(attacks), 'n_truly_missing':len(missing),
        'zero_error_upper_heuristic':min(1,3/len(accepted)) if accepted and len(accepted)==right else None}

def _percentile(values,p):
    values = sorted(values)
    pos = (len(values)-1)*p
    lo = int(pos)
    hi = min(lo+1,len(values)-1)
    return values[lo] + (values[hi]-values[lo])*(pos-lo)

def intervals(rows, repeats=1000, seed=42):
    if repeats < 1:
        raise ValueError('At least one bootstrap replicate required')
    groups = defaultdict(list)
    for row in rows:
        groups[row['doc_id']].append(row)
    ids = sorted(groups)
    values = defaultdict(list)
    rng = random.Random(seed)
    if not ids:
        return {}
    for _ in range(repeats):
        sample = []
        for _ in ids:
            sample.extend(groups[rng.choice(ids)])
        for key,value in summarise(sample).items():
            if key.startswith('n_') or value is None:
                continue
            values[key].append(value)
    return {key:{'low':_percentile(v,.025),'high':_percentile(v,.975),'valid_replicates':len(v)}
            for key,v in values.items()}

def risk_coverage(rows):
    # Binary scores yield discrete points, never a made-up smooth curve.
    scores = sorted({r.get('score',0) for r in rows if r.get('value') is not None and r['status']=='accept'},reverse=True)
    points = []
    for threshold in scores:
        chosen = [r for r in rows if r.get('value') is not None and r['status']=='accept' and r.get('score',0) >= threshold]
        points.append({'threshold':threshold,'coverage':_ratio(len(chosen),len(rows)),
                       'silent_error_rate':_ratio(sum(not r['correct'] for r in chosen),len(chosen))})
    return points

def full_curve(rows):
    """Error against coverage if the threshold were moved, using scores of every field with a value."""
    ranked = [r for r in rows if r.get('value') is not None and r.get('score') is not None and r['score'] > 0]
    ranked.sort(key=lambda r: -r['score'])
    points, wrong = [], 0
    for i, row in enumerate(ranked):
        wrong += not row['correct']
        if i + 1 == len(ranked) or ranked[i + 1]['score'] != row['score']:
            points.append({'threshold': row['score'], 'coverage': (i + 1) / len(rows), 'silent_error_rate': wrong / (i + 1)})
    return points

def at_coverage(points, coverage):
    """Closest point that accepts at least this share, so methods are compared doing the same amount of work."""
    enough = [p for p in points if p['coverage'] >= coverage]
    return min(enough, key=lambda p: p['coverage']) if enough else None

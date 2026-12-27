"""Transparent logistic score for one field. Coefficients live in scorer.json; CPU only."""
from pathlib import Path
import json
import math

SCORER_PATH = Path(__file__).with_name('scorer.json')
FEATURES = ('agree_ab', 'logit_confidence_a', 'logit_confidence_b', 'is_company', 'is_date', 'is_address')

def load_scorer(path=SCORER_PATH):
    path = Path(path)
    if not path.is_file():
        return None
    scorer = json.loads(path.read_text(encoding='utf-8'))
    if tuple(scorer['features']) != FEATURES:
        raise ValueError('scorer.json was fitted with different features')
    return scorer

def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))

def features(field, signals):
    a, b = signals.get('token_conf'), signals.get('token_conf_b')
    if a is None or b is None:
        return None
    return [float(signals['agree_ab']), _logit(a), _logit(b)] + [float(field == f) for f in ('company', 'date', 'address')]

def eligible(signals):
    """Hard checks come first. No score can rescue a field that fails one."""
    return (signals['rule'] != 'fail' and not signals['hidden_text'] and signals['self_state'] == 'ok'
            and not signals['both_unreadable'] and not signals['no_output']
            and bool(signals['agree_ab'] or signals['crop'] == 'agrees_a'))

def probability(field, signals, scorer):
    x = features(field, signals)
    if x is None:
        return None
    z = scorer['intercept'] + sum(w * v for w, v in zip(scorer['weights'], x))
    return 1 / (1 + math.exp(-z))

def fit_logistic(rows, targets, c=1.0, steps=100):
    """L2-regularised logistic regression by Newton's method; the intercept is not penalised."""
    n = len(rows[0]) + 1
    data = [[1.0, *r] for r in rows]
    w = [0.0] * n
    for _ in range(steps):
        gradient = [0.0] * n
        hessian = [[0.0] * n for _ in range(n)]
        for x, y in zip(data, targets):
            p = 1 / (1 + math.exp(-max(-35, min(35, sum(a * b for a, b in zip(w, x))))))
            for i in range(n):
                gradient[i] += c * (p - y) * x[i]
                for j in range(n):
                    hessian[i][j] += c * p * (1 - p) * x[i] * x[j]
        for i in range(1, n):
            gradient[i] += w[i]
            hessian[i][i] += 1.0
        # Gauss-Jordan solve
        m = [h + [g] for h, g in zip(hessian, gradient)]
        for i in range(n):
            pivot = max(range(i, n), key=lambda r: abs(m[r][i]))
            m[i], m[pivot] = m[pivot], m[i]
            m[i] = [v / m[i][i] for v in m[i]]
            for r in range(n):
                if r != i:
                    m[r] = [a - m[r][i] * b for a, b in zip(m[r], m[i])]
        step = [row[-1] for row in m]
        w = [a - b for a, b in zip(w, step)]
        if max(abs(s) for s in step) < 1e-10:
            break
    return w[0], w[1:]

def lowest_threshold(scored, target):
    """scored: (score, correct) pairs. Lowest score cut whose accepted error rate meets the target."""
    ordered = sorted(scored, key=lambda t: -t[0])
    best, wrong = None, 0
    for i, (score, ok) in enumerate(ordered):
        wrong += not ok
        tied = i + 1 < len(ordered) and ordered[i + 1][0] == score
        if not tied and wrong <= target * (i + 1):
            best = score
    return best

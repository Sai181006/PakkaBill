import json, math, subprocess
import pytest
import evaluate
from pakkabill.decide import decide_field
from pakkabill.metrics import full_curve, at_coverage
from pakkabill.score import FEATURES, eligible, fit_logistic, load_scorer, lowest_threshold, probability

def signal(**change):
    return {'value': '5.00', 'a_value': '5.00', 'b_value': '5.00', 'agree_ab': 1, 'rule': 'pass', 'rule_details': {},
            'self_state': 'ok', 'token_conf': .99, 'token_conf_b': .99, 'doubt': None, 'crop': 'not_run',
            'hidden_text': 0, 'both_unreadable': False, 'no_output': False, **change}

SCORER = {'features': list(FEATURES), 'intercept': 0.0, 'weights': [1.0, .5, .5, 0, 0, 0],
          'thresholds': {'strict': .99, 'balanced': .8}, 'b2_thresholds': {'strict': .9, 'balanced': .5}}

def test_logistic_fit_recovers_known_direction():
    rows = [[0.0], [1.0], [2.0], [3.0]] * 5
    b, w = fit_logistic(rows, [0, 0, 1, 1] * 5)
    assert w[0] > 1 and -b / w[0] == pytest.approx(1.5, abs=1e-6)

def test_lowest_threshold_respects_target_and_ties():
    assert lowest_threshold([(.9, True), (.8, True), (.7, False), (.6, True)], 0) == .8
    assert lowest_threshold([(.9, True), (.8, True), (.7, False), (.6, True)], .25) == .6
    assert lowest_threshold([(.9, True), (.9, False)], 0) is None

@pytest.mark.parametrize('change', [{'rule': 'fail'}, {'hidden_text': 1}, {'agree_ab': 0}, {'self_state': 'unclear'}, {'token_conf': None}])
def test_no_score_can_rescue_a_failed_check(change):
    s = signal(token_conf=1.0, token_conf_b=1.0) | change
    assert decide_field('d', 'total', s, SCORER, 'balanced')['status'] == 'review'

def test_operating_points_and_doubt_reason():
    assert decide_field('d', 'total', signal(), SCORER, 'strict')['status'] == 'accept'
    s = signal(token_conf=.6, token_conf_b=.9, doubt={'read': '13', 'instead': '18', 'confidence': .6})
    assert decide_field('d', 'date', s, SCORER, 'balanced')['status'] == 'accept'
    row = decide_field('d', 'date', s, SCORER, 'strict')
    assert row['status'] == 'review' and 'nearly read "18"' in row['reasons'][0]
    assert decide_field('d', 'total', signal(), None)['status'] == 'accept'

def test_curve_compares_methods_at_the_same_workload():
    rows = [{'value': 'x', 'score': s, 'correct': c} for s, c in ((.9, True), (.8, False), (.7, True), (-.2, True))]
    assert full_curve(rows)[-1] == {'threshold': .7, 'coverage': .75, 'silent_error_rate': pytest.approx(1 / 3)}
    assert at_coverage(full_curve(rows), .3)['threshold'] == .8

def test_test_split_opens_only_when_tagged_and_unchanged(tmp_path):
    def git(*a): subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=t', '-c', 'user.email=t@t', *a], check=True, capture_output=True)
    for d in ('src', 'prompts'): (tmp_path / d).mkdir(); (tmp_path / d / 'a.txt').write_text('1')
    (tmp_path / 'config.yaml').write_text('a: 1')
    git('init'); git('add', '-A'); git('commit', '-m', 'x')
    assert not evaluate.frozen(tmp_path)
    git('tag', 'freeze-v1')
    assert evaluate.frozen(tmp_path)
    (tmp_path / 'src/a.txt').write_text('2')
    assert not evaluate.frozen(tmp_path)
    with pytest.raises(ValueError, match='frozen'):
        evaluate.guard_split('test')
    evaluate.guard_split('test', [{'split': 'test', 'doc_id': 'sroie_test_0001'}], True)
    with pytest.raises(ValueError):
        evaluate.guard_split('test', [{'split': 'test', 'doc_id': 'sroie_train_0001'}], True)

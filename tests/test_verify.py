"""The published-results check: reads only, and notices any changed number."""
import json
import evaluate
from evaluate import ab_decisions, differences, paired_difference, verify, _table

def test_published_stress_results_are_reproduced(capsys):
    assert verify(['stress'], False)
    assert 'MATCHES the published results' in capsys.readouterr().out

def test_a_changed_published_number_is_caught(tmp_path, monkeypatch, capsys):
    saved = json.loads((evaluate.RESULTS / 'stress_results.json').read_text(encoding='utf-8'))
    saved['main']['ours']['n_wrong_accepted'] = 0
    (tmp_path / 'reads').mkdir()
    (tmp_path / 'stress_results.json').write_text(json.dumps(saved), encoding='utf-8')
    (tmp_path / 'reads/stress.jsonl').write_bytes((evaluate.RESULTS / 'reads/stress.jsonl').read_bytes())
    monkeypatch.setattr(evaluate, 'RESULTS', tmp_path)
    assert not verify(['stress'], False)
    assert 'n_wrong_accepted' in capsys.readouterr().out

def test_differences_tolerates_only_rounding():
    assert differences({'a': 0.1}, {'a': 0.1 + 1e-15}) == []
    assert differences({'a': 0.1}, {'a': 0.2}) and differences([1], [1, 2]) and differences({'a': 1}, {})

def test_variants_of_one_bill_count_as_one_source():
    rows = [{'doc_id': f'd{i}', 'field': 'date', 'status': 'accept', 'correct': i > 4, 'value': 'x'} for i in range(10)]
    separate = _table(rows)['ci95']['silent_error_rate']
    grouped = _table([{**r, 'cluster': 'bill1' if i < 5 else 'bill2'} for i, r in enumerate(rows)])
    assert grouped['n_documents'] == 10
    wide = grouped['ci95']['silent_error_rate']
    assert wide['high'] - wide['low'] > separate['high'] - separate['low']

def test_confidence_only_baseline_uses_no_checks():
    signals = {'agree_ab': 0, 'token_conf': .999, 'token_conf_b': .999, 'value': 'X', 'both_unreadable': False}
    model = {'intercept': 0, 'weights': [1, 1, 0, 0, 0], 'thresholds': {'strict': .9}}
    row = {'doc_id': 'd', 'field': 'total', 'signals': signals, 'correct': False, 'status': 'review'}
    assert ab_decisions([row], model, 'strict')[0]['status'] == 'accept'
    low, high = paired_difference([row], ab_decisions([row], model, 'strict')) or (None, None)
    assert low is None   # nothing accepted on one side: no rate to compare

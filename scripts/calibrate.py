"""Fit the field scorer on calib-fit and choose thresholds on calib-threshold. Never reads test data."""
from pathlib import Path
import argparse, hashlib, json
from evaluate import guard_split, select_reads
from pakkabill import FIELDS
from pakkabill.cache import ReadCache
from pakkabill.metrics import correct
from pakkabill.score import FEATURES, SCORER_PATH, eligible, features, fit_logistic, load_scorer, lowest_threshold, probability
from pakkabill.signals import build_signals

TARGETS = {'strict': 0.02, 'balanced': 0.05}   # strict was fixed in 07_EVALUATION_PLAN.md before any result

def load(split, reads_dir, labels_dir):
    records = ReadCache(Path(reads_dir) / f'{split}.jsonl').records
    truths = [json.loads(x) for x in (Path(labels_dir) / f'{split}.labels.jsonl').read_text(encoding='utf-8').splitlines()]
    guard_split(split, records)
    guard_split(split, truths)
    rows = []
    for truth in truths:
        a, b, crops, _ = select_reads([r for r in records if r['doc_id'] == truth['doc_id']])
        for field, s in build_signals(a, b, crops).items():
            rows.append({'doc_id': truth['doc_id'], 'field': field, 'signals': s,
                         'correct': correct(field, s['value'], truth['labels'][field])})
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reads', type=Path, default=Path('outputs/reads_confidence'))
    parser.add_argument('--labels', type=Path, default=Path('data/manifests'))
    parser.add_argument('--output', type=Path, default=SCORER_PATH)
    args = parser.parse_args()
    fit, held = load('calib-fit', args.reads, args.labels), load('calib-threshold', args.reads, args.labels)
    x = [features(r['field'], r['signals']) for r in fit]
    keep = [i for i, v in enumerate(x) if v is not None]
    intercept, weights = fit_logistic([x[i] for i in keep], [int(fit[i]['correct']) for i in keep])
    scorer = {'features': list(FEATURES), 'intercept': intercept, 'weights': weights,
              'targets': TARGETS, 'default': 'strict', 'thresholds': {}, 'b2_thresholds': {}}
    ours = [(probability(r['field'], r['signals'], scorer), r['correct']) for r in held
            if eligible(r['signals']) and features(r['field'], r['signals']) is not None]
    b2 = [(r['signals']['token_conf'], r['correct']) for r in held if r['signals']['token_conf'] is not None]
    for name, target in TARGETS.items():
        scorer['thresholds'][name] = lowest_threshold(ours, target)
        scorer['b2_thresholds'][name] = lowest_threshold(b2, target)
        for method, scored in (('ours', ours), ('B2', b2)):
            cut = scorer['thresholds' if method == 'ours' else 'b2_thresholds'][name]
            taken = [ok for s, ok in scored if cut is not None and s >= cut]
            print(f'{name:9}{method:5} accepts {len(taken)}/{len(held)} held-back fields, {taken.count(False)} wrong')
    scorer['fitted_on'] = {'fit_fields': len(keep), 'threshold_fields': len(held),
        'reads_sha256': {s: hashlib.sha256((args.reads / f'{s}.jsonl').read_bytes()).hexdigest() for s in ('calib-fit', 'calib-threshold')}}
    args.output.write_text(json.dumps(scorer, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(dict(zip(FEATURES, (round(w, 3) for w in weights))), 'intercept', round(intercept, 3))

if __name__ == '__main__':
    main()

"""Fit the comparison baseline "confidence of both readings, no checks". Added AFTER the freeze.

Same receipts, features and targets as the full scorer, minus the agreement feature and every check.
Uses calib-fit and calib-threshold only. Its cuts live in baselines/, never in the frozen src/ folder.
Run: python -m scripts.fit_ab_baseline
"""
from pathlib import Path
import argparse, json
from scripts.calibrate import TARGETS, load
from pakkabill.score import FEATURES, features, fit_logistic, lowest_threshold
from evaluate import AB_PATH, ab_probability

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reads', type=Path, default=Path('results/reads'))
    parser.add_argument('--labels', type=Path, default=Path('data/manifests'))
    parser.add_argument('--output', type=Path, default=AB_PATH)
    args = parser.parse_args()
    fit, held = (load(s, args.reads, args.labels) for s in ('calib-fit', 'calib-threshold'))
    rows = [(features(r['field'], r['signals']), int(r['correct'])) for r in fit]
    rows = [(x[1:], y) for x, y in rows if x is not None]
    intercept, weights = fit_logistic([x for x, _ in rows], [y for _, y in rows])
    model = {'note': 'Added after freeze-v1 as an extra comparison. Fitted on calibration receipts only.',
             'features': list(FEATURES[1:]), 'intercept': intercept, 'weights': weights, 'thresholds': {}}
    scored = [(ab_probability(r['field'], r['signals'], model), r['correct']) for r in held]
    scored = [(p, ok) for p, ok in scored if p is not None]
    for name, target in TARGETS.items():
        cut = model['thresholds'][name] = lowest_threshold(scored, target)
        taken = [ok for p, ok in scored if cut is not None and p >= cut]
        print(f'{name}: accepts {len(taken)}/{len(held)} calibration fields, {taken.count(False)} wrong')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + '\n', encoding='utf-8', newline='\n')

if __name__ == '__main__':
    main()

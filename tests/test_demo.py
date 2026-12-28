"""The demo replays the published decisions and never ships benchmark pictures."""
import json
from pathlib import Path
from scripts.build_demo import build

def test_demo_matches_published_decisions_and_hides_receipts():
    page, bills = build()
    for b in bills:
        name = 'test' if b['id'].startswith('sroie') else 'challenge'
        assert (b['image'] is None) == (name == 'test')
        saved = json.loads(Path(f'results/{name}_results.json').read_text(encoding='utf-8'))['decisions']
        for mode, key in (('strict', 'ours'), ('balanced', 'ours_balanced')):
            rows = {r['field']: r for r in saved[key] if r['doc_id'] == b['id']}
            for f in b['fields']:
                assert (f['decisions'][mode]['status'], f['correct']) == (rows[f['name']]['status'], rows[f['name']]['correct'])
    assert '@@' not in page and Path('demo/index.html').read_text(encoding='utf-8') == page, 'Run: python -m scripts.build_demo'

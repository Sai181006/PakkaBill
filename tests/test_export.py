"""The spreadsheet matches the published decisions and never offers an unchecked value."""
import json
from pathlib import Path
from pakkabill.cache import ReadCache
from scripts.export_csv import STATUS, safe, table

def test_export_matches_published_decisions():
    saved = json.loads(Path('results/challenge_results.json').read_text(encoding='utf-8'))['decisions']['ours_balanced']
    rows = table(ReadCache(Path('results/reads/challenge.jsonl')).records)
    assert {(r[0], r[1].lower()): r[3] for r in rows} == {(d['doc_id'], d['field']): STATUS[d['status']] for d in saved}
    assert all(bool(r[2]) == (r[3] == 'Saved automatically') for r in rows)
    assert all(r[5] for r in rows)

def test_bill_text_cannot_become_a_formula():
    assert safe('=HYPERLINK("x")')[0] == "'" and safe('@SUM(1)')[0] == "'" and safe(None) == '' and safe('19.10') == '19.10'

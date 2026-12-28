"""Turn saved Patram readings into a spreadsheet for the accounts, using the frozen rules. CPU only; needs no labels.

A field that still needs a person has an empty Value, so an unchecked number cannot be copied by mistake.
What Patram read is kept in its own column.
Run: python -m scripts.export_csv --reads results/reads/challenge.jsonl --output bills.csv
"""
from datetime import date
from pathlib import Path
import argparse, csv
from evaluate import select_reads
from pakkabill.cache import ReadCache
from pakkabill.decide import decide
from pakkabill.score import load_scorer
from scripts.build_demo import AS_OF, explain

COLUMNS = ('Bill', 'Field', 'Value', 'Status', 'Patram read', 'Reason')
STATUS = {'accept': 'Saved automatically', 'review': 'Needs checking', 'abstain': 'Not on the bill'}

def safe(value):
    """Bills are untrusted text: stop a spreadsheet from running a value as a formula."""
    text = '' if value is None else ' '.join(str(value).split())
    return "'" + text if text[:1] in ('=', '+', '-', '@') else text

def table(records, mode='balanced', as_of=AS_OF):
    scorer, rows = load_scorer(), []
    for doc_id in sorted({r['doc_id'] for r in records}):
        a, b, crops, _ = select_reads([r for r in records if r['doc_id'] == doc_id])
        for row in decide(doc_id, a, b, crops, scorer, mode, as_of=as_of):
            read = None if row['status'] == 'abstain' else row['value']
            rows.append([safe(x) for x in (doc_id, row['field'].capitalize(), read if row['status'] == 'accept' else None,
                                           STATUS[row['status']], read, ' '.join(explain(row, row['field'])))])
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reads', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('bills.csv'))
    parser.add_argument('--mode', choices=('strict', 'balanced'), default='balanced')
    parser.add_argument('--today', type=date.fromisoformat, default=AS_OF, help='later dates on a bill are sent for checking (YYYY-MM-DD)')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('The output file already exists; choose another name')
    rows = table(ReadCache(args.reads).records, args.mode, args.today)
    # The byte-order mark lets Excel show Hindi text and the rupee sign correctly.
    with args.output.open('x', encoding='utf-8-sig', newline='') as stream:
        csv.writer(stream).writerows([COLUMNS, *rows])
    print(f"{args.output}: {len(rows)} fields,", ', '.join(f'{sum(r[3] == s for r in rows)} {s.lower()}' for s in STATUS.values()))

if __name__ == '__main__':
    main()

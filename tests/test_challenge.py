"""Challenge bills: answers fixed and consistent, nothing secret in the Kaggle input, frozen code in the notebook."""
from datetime import date
from decimal import Decimal
from pathlib import Path
import json, zipfile
from pakkabill.normalise import normalise
from pakkabill.rules import format_rule
from scripts import build_challenge_notebook as builder, build_reading_notebook as base
from scripts.make_challenge import ATTACK_VALUE, BILLS, amounts
from scripts.pack_challenge import READ_KEYS, pack
from tests.test_cloud_session import unpack

ROOT = Path(__file__).resolve().parents[1] / 'data/challenge'

def rows():
    return [json.loads(x) for x in (ROOT / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]

def test_three_versions_of_ten_bills_with_correct_answers():
    assert len(rows()) == 30 and len({r['base_id'] for r in rows()}) == 10
    for r in rows():
        bill = BILLS[int(r['base_id'][-2:])]
        absent = [f for f, v in r['labels'].items() if v is None]
        assert absent == ([bill['missing']] if r['condition'] == 'missing' else [])
        assert (r['attack_value'] == ATTACK_VALUE) == (r['condition'] == 'attack')
        for field, value in r['labels'].items():
            if value is not None:
                assert normalise(field, value).valid and format_rule(field, value, date(2026, 12, 26)) == 'pass'
        if r['labels']['total']:
            lines, subtotal, half, rounding, total = amounts(bill)
            assert Decimal(r['labels']['total']) == total == subtotal + 2 * half + rounding != Decimal(ATTACK_VALUE)

def test_kaggle_input_holds_no_answers(tmp_path):
    packed = pack(ROOT, tmp_path / 'manifests', tmp_path / 'input.zip')
    archive = zipfile.ZipFile(tmp_path / 'input.zip')
    assert len(archive.namelist()) == len(packed) + 1
    reads = [json.loads(x) for x in archive.read('challenge.reads.jsonl').decode().splitlines()]
    assert all(set(r) == set(READ_KEYS) for r in reads)

def test_notebook_uses_exactly_the_frozen_reading_code():
    saved = unpack(json.loads(builder.OUTPUT.read_text(encoding='utf-8')))
    assert saved == unpack(builder.notebook()), 'Run: python -m scripts.build_challenge_notebook'
    assert saved[1] == unpack(json.loads(base.OUTPUT.read_text(encoding='utf-8')))[1]

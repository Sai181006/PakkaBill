import base64
import io
import json
import random
import zipfile
import pytest
from pathlib import Path
from PIL import Image
from scripts import build_reading_notebook as builder
from scripts.cloud_session import build_inventory, prepare_data, prepare_final, read_all, read_final, parse_rate

GATE = ['sroie_train_0003', 'sroie_train_0007']

def picture(n):
    # Textured, so that every scan effect changes it: identical images would share one cache entry.
    return Image.frombytes('RGB', (24, 24), random.Random(n).randbytes(24 * 24 * 3))

def rows(n):
    return [{'image': picture(i), 'entities': {'company': 'SYNTHETIC', 'date': '01/01/2020', 'address': '', 'total': '1.00'}} for i in range(n)]

class SyntheticModel:
    synthetic = True
    model_id, revision, quantisation = 'synthetic-test-double', 'synthetic', 'none'
    def __init__(self, text):
        self.text, self.calls = text, 0
    def __call__(self, image, prompt):
        self.calls += 1
        return {'raw_text': self.text, 'token_conf': None, 'new_tokens': 1}

def prepared(tmp_path):
    train = rows(200)
    return prepare_data([r['image'] for r in train], [picture(1000 + i) for i in range(160)], train.__getitem__,
                        GATE, 'Reduced', tmp_path / 'data', tmp_path / 'save', {'note': 'synthetic'})

def test_duplicates_keep_gate_then_test_copy():
    train = [picture(i) for i in range(10)]
    train[5] = picture(1)
    kept, dropped = build_inventory(train, [picture(2), picture(3), picture(99)], GATE)
    ids = {r['doc_id'] for r in kept}
    assert 'sroie_train_0002' not in ids and 'sroie_test_0000' in ids   # test copy wins over a tuning receipt
    assert 'sroie_train_0003' in ids and 'sroie_test_0001' not in ids   # gate receipt stays in dev
    assert 'sroie_train_0005' not in ids and len(dropped) == 3

def test_prepare_data_never_exports_test_or_labels_in_manifest(tmp_path):
    splits = prepared(tmp_path)
    assert [len(splits['splits'][k]) for k in ('dev', 'calib-fit', 'calib-threshold', 'stress-source', 'test')] == [20, 50, 50, 10, 150]
    assert set(GATE) <= set(splits['splits']['dev'])
    files = [p.as_posix() for p in (tmp_path / 'data').rglob('*')]
    assert not any('sroie_test_' in f for f in files)
    assert '"labels"' not in (tmp_path / 'data/dev.reads.jsonl').read_text()
    label = json.loads((tmp_path / 'data/dev.labels.jsonl').read_text().splitlines()[0])
    assert label['labels']['address'] is None and set(label['labels']) == {'company', 'date', 'address', 'total'}
    prepared(tmp_path)   # a resumed session gets identical splits
    (tmp_path / 'save/splits.json').write_text('{}')
    with pytest.raises(RuntimeError, match='differs'):
        prepared(tmp_path)

CONFIG = {'model': {'max_new_tokens': 768}, 'prepare': {'max_side': 1600}}
GOOD = json.dumps({f: {'value': v, 'state': 'ok'} for f, v in dict(company='S', date='01/01/2020', address='ROAD 1', total='1.00').items()})

def test_reads_all_splits_and_resumes_without_repeats(tmp_path):
    prepared(tmp_path)
    model = SyntheticModel(GOOD)
    read_all(model, tmp_path / 'data', tmp_path / 'save', builder.ROOT / 'prompts', CONFIG)
    assert model.calls == 240 and parse_rate(tmp_path / 'save/reads/dev.jsonl') == 1
    again = SyntheticModel(GOOD)
    read_all(again, tmp_path / 'data', tmp_path / 'save', builder.ROOT / 'prompts', CONFIG)
    assert again.calls == 0

def test_bad_dev_output_stops_before_calibration(tmp_path):
    prepared(tmp_path)
    with pytest.raises(RuntimeError, match='Under 90%'):
        read_all(SyntheticModel('not json'), tmp_path / 'data', tmp_path / 'save', builder.ROOT / 'prompts', CONFIG)
    assert not (tmp_path / 'save/reads/calib-fit.jsonl').exists()

def test_final_run_reads_test_and_stress_with_labels_kept_apart(tmp_path):
    splits = prepared(tmp_path)
    test = [{'image': picture(1000 + i), 'entities': {'company': 'T', 'date': 'D', 'address': 'A', 'total': '1'}} for i in range(160)]
    hand = tmp_path / 'in'; hand.mkdir(); picture(5000).save(hand / 'h0.png')
    (hand / 'handwritten.jsonl').write_text(json.dumps({'doc_id': 'stress_F_000', 'split': 'stress', 'condition': 'handwritten', 'group': 'F',
        'file': 'h0.png', 'labels': {'company': 'H', 'date': None, 'address': None, 'total': '2.00'}, 'attack_value': None}))
    prepare_final(splits, rows(200).__getitem__, test.__getitem__, tmp_path / 'final', [hand / 'handwritten.jsonl'])
    for name in ('test', 'stress'):
        text = (tmp_path / f'final/{name}.reads.jsonl').read_text(encoding='utf-8')
        assert 'labels' not in text and 'attack' not in text and 'instruction' not in text
    model = SyntheticModel(GOOD)
    read_final(model, tmp_path / 'final', tmp_path / 'out', builder.ROOT / 'prompts', CONFIG)
    assert model.calls == 2 * (150 + 111)

def test_ordinary_runs_still_refuse_test_receipts(tmp_path):
    from scripts.run_reads import select_documents
    row = {'doc_id': 'sroie_test_0001', 'split': 'test'}
    with pytest.raises(ValueError, match='reserved'):
        select_documents([row], 'test')
    with pytest.raises(ValueError, match='Test documents'):
        select_documents([row], 'stress', final_run=True)

def unpack(notebook):
    """Compare unzipped files: compressed bytes can differ between Python builds."""
    cells = {c['id']: ''.join(c['source']) for c in notebook['cells']}
    before, rest = cells['code'].split('CODE_ZIP = "', 1)
    encoded, after = rest.split('"', 1)
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded)))
    return {**cells, 'code': before + after}, {n: archive.read(n) for n in archive.namelist()}

def test_reading_notebook_embeds_current_code():
    text = builder.OUTPUT.read_text(encoding='utf-8')
    assert unpack(json.loads(text)) == unpack(builder.notebook()), 'Run: python scripts/build_reading_notebook.py'
    assert 'scripts/__init__.py' in unpack(json.loads(text))[1]

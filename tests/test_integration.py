"""Synthetic tests only; no benchmark measurements or results files are produced."""
from pathlib import Path
import json
import os
import subprocess
import sys
import pytest
from evaluate import _assemble_report,write_report,build_report
from scripts.run_reads import run_reads
from pakkabill.cache import ReadCache
from pakkabill.prepare import prepare,image_sha
from tests.fakes import FakeModel
from tests.test_runner import manifest,output,PROMPTS

def test_entire_cpu_path_from_fake_calls_to_tables_cannot_publish(tmp_path):
    rows=manifest(tmp_path)
    cache=tmp_path/'SYNTHETIC-TEST-ONLY.jsonl'
    run_reads(rows,FakeModel([output(),output(state=False)]),cache,prompt_dir=PROMPTS)
    records=ReadCache(cache).records
    labels=[{'doc_id':'0','split':'dev','image_sha':rows[0]['image_sha'],'condition':'clean',
             'labels':dict(company=None,date=None,address=None,total='118')}]
    report=_assemble_report(records,labels,'dev')
    assert report['evidence_kind']=='synthetic-test-double'
    assert set(report['main'])=={'B0','B1','ours'}
    assert report['main']['ours']['n_accepted']==1
    assert report['main']['ours']['coverage']==.25
    assert report['main']['ours']['silent_error_rate']==0
    assert report['main']['ours']['correct_abstention']==1
    assert report['cost']['n_calls']==2
    assert report['cost']['hardware']==[FakeModel.metadata]
    json.dumps(report,allow_nan=False)
    with pytest.raises(ValueError,match='Synthetic'):
        write_report(report,tmp_path/'results.json')
    with pytest.raises(ValueError,match='Synthetic'):
        build_report(records,labels,'dev')
    assert not (tmp_path/'results.json').exists()

def test_planned_missing_document_is_counted_not_dropped(tmp_path):
    rows=manifest(tmp_path)
    cache=tmp_path/'SYNTHETIC-TEST-ONLY.jsonl'
    run_reads(rows,FakeModel([output(),output(state=False)]),cache,prompt_dir=PROMPTS)
    labels=[{'doc_id':'0','split':'dev','image_sha':rows[0]['image_sha'],'labels':dict(company='Shop',date='05/12/2026',address='12 Model Road',total='118')},
            {'doc_id':'missing','split':'dev','image_sha':'absent','labels':dict(company='Shop',date='05/12/2026',address='12 Model Road',total='118')}]
    report=_assemble_report(ReadCache(cache).records,labels,'dev')
    assert report['main']['ours']['n_fields']==8
    assert report['main']['ours']['coverage']==.125
    assert len(report['missing_calls'])==2

def test_unknown_output_retries_and_never_fabricates_fields(tmp_path):
    rows=manifest(tmp_path)
    cache=tmp_path/'SYNTHETIC-TEST-ONLY.jsonl'
    result=run_reads(rows,FakeModel(['{"status":"accept"}',output(),output(state=False)]),cache,prompt_dir=PROMPTS)
    assert result['new_calls']==3
    assert ReadCache(cache).records[0]['parse_error']=='Invalid extraction schema'

def test_notebook_cells_compile_and_have_no_outputs():
    root=Path(__file__).resolve().parents[1]
    for path in (root/'notebooks').glob('*.ipynb'):
        nb=json.loads(path.read_text(encoding='utf-8'))
        assert nb['nbformat']==4
        for i,cell in enumerate(nb['cells']):
            assert cell['id']
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),f'{path.name}:cell{i}','exec')
                assert cell['outputs']==[] and cell['execution_count'] is None
    gate=json.loads((root/'notebooks/01_model_gate.ipynb').read_text(encoding='utf-8'))
    assert 'official hf_examples.py' in ''.join(gate['cells'][0]['source'])
    code = '\n'.join(''.join(c['source']) for c in gate['cells'] if c['cell_type']=='code')
    assert 'NotImplementedError' not in code
    assert 'test' not in [line.strip() for line in code.splitlines() if line.strip().startswith('split=')]
    assert 'split="train"' in code

def test_cli_refuses_test_without_writing_anything(tmp_path):
    # A copy without the freeze tag: the real repository has carried freeze-v1 since 27 December 2026.
    root=Path(__file__).resolve().parents[1]
    script=tmp_path/'evaluate.py'
    script.write_bytes((root/'evaluate.py').read_bytes())
    env={**os.environ,'PYTHONPATH':str(root/'src')}
    for mode in ('--from-cache','--verify'):
        result=subprocess.run([sys.executable,str(script),mode,'--split','test'],cwd=tmp_path,capture_output=True,text=True,env=env)
        assert result.returncode!=0
    result=subprocess.run([sys.executable,str(script),'--from-cache','--split','test'],cwd=tmp_path,capture_output=True,text=True,env=env)
    assert "reserved until the project is frozen" in result.stderr
    assert not list(tmp_path.rglob('results.json'))

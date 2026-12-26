import json
from pathlib import Path
import pytest
from PIL import Image
from scripts.run_reads import run_reads,select_documents
from tests.fakes import FakeModel
from pakkabill.cache import ReadCache
from pakkabill.prepare import image_sha,prepare

PROMPTS=Path(__file__).resolve().parents[1]/'prompts'

def manifest(tmp_path,n=1):
    rows=[]
    for i in range(n):
        path=tmp_path/f'{i}.png'
        Image.new('RGB',(80,100),(i,255,255)).save(path)
        rows.append({'doc_id':str(i),'file':str(path),'split':'dev','condition':'clean','image_sha':image_sha(prepare(path,100000)),
                     'labels':{'total':'DO NOT SEND THIS TO MODEL'}})
    return rows

def output(value='118',state=True):
    value={'value':value,'state':'ok'} if state else value
    return json.dumps({'total':value})

def run(rows,model,path,**kwargs):
    return run_reads(rows,model,path,prompt_dir=PROMPTS,**kwargs)

def test_fake_end_to_end_resume_and_label_isolation(tmp_path):
    rows=manifest(tmp_path)
    model=FakeModel([output(),output(state=False)])
    path=tmp_path/'synthetic.reads.jsonl'
    result=run(rows,model,path)
    assert result['synthetic'] is True and result['new_calls']==2
    assert all('DO NOT SEND' not in prompt for _,prompt in model.calls)
    assert all(r['synthetic'] and r['model_id'].startswith('FAKE') for r in ReadCache(path).records)
    second=run(rows,FakeModel([]),path)
    assert second['new_calls']==0
    assert len(ReadCache(path).records)==2

def test_json_retry_each_call_saved_and_resume(tmp_path):
    rows=manifest(tmp_path)
    model=FakeModel(['{"total":',output(),output(state=False)])
    path=tmp_path/'synthetic.jsonl'
    result=run(rows,model,path)
    records=ReadCache(path).records
    assert result['new_calls']==3
    assert [r['pass'] for r in records]==['A','A_retry','B']
    assert records[0]['parse_error']
    assert 'Return only valid JSON' in model.calls[1][1]
    assert run(rows,FakeModel([]),path)['new_calls']==0

def test_oom_shrinks_once_and_records_failure(tmp_path):
    rows=manifest(tmp_path)
    model=FakeModel([RuntimeError('CUDA out of memory'),output(),output(state=False)])
    result=run(rows,model,tmp_path/'synthetic.jsonl')
    assert result['new_calls']==3
    assert model.calls[0][0]==(80,100) and model.calls[1][0]==(40,50)
    records=ReadCache(tmp_path/'synthetic.jsonl').records
    assert records[0]['error_kind']=='oom' and records[1]['retry_reason']=='oom'

def test_model_failure_recorded_and_counted(tmp_path):
    rows=manifest(tmp_path)
    path=tmp_path/'synthetic.jsonl'
    result=run(rows,FakeModel([RuntimeError('inference broke'),RuntimeError('inference broke')]),path)
    assert result['new_calls']==2
    assert all(r['error'] for r in ReadCache(path).records)

def test_broken_twice_stays_no_output(tmp_path):
    rows=manifest(tmp_path)
    path=tmp_path/'synthetic.jsonl'
    result=run(rows,FakeModel(['{','{','{','{']),path)
    assert result['new_calls']==4
    from pakkabill.decide import decide
    reads=result['documents'][0]['reads']
    assert all(r['status']=='abstain' for r in decide('0',reads['A'],reads['B']))

def test_crop_total_only_on_disagreement(tmp_path):
    rows=manifest(tmp_path)
    model=FakeModel([output('118'),output('178',False),output('118',False)])
    result=run(rows,model,tmp_path/'synthetic.jsonl')
    assert result['new_calls']==3
    assert 'crop_bottom' in result['documents'][0]['reads']
    assert model.calls[-1][0]==(160,120)

def test_date_fallback_bottom(tmp_path):
    rows=manifest(tmp_path)
    a=json.dumps({'date':{'value':'05/12/2026','state':'ok'}})
    b=json.dumps({'date':'06/12/2026'})
    model=FakeModel([a,b,'{"date":null}','{"date":"05/12/2026"}'])
    result=run(rows,model,tmp_path/'synthetic.jsonl')
    assert 'crop_date_bottom' in result['documents'][0]['reads']
    assert result['new_calls']==4

def test_keyboard_interrupt_resume_does_not_repeat_finished_a(tmp_path):
    class CrashModel(FakeModel):
        def __call__(self,image,prompt):
            if self.calls:
                raise KeyboardInterrupt()
            return super().__call__(image,prompt)
    rows=manifest(tmp_path)
    path=tmp_path/'synthetic.jsonl'
    with pytest.raises(KeyboardInterrupt):
        run(rows,CrashModel([output()]),path)
    assert len(ReadCache(path).records)==1
    assert ReadCache(path).records[0]['pass']=='A'
    # The unfinished B call must remain retryable; completed A must not repeat.
    second=run(rows,FakeModel([output(state=False)]),path)
    assert second['new_calls']==1

def test_shards_disjoint_limit_before_sharding(tmp_path):
    rows=manifest(tmp_path,7)
    a=select_documents(rows,'dev',5,0,2)
    b=select_documents(rows,'dev',5,1,2)
    assert {r['doc_id'] for r in a}.isdisjoint(r['doc_id'] for r in b)
    assert len(a)+len(b)==5
    assert all('labels' not in r for r in a+b)
    with pytest.raises(ValueError):
        select_documents(rows,'dev',None,2,2)
    with pytest.raises(ValueError):
        select_documents([{**rows[0],'words':['truth']}],'dev')

def test_missing_image_error_saved(tmp_path):
    rows=[{'doc_id':'missing','file':str(tmp_path/'absent.png'),'split':'dev'}]
    path=tmp_path/'synthetic.jsonl'
    result=run(rows,FakeModel([]),path)
    assert result['new_calls']==2
    assert all(r['error_kind']=='prepare' for r in ReadCache(path).records)

def test_secret_not_written_to_error_cache(tmp_path,monkeypatch):
    secret='secret-for-test-only'
    monkeypatch.setenv('HF_TOKEN',secret)
    rows=manifest(tmp_path)
    path=tmp_path/'synthetic.jsonl'
    run(rows,FakeModel([RuntimeError(secret),RuntimeError(secret)]),path)
    assert secret not in path.read_text(encoding='utf-8')

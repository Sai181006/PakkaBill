"""Contract tests use synthetic stubs only; they make no Hub/model/GPU calls."""
import ast
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import pytest
from pakkabill.model import generate_official, load_patram

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'references/patram/hf_examples.py'
NOTEBOOK=ROOT/'notebooks/01_model_gate.ipynb'

def gate_tree():
    notebook=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return ast.parse('\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code'))

def gate_function(name,extra=None):
    node=next(n for n in gate_tree().body if isinstance(n,ast.FunctionDef) and n.name==name)
    scope=extra or {}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'gate-contract','exec'),scope)
    return scope[name]

def assignment(name):
    node=next(n for n in gate_tree().body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    return ast.literal_eval(node.value)

class Tensor:
    def __init__(self,rows):
        self.rows=rows
        self.shape=(len(rows),len(rows[0]))
    def __getitem__(self,key):
        if isinstance(key,tuple):
            a,b=key
            return Tensor([row[b] for row in self.rows[a]])
        return SimpleNamespace(tolist=lambda:self.rows[key])

class Inputs(dict):
    def __init__(self):
        super().__init__(input_ids=Tensor([[100,101]]))
        self.device=None
    def to(self,device):
        self.device=device
        return self

class Tokenizer:
    def apply_chat_template(self,messages,**kwargs):
        self.messages,self.kwargs=messages,kwargs
        return 'synthetic-chat-template'

class Processor:
    def __init__(self):
        self.tokenizer=Tokenizer()
        self.inputs=Inputs()
    def __call__(self,**kwargs):
        self.kwargs=kwargs
        return self.inputs
    def post_process_image_text_to_text(self,tensor):
        self.decoded=tensor.rows
        return ['  {"total":"118.00"}  ']

class ScoreRow:
    def __init__(self,probabilities):
        self.probabilities=probabilities
    def float(self):
        return self

class Torch:
    float16='synthetic-float16'
    @staticmethod
    def inference_mode():
        return nullcontext()
    @staticmethod
    def log_softmax(row,dim):
        assert dim==-1
        return [SimpleNamespace(item=lambda p=p:math.log(p)) for p in row.probabilities]

class Model:
    device='synthetic:gpu0'
    def generate(self,**kwargs):
        self.kwargs=kwargs
        sequences=Tensor([[100,101,0,1]])
        if kwargs.get('output_scores'):
            return SimpleNamespace(sequences=sequences,scores=[[ScoreRow([.8,.2])],[ScoreRow([.1,.9])]])
        return sequences

def test_official_source_preserved_and_not_imported():
    metadata=json.loads((SOURCE.parent/'provenance.json').read_text(encoding='utf-8-sig'))
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==metadata['sha256']
    assert 'references.patram.hf_examples' not in sys.modules

@pytest.mark.parametrize('caller',[
    generate_official,
    gate_function('generate_official'),
])
def test_single_image_matches_supplied_official_ask_contract(caller):
    model,processor=Model(),Processor()
    image=object()
    result=caller(model,processor,Torch,image,'Read this bill',max_new_tokens=77)
    assert processor.tokenizer.messages==[{'role':'user','content':[{'type':'image'},{'type':'text','text':'Read this bill'}]}]
    assert processor.tokenizer.kwargs=={'tokenize':False,'add_generation_prompt':True}
    assert processor.kwargs=={'text':'synthetic-chat-template','return_tensors':'pt','images':[image]}
    assert processor.inputs.device==model.device
    assert model.kwargs['do_sample'] is False and model.kwargs['max_new_tokens']==77
    assert 'output_scores' not in model.kwargs
    assert processor.decoded==[[0,1]]  # prompt tokens must not be decoded as the answer
    assert result=={'raw_text':'{"total":"118.00"}','new_tokens':2,'token_conf':None}

def test_gate_helper_is_identical_to_cpu_tested_helper():
    import inspect
    local=ast.parse(inspect.getsource(generate_official)).body[0]
    gate=next(n for n in gate_tree().body if isinstance(n,ast.FunctionDef) and n.name=='generate_official')
    assert ast.dump(local,include_attributes=False)==ast.dump(gate,include_attributes=False)

def test_optional_token_score_probe_is_explicit_and_not_field_confidence():
    model,processor=Model(),Processor()
    result=generate_official(model,processor,Torch,object(),'read',request_scores=True)
    assert model.kwargs['return_dict_in_generate'] is True and model.kwargs['output_scores'] is True
    assert model.kwargs['do_sample'] is False
    assert result['scores_returned'] is True
    assert result['token_conf'] is None
    assert result['generated_token_scores']==[
        {'token_id':0,'log_probability':pytest.approx(math.log(.8))},
        {'token_id':1,'log_probability':pytest.approx(math.log(.9))}]

def test_unsupported_score_flags_are_not_hidden():
    class NoScores(Model):
        def generate(self,**kwargs):
            if kwargs.get('output_scores'):
                raise TypeError('synthetic model does not accept scores')
            return super().generate(**kwargs)
    with pytest.raises(TypeError,match='does not accept'):
        generate_official(NoScores(),Processor(),Torch,object(),'read',request_scores=True)

def test_official_example_question_is_exactly_from_supplied_file():
    tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
    template=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TEMPLATES' for t in n.targets))
    template=ast.literal_eval(template.value)['key_value'][0]
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='ask'
              and n.args and isinstance(n.args[0],ast.Call) and isinstance(n.args[0].func,ast.Attribute) and n.args[0].func.attr=='format'
              and isinstance(n.args[0].func.value,ast.Subscript) and isinstance(n.args[0].func.value.slice,ast.Constant)
              and n.args[0].func.value.slice.value=='key_value')
    fields=next(ast.literal_eval(k.value) for k in call.args[0].keywords if k.arg=='fields')
    assert assignment('OFFICIAL_PROMPT')==template.format(fields=fields)
    assert assignment('OFFICIAL_EXPECTED')['Amount Payable']=='Rs.4842'
    normalised=SOURCE.read_text(encoding='utf-8-sig').replace('\r\n','\n')
    assert assignment('SUPPLIED_SOURCE_NORMALISED_SHA256')==hashlib.sha256(normalised.encode()).hexdigest()

def fake_loader_scope(monkeypatch,reviewed=False):
    log=[]
    class AutoProcessor:
        @staticmethod
        def from_pretrained(model_id,**kwargs):
            log.append(('processor',model_id,kwargs))
            return 'synthetic-processor'
    class AutoModel:
        @staticmethod
        def from_pretrained(model_id,**kwargs):
            log.append(('model',model_id,kwargs))
            model=SimpleNamespace(config=SimpleNamespace(_commit_hash=kwargs['revision']))
            model.eval=lambda:model
            return model
    class Quantization:
        def __init__(self,**kwargs):
            self.kwargs=kwargs
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(
        AutoProcessor=AutoProcessor,AutoModelForImageTextToText=AutoModel,BitsAndBytesConfig=Quantization))
    monkeypatch.setenv('HF_TOKEN','synthetic-test-secret')
    scope={'torch':Torch,'MODELS':assignment('MODELS'),'re':re,'os':os,'COMMUNITY_CODE_REVIEWED':reviewed}
    return gate_function('load_patram',scope),log,scope

@pytest.mark.parametrize('option',['A','B','C'])
def test_loader_options_pin_revision_and_keep_float16(monkeypatch,option):
    loader,log,scope=fake_loader_scope(monkeypatch,True)
    sha='a'*40
    _,processor,reported=loader(option,scope['MODELS'][option],sha)
    assert processor=='synthetic-processor' and reported==sha
    assert len(log)==2
    assert all(call[2]['revision']==sha and call[2]['trust_remote_code'] is True for call in log)
    kwargs=log[1][2]
    assert kwargs['torch_dtype']==Torch.float16
    assert kwargs['device_map']==('auto' if option=='A' else {'':0})
    if option=='C':
        # Patram casts pixels to patch_embedding.weight.dtype; a 4-bit weight there is uint8.
        assert kwargs['quantization_config'].kwargs=={'load_in_4bit':True,'bnb_4bit_compute_dtype':Torch.float16,
            'llm_int8_skip_modules':['vision_tower','adapter','lm_head']}
    else:
        assert 'quantization_config' not in kwargs

def test_missing_gpu_is_reported_before_nvidia_smi():
    nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    source=next(''.join(c['source']) for c in nb['cells'] if 'report_stage("dependencies")' in ''.join(c['source']))
    assert source.index('if not torch.cuda.is_available()')<source.index('["nvidia-smi"]')

def test_community_review_and_mutable_revision_refused_before_loading(monkeypatch):
    loader,log,scope=fake_loader_scope(monkeypatch,False)
    with pytest.raises(RuntimeError,match='inspected'):
        loader('B',scope['MODELS']['B'],'a'*40)
    assert not log
    with pytest.raises(ValueError,match='exact SHA'):
        loader('A',scope['MODELS']['A'],'main')
    assert not log

CONFIG={'model':{'id':'bharatgenai/Patram1.5-7B','revision':'a'*40,'option':'C','quantisation':'bitsandbytes-4bit','max_new_tokens':768}}

@pytest.mark.parametrize('change',[{'option':'A'},{'quantisation':'none'},{'revision':'main'},{'revision':None},{'id':'other/model'}])
def test_production_loader_accepts_only_the_gate_verified_setup(change):
    with pytest.raises(ValueError):
        load_patram({'model':{**CONFIG['model'],**change}})
    assert 'torch' not in sys.modules

def test_production_loader_refuses_local_pc(monkeypatch):
    monkeypatch.setattr(Path,'is_dir',lambda self:False)
    with pytest.raises(RuntimeError,match='never download weights'):
        load_patram(CONFIG)
    assert 'torch' not in sys.modules

@pytest.mark.parametrize('floating',[True,False])
def test_production_loader_matches_gate_and_blocks_erased_images(monkeypatch,floating):
    log=[]
    class Loaded:
        def eval(self): return self
        def named_modules(self):
            yield 'model.vision_tower.patch_embedding',SimpleNamespace(weight=SimpleNamespace(is_floating_point=lambda:floating))
    torch=SimpleNamespace(float16='f16',__version__='synthetic',
        cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda i:'SYNTHETIC',empty_cache=lambda:None))
    fake=SimpleNamespace(__version__='synthetic',BitsAndBytesConfig=lambda **k:k,
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a,**k:'processor'),
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *a,**k:log.append(k) or Loaded()))
    monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'transformers',fake)
    monkeypatch.setattr('pakkabill.model.detect_runtime',lambda:'colab')
    monkeypatch.setenv('HF_TOKEN','synthetic-test-secret')
    if not floating:
        with pytest.raises(RuntimeError,match='erased'):
            load_patram(CONFIG)
        return
    reader=load_patram(CONFIG)
    assert reader.synthetic is False and reader.revision=='a'*40
    assert log[0]['revision']=='a'*40 and log[0]['torch_dtype']=='f16' and log[0]['device_map']=={'':0}
    assert log[0]['quantization_config']['llm_int8_skip_modules']==['vision_tower','adapter','lm_head']
    assert 'synthetic-test-secret' not in json.dumps(reader.metadata)


def test_nonfinite_token_scores_fail_instead_of_creating_invalid_report_json():
    class BadTorch(Torch):
        @staticmethod
        def log_softmax(row,dim):
            return [SimpleNamespace(item=lambda:float('nan')) for _ in row.probabilities]
    with pytest.raises(ValueError,match='not finite'):
        generate_official(Model(),Processor(),BadTorch,object(),'read',request_scores=True)

def test_misaligned_score_lengths_are_not_field_confidence():
    class WrongLength(Model):
        def generate(self,**kwargs):
            out=super().generate(**kwargs)
            out.scores=out.scores[:1]
            return out
    with pytest.raises(ValueError,match='count differs'):
        generate_official(WrongLength(),Processor(),Torch,object(),'read',request_scores=True)

def test_report_redaction_never_prints_or_saves_environment_token(monkeypatch):
    secret='hf_'+'a'*30
    monkeypatch.setenv('HF_TOKEN',secret)
    redact=gate_function('redact',{'os':os,'re':re})
    result=redact({'error':secret,'nested':['another hf_'+'b'*30]})
    assert secret not in json.dumps(result)
    assert result=={'error':'[REDACTED]','nested':['another [REDACTED]']}

def manual_decision(official,receipts,errors=None):
    nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    source=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'
                and 'OFFICIAL_EXAMPLE_LOOKS_CORRECT = None' in ''.join(c['source']))
    tree=ast.parse(source)
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            if node.targets[0].id=='OFFICIAL_EXAMPLE_LOOKS_CORRECT':
                node.value=ast.Constant(official)
            elif node.targets[0].id=='CLEAR_AND_TOTAL_CORRECT':
                node.value=ast.List(elts=[ast.Constant(v) for v in receipts],ctx=ast.Load())
    ast.fix_missing_locations(tree)
    report={'gate_train_ids':[f'SYNTHETIC_{i}' for i in range(5)]}
    calls=[{'error':error} for error in (errors or [None]*5)]
    scope={'REPORT':report,'save_report':lambda:None,'official_call':{'error':None},
           'receipt_calls':calls,'print':lambda *args:None}
    exec(compile(tree,'synthetic-manual-gate','exec'),scope)
    return report

@pytest.mark.parametrize('official,receipts,expected',[
    (None,[None]*5,'not measured: manual inspection pending'),
    (True,[True,True,True,True,False],True),
    (True,[True,True,True,False,False],False),
    (False,[True]*5,False)])
def test_gate_never_invents_manual_inspection_results(official,receipts,expected):
    assert manual_decision(official,receipts)['gate_passed']==expected

def test_gate_fails_if_a_receipt_call_failed_or_inspection_is_not_boolean():
    assert manual_decision(True,[True]*5,[None,None,'synthetic failure',None,None])['gate_passed'] is False
    with pytest.raises(ValueError,match='True, False or None'):
        manual_decision(1,[True]*5)


def test_gate_refuses_local_execution_before_installing_or_downloading(monkeypatch):
    nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    source=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    import subprocess
    def forbidden(*args,**kwargs):
        raise AssertionError("Local gate must not invoke installation or download")
    monkeypatch.setattr(subprocess,'run',forbidden)
    if Path('/kaggle').exists():
        raise AssertionError('This CPU test expects the local PC, not Kaggle')
    with pytest.raises(RuntimeError,match='only on Kaggle'):
        exec(compile(source,'local-gate-refusal','exec'),{})

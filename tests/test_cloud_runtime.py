"""Synthetic cloud-environment tests; never access real secrets or hosted GPUs."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from pakkabill.model import detect_runtime,cloud_paths,load_hf_token
from tests.test_official_gate import gate_function,gate_tree

ROOT=Path(__file__).resolve().parents[1]

def fake_host(monkeypatch,host):
    kaggle,content=Path('/kaggle'),Path('/content')
    monkeypatch.setattr(Path,'is_dir',lambda self:(host=='kaggle' and self==kaggle) or (host=='colab' and self==content))
    monkeypatch.delenv('COLAB_RELEASE_TAG',raising=False)
    monkeypatch.delenv('COLAB_BACKEND_VERSION',raising=False)
    monkeypatch.delenv('KAGGLE_KERNEL_RUN_TYPE',raising=False)
    monkeypatch.setattr(importlib.util,'find_spec',lambda name:None)
    monkeypatch.delitem(sys.modules,'google.colab',raising=False)
    if host=='colab':
        monkeypatch.setenv('COLAB_RELEASE_TAG','synthetic-colab')

@pytest.mark.parametrize('host',['kaggle','colab'])
@pytest.mark.parametrize('provider',['module','notebook'])
def test_host_detection(monkeypatch,host,provider):
    detector=detect_runtime if provider=='module' else gate_function('detect_runtime')
    fake_host(monkeypatch,host)
    assert detector()==host

@pytest.mark.parametrize('provider',['module','notebook'])
def test_running_kaggle_notebook_wins_over_inherited_colab_markers(monkeypatch,provider):
    detector=detect_runtime if provider=='module' else gate_function('detect_runtime')
    fake_host(monkeypatch,'colab')
    monkeypatch.setattr(Path,'is_dir',lambda self:self in (Path('/kaggle'),Path('/content')))
    monkeypatch.setenv('KAGGLE_KERNEL_RUN_TYPE','Batch')
    assert detector()=='kaggle'
    monkeypatch.setattr(Path,'is_dir',lambda self:False)
    with pytest.raises(RuntimeError,match='never download weights'):
        detector()  # the variable alone cannot enable a local PC

def test_colab_package_without_host_directory_cannot_enable_local_weights(monkeypatch):
    fake_host(monkeypatch,'local')
    monkeypatch.setattr(importlib.util,'find_spec',lambda name:object())
    monkeypatch.setitem(sys.modules,'google.colab',SimpleNamespace())
    with pytest.raises(RuntimeError,match='never download weights on the PC'):
        detect_runtime()

def test_content_directory_without_colab_runtime_is_not_enough(monkeypatch):
    fake_host(monkeypatch,'colab')
    monkeypatch.delenv('COLAB_RELEASE_TAG')
    with pytest.raises(RuntimeError,match='only on Kaggle or hosted Colab'):
        detect_runtime()

@pytest.mark.parametrize('host,output,cache',[
    ('kaggle','/kaggle/working','/kaggle/temp/pakkabill_hf'),
    ('colab','/content/pakkabill_gate','/content/.cache/pakkabill_hf')])
def test_runtime_paths(host,output,cache):
    assert cloud_paths(host)==(Path(output),Path(cache))
    assert gate_function('cloud_paths')(host)==cloud_paths(host)
    with pytest.raises(ValueError):
        cloud_paths('local')

@pytest.mark.parametrize('host',['kaggle','colab'])
def test_existing_env_token_is_used_without_requesting_a_secret(monkeypatch,host,capsys):
    monkeypatch.setenv('HF_TOKEN','synthetic-env-secret')
    assert load_hf_token(host) is None
    assert os.environ['HF_TOKEN']=='synthetic-env-secret'
    assert not capsys.readouterr().out

@pytest.mark.parametrize('provider',['module','notebook'])
def test_colab_secret_loaded_without_returning_or_printing_it(monkeypatch,provider,capsys):
    loader=load_hf_token if provider=='module' else gate_function('load_hf_token')
    monkeypatch.delenv('HF_TOKEN',raising=False)
    calls=[]
    def get(name):
        calls.append(name)
        return 'synthetic-colab-secret'
    monkeypatch.setitem(sys.modules,'google.colab',SimpleNamespace(userdata=SimpleNamespace(get=get)))
    assert loader('colab') is None
    assert calls==['HF_TOKEN']
    assert os.environ['HF_TOKEN']=='synthetic-colab-secret'
    assert not capsys.readouterr().out

def test_kaggle_secret_provider_unchanged(monkeypatch):
    monkeypatch.delenv('HF_TOKEN',raising=False)
    class Client:
        def get_secret(self,key):
            assert key=='HF_TOKEN'
            return 'synthetic-kaggle-secret'
    monkeypatch.setitem(sys.modules,'kaggle_secrets',SimpleNamespace(UserSecretsClient=Client))
    assert load_hf_token('kaggle') is None
    assert os.environ['HF_TOKEN']=='synthetic-kaggle-secret'

def test_missing_secret_and_denied_access_do_not_silently_fall_back(monkeypatch):
    monkeypatch.delenv('HF_TOKEN',raising=False)
    def denied(name):
        raise PermissionError('synthetic notebook access denied')
    monkeypatch.setitem(sys.modules,'google.colab',SimpleNamespace(userdata=SimpleNamespace(get=denied)))
    with pytest.raises(PermissionError,match='access denied'):
        load_hf_token('colab')
    assert 'HF_TOKEN' not in os.environ
    monkeypatch.setitem(sys.modules,'google.colab',SimpleNamespace(userdata=SimpleNamespace(get=lambda name:'')))
    with pytest.raises(ValueError,match='missing or empty'):
        load_hf_token('colab')

def test_default_option_and_cloud_helpers_are_consistent():
    tree=gate_tree()
    option=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OPTION' for t in n.targets))
    for runtime,expected in [('kaggle','A'),('colab','C')]:
        scope={'RUNTIME':runtime}
        exec(compile(ast.Module(body=[option],type_ignores=[]),'synthetic-option','exec'),scope)
        assert scope['OPTION']==expected
    import inspect
    for helper in (detect_runtime,cloud_paths,load_hf_token):
        gate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==helper.__name__)
        assert ast.dump(ast.parse(inspect.getsource(helper)).body[0],include_attributes=False)==ast.dump(gate,include_attributes=False)

def test_no_cloud_specific_absolute_paths_in_report_writes():
    notebook=json.loads((ROOT/'notebooks/01_model_gate.ipynb').read_text(encoding='utf-8'))
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    assert 'REPORT_PATH = WORK_ROOT / "gate_report.json"' in code
    assert 'load_hf_token(RUNTIME)' in code
    assert 'WORK_ROOT / "community_code" / revision' in code
    assert 'WORK_ROOT / "pakkabill_keep_torch.txt"' in code


def test_worker_count_uses_physical_devices_and_keeps_two_gpu_sharding():
    nb=json.loads((ROOT/'notebooks/02_run_reads.ipynb').read_text(encoding='utf-8'))
    tree=ast.parse('\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_workers')
    scope={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'synthetic-workers','exec'),scope)
    validate=scope['validate_workers']
    gate={'option':'C','single_gpu_verified':True,'gpus':[{'index':0}]}
    validate(2,gate,2)  # gate exposed one GPU; reading host has two physical cards
    validate(1,gate,1)
    with pytest.raises(ValueError,match='physical GPUs'):
        validate(2,gate,1)
    with pytest.raises(ValueError,match='one-GPU'):
        validate(2,{'option':'A','single_gpu_verified':False},2)
    with pytest.raises(ValueError,match='one or two'):
        validate(3,gate,4)


@pytest.mark.parametrize('provider',['module','notebook'])
@pytest.mark.parametrize('marker',['environment','loaded_module','package'])
def test_colab_wins_when_both_cloud_directories_exist(monkeypatch,provider,marker):
    detector=detect_runtime if provider=='module' else gate_function('detect_runtime')
    fake_host(monkeypatch,'colab')
    monkeypatch.setattr(Path,'is_dir',lambda self:self in (Path('/kaggle'),Path('/content')))
    if marker!='environment':
        monkeypatch.delenv('COLAB_RELEASE_TAG')
    if marker=='loaded_module':
        monkeypatch.setitem(sys.modules,'google.colab',SimpleNamespace())
    elif marker=='package':
        monkeypatch.setattr(importlib.util,'find_spec',lambda name:object() if name=='google.colab' else None)
    assert detector()=='colab'
    assert cloud_paths(detector())[0]==Path('/content/pakkabill_gate')
    option=next(n for n in gate_tree().body if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='OPTION' for t in n.targets))
    scope={'RUNTIME':detector()}
    exec(compile(ast.Module(body=[option],type_ignores=[]),'synthetic-overlapping-directories','exec'),scope)
    assert scope['OPTION']=='C'

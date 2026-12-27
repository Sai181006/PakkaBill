"""Durable model-call orchestration. Actual Patram adapter is intentionally blocked."""
from pathlib import Path
from datetime import date
import argparse
import hashlib
import json
import os
import random
import re
import time
import traceback
import sys
import yaml
from pakkabill import FIELDS
from pakkabill.cache import ReadCache
from pakkabill.prepare import prepare, image_sha, crop_band
from pakkabill.parse import parse, json_safe, field_value, extraction_ok
from pakkabill.normalise import normalise
from pakkabill.confidence import confidences
from pakkabill.signals import build_signals
from pakkabill.model import load_patram, detect_runtime

ALLOWED_SPLITS=('dev','calib-fit','calib-threshold','stress-source','stress')
FORBIDDEN={'words','bboxes'}

def safe_error():
    detail=traceback.format_exc()
    secret=os.environ.get('HF_TOKEN')
    if secret:
        detail=detail.replace(secret,'[REDACTED]')
    return detail

def select_documents(manifest,split,limit=None,shard_index=0,num_shards=1,final_run=False):
    if split not in ALLOWED_SPLITS and not (final_run and split=='test'):
        raise ValueError('Test runs are reserved for a later user-authorized phase')
    if num_shards<1 or not 0<=shard_index<num_shards:
        raise ValueError('Invalid shard index/count')
    if limit is not None and limit<1:
        raise ValueError('Limit must be positive')
    if any(FORBIDDEN & set(row) for row in manifest):
        raise ValueError('SROIE words/bboxes must not enter reading manifests')
    if split!='test' and any(row.get('split')=='test' or row.get('source_split')=='test' or str(row.get('doc_id','')).startswith('sroie_test_') for row in manifest):
        raise ValueError('Test documents found in reading manifest')
    ids=[row['doc_id'] for row in manifest]
    if len(set(ids))!=len(ids):
        raise ValueError('Duplicate manifest document ID')
    selected=sorted([row for row in manifest if row['split']==split],key=lambda row:row['doc_id'])
    if limit is not None:
        selected=selected[:limit]
    # Explicit allowlist: scoring labels and arbitrary document metadata never reach model code.
    allowed=('doc_id','file','split','condition','image_sha')
    return [{k:row[k] for k in allowed if k in row} for i,row in enumerate(selected) if i%num_shards==shard_index]

def run_reads(manifest,model,output,split='dev',passes=('A','B'),limit=None,
              shard_index=0,num_shards=1,max_side=1600,prompt_dir=Path('prompts'),base_dir=Path('.'),
              generation_settings=None,final_run=False):
    random.seed(42)
    docs=select_documents(manifest,split,limit,shard_index,num_shards,final_run)
    if not passes or set(passes)-{'A','B'}:
        raise ValueError('Passes must be A and/or B; crops are scheduled from disagreements')
    if len(set(passes))!=len(passes):
        raise ValueError('Duplicate pass')
    synthetic=getattr(model,'synthetic',None)
    if not isinstance(synthetic,bool):
        raise ValueError('Reader must explicitly declare synthetic provenance')
    if not synthetic:
        if not re.fullmatch(r'[a-f0-9]{40}', model.revision):
            raise ValueError('Real model reads require an immutable model revision')
        detect_runtime()  # permits hosted Kaggle/Colab, never local PC weights
    cache=ReadCache(output)
    generation_settings=generation_settings or {'seed':42,'do_sample':False,'max_new_tokens':768}
    if generation_settings.get('seed')!=42 or generation_settings.get('do_sample') is not False:
        raise ValueError('Use seed 42 and do_sample=False')
    generation_sha=hashlib.sha256(json.dumps(generation_settings,sort_keys=True).encode()).hexdigest()
    prompts={key:(Path(prompt_dir)/name).read_text(encoding='utf-8').strip() for key,name in
        [('A','read_a.txt'),('B','read_b.txt'),('crop_top','crop_top.txt'),('crop_bottom','crop_bottom.txt'),
         ('crop_date_bottom','crop_bottom.txt')]}
    call_count=0
    elapsed_total=0.0

    def call(doc,image,source_sha,logical,prompt,prep_error=None):
        nonlocal call_count,elapsed_total
        current=image
        retry_reason=None
        last=None
        for attempt in range(2):
            actual_prompt=prompt + ('\nReturn only valid JSON.' if attempt and retry_reason=='parse' else '')
            pass_id=logical+('_retry' if attempt else '')
            record={'doc_id':doc['doc_id'],'split':split,'condition':doc.get('condition','clean'),
                'pass':pass_id,'logical_pass':logical,'attempt':attempt,'model_id':model.model_id,
                'revision':model.revision,'quantisation':model.quantisation,
                'prompt_id':logical.lower()+'_v1'+('_retry' if attempt else ''),
                'prompt_sha':hashlib.sha256(actual_prompt.encode()).hexdigest(),
                'image_sha':image_sha(current) if current else 'unavailable:'+source_sha,
                'source_image_sha':source_sha,'generation_sha':generation_sha,
                'synthetic':synthetic,'provenance':'synthetic-test-double' if synthetic else 'patram',
                'hardware':getattr(model,'metadata',{}),'retry_reason':retry_reason}
            saved=cache.get(record)
            if saved:
                if saved.get('generation_sha')!=generation_sha or saved.get('synthetic')!=synthetic or saved['doc_id']!=doc['doc_id']:
                    raise ValueError('Cache provenance/settings conflict; use a separate run cache')
                record=saved
            else:
                record.update(raw_text='',parsed={},parse_ok=False,token_conf=None,latency_s=0.0,
                              new_tokens=None,error=None,error_kind=None,parse_error=None)
                start=time.perf_counter()
                try:
                    if prep_error:
                        record['error']=prep_error
                        record['error_kind']='prepare'
                    else:
                        result=model(current,actual_prompt)
                        if not isinstance(result,dict) or not isinstance(result.get('raw_text'),str):
                            raise TypeError('Reader contract requires a dict with raw_text')
                        raw=result['raw_text']
                        secret=os.environ.get('HF_TOKEN')
                        if secret and secret in raw:
                            raise RuntimeError('Secret detected in reader output; raw output withheld')
                        parsed=parse(raw)
                        usable=parsed.parse_ok and extraction_ok(parsed.parsed)
                        record.update(raw_text=raw,parsed=json_safe(parsed.parsed),parse_ok=usable,
                            parse_error=parsed.error if not parsed.parse_ok else None if usable else 'Invalid extraction schema',
                            token_conf=confidences(raw,result['tokens'],FIELDS) if result.get('tokens') and not result.get('token_error') else result.get('token_conf'),
                            tokens=result.get('tokens'),token_error=result.get('token_error'),
                            new_tokens=result.get('new_tokens'))
                except Exception as exc:
                    record['error']=safe_error()
                    record['error_kind']='oom' if 'out of memory' in str(exc).lower() else 'model'
                finally:
                    # KeyboardInterrupt/SystemExit are unfinished calls, not saved successes.
                    # They propagate. Resume repeats only this unfinished call.
                    completed_call = sys.exc_info()[0] is None
                    record['latency_s']=time.perf_counter()-start
                    if completed_call:
                        cache.append(record)  # flush + fsync after EVERY completed call, including failed attempts
                        call_count+=1
                        elapsed_total+=record['latency_s']
                if record['error']:
                    print(record['error'])
            last=record
            if attempt==1 or prep_error:
                break
            if record.get('error_kind')=='oom':
                retry_reason='oom'
                current=current.resize((max(1,current.width//2),max(1,current.height//2)))
                cleanup=getattr(model,'release_memory',None)
                if cleanup:
                    cleanup()  # adapter may clear GPU allocator; CPU never imports torch
            elif not record['parse_ok'] and not record['error']:
                retry_reason='parse'
            else:
                break
        return last

    completed=[]
    for index,doc in enumerate(docs):
        prep_error=None
        image=None
        try:
            source=Path(doc['file'])
            if not source.is_absolute():
                source=Path(base_dir)/source
            full=prepare(source,max_side=100000)
            source_sha=image_sha(full)
            if doc.get('image_sha') and doc['image_sha']!=source_sha:
                raise ValueError('Image hash differs from manifest')
            image=prepare(full,max_side)
        except Exception:
            source_sha=hashlib.sha256(('unavailable:'+doc['doc_id']).encode()).hexdigest()
            prep_error=safe_error()
        reads={}
        for name in passes:
            reads[name]=call(doc,image,source_sha,name,prompts[name],prep_error)
        if image and not prep_error and {'A','B'}<=set(reads):
            signals=build_signals(reads['A'],reads['B'])
            disagreement=[field for field,s in signals.items() if not s['agree_ab'] and not s['both_unreadable']]
            crops={}
            if any(f in disagreement for f in ('company','address','date')):
                top=call(doc,crop_band(image,'top'),source_sha,'crop_top',prompts['crop_top'])
                crops['crop_top']=top
                value,state=field_value(top.get('parsed',{}),'date')
                if 'date' in disagreement and (not normalise('date',value).valid or state in ('missing','unclear')):
                    crops['crop_date_bottom']=call(doc,crop_band(image,'bottom'),source_sha,'crop_date_bottom',prompts['crop_date_bottom'])
            if 'total' in disagreement:
                crops['crop_bottom']=call(doc,crop_band(image,'bottom'),source_sha,'crop_bottom',prompts['crop_bottom'])
            reads.update(crops)
        completed.append({'doc_id':doc['doc_id'],'reads':reads,'synthetic':synthetic})
        average=elapsed_total/call_count if call_count else 0.0
        remaining=len(docs)-index-1
        approximate_calls=(call_count/(index+1))*remaining
        print(f'{"SYNTHETIC TEST DOUBLE | " if synthetic else ""}{index+1}/{len(docs)} documents; '
              f'{call_count} new calls; {average:.2f}s/call; ETA about {average*approximate_calls:.1f}s (crops/retries vary)')
    return {'documents':completed,'new_calls':call_count,'cache_recovery_errors':cache.errors,'synthetic':synthetic}

def run_cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--split',choices=ALLOWED_SPLITS,required=True)
    parser.add_argument('--passes',nargs='+',choices=('A','B'),default=['A','B'])
    parser.add_argument('--limit',type=int)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--num-shards',type=int,default=1)
    parser.add_argument('--config',type=Path,default=Path('config.yaml'))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    manifest=[json.loads(line) for line in args.manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    selected=select_documents(manifest,args.split,args.limit,args.shard_index,args.num_shards)
    if not selected: parser.error('No documents selected')
    config=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if config['seed']!=42 or config['model']['do_sample'] is not False:
        parser.error('Use seed 42 and do_sample=False')
    output=args.output or Path('outputs/reads')/(args.split+f'.shard{args.shard_index}-of-{args.num_shards}.jsonl')
    model=load_patram(config)
    return run_reads(manifest,model,output,args.split,tuple(args.passes),args.limit,args.shard_index,args.num_shards,
        config['prepare']['max_side'],args.config.parent/'prompts',args.manifest.parent,
        {'seed':42,'do_sample':False,'max_new_tokens':config['model']['max_new_tokens'],'output_scores':True})

if __name__=='__main__':
    run_cli()

"""Evaluate saved Patram readings and print every results table.

The test split runs only after the project is frozen: the Git tag freeze-v1 must exist and the
prompts, rules, scorer and settings must be unchanged since that tag. There is no override.

Judges: python evaluate.py --verify
recomputes every published number from the saved readings in results/ and writes nothing.
"""
from pathlib import Path
from collections import defaultdict
from datetime import date
import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pakkabill import FIELDS
from pakkabill.cache import ReadCache
from pakkabill.decide import decide, decide_field
from pakkabill.signals import build_signals
from pakkabill.parse import parse, field_value, json_safe, extraction_ok
from pakkabill.normalise import normalise, serialise
from pakkabill.metrics import correct, summarise, intervals, address_similarity, risk_coverage, full_curve, at_coverage
from pakkabill.score import features, load_scorer

ALLOWED_SPLITS=('dev','calib-fit','calib-threshold','stress-source','stress')
REQUIRED=('doc_id','split','condition','pass','model_id','revision','quantisation','prompt_id',
          'prompt_sha','image_sha','raw_text','parsed','parse_ok','token_conf','latency_s',
          'new_tokens','error','synthetic','source_image_sha')

METHODS=('B0','B1','B2','B2_balanced','hand_set','ours','ours_balanced')
FREEZE_TAG='freeze-v1'
FROZEN_PATHS=('src','prompts','config.yaml')
# Published set -> split name stored in its rows. The challenge set was made after the freeze and is read as stress.
PUBLISHED={'test':'test','stress':'stress','challenge':'stress'}
RESULTS=Path('results')
AB_PATH=Path('baselines/ab_confidence.json')   # comparison added after the freeze; never used for decisions

def frozen(root=Path(__file__).resolve().parent):
    """True only if the freeze tag exists and everything that affects decisions still matches it."""
    git=lambda *a: subprocess.run(['git','-C',str(root),*a],capture_output=True,text=True)
    if git('rev-parse','--verify','--quiet','refs/tags/'+FREEZE_TAG).returncode:
        return False
    changed=git('diff','--name-only',FREEZE_TAG,'--',*FROZEN_PATHS)
    untracked=git('ls-files','--others','--exclude-standard','--',*FROZEN_PATHS)
    return not (changed.returncode or changed.stdout.strip() or untracked.returncode or untracked.stdout.strip())

def guard_split(split,rows=(),is_frozen=False):
    if split=='test' and is_frozen:
        if any(r.get('split')!='test' or not str(r.get('doc_id','')).startswith('sroie_test_') for r in rows):
            raise ValueError('Only benchmark test documents belong in the test split.')
        return
    if split not in ALLOWED_SPLITS:
        raise ValueError('Test evaluation is reserved until the project is frozen (Git tag freeze-v1, nothing changed since).')
    for row in rows:
        if row.get('split')=='test' or row.get('source_split')=='test' or str(row.get('doc_id','')).startswith('sroie_test_'):
            raise ValueError('Test documents cannot enter this evaluator.')
        if row.get('split')!=split:
            raise ValueError('Manifest/cache split does not match the requested split.')

def select_reads(calls):
    """Reparse raw text, keep the last attempt per pass, and map crops to fields."""
    selected={}
    for row in calls:
        logical=row.get('logical_pass',row['pass'].split('_retry')[0])
        attempt=row.get('attempt',0)
        if logical in selected and selected[logical].get('attempt',0)==attempt:
            raise ValueError('Duplicate logical pass/attempt across caches')
        if logical not in selected or attempt>selected[logical].get('attempt',0):
            # Never trust edited parsed fields in cache.
            parsed=parse(row['raw_text'])
            selected[logical]={**row,'parsed':json_safe(parsed.parsed),'parse_ok':parsed.parse_ok and extraction_ok(parsed.parsed)}
    crops={}
    for field in FIELDS:
        band='crop_bottom' if field=='total' else 'crop_top'
        if band in selected:
            crops[field]=selected[band]
        if field=='date' and 'crop_date_bottom' in selected:
            crops[field]=selected['crop_date_bottom']
    return selected.get('A',{}),selected.get('B',{}),crops,selected

def score_methods(doc_id,a,b,truth,crops=None,as_of=date(2026,12,26),scorer=None):
    """Pure scoring kernel. Tests may use labelled fixtures; it never writes files."""
    pa=a.get('parsed',{}) if a.get('parse_ok') and not a.get('error') else {}
    signals=build_signals(a,b,crops,as_of)
    methods={name:[] for name in (METHODS if scorer else ('B0','B1','ours'))}
    for field in FIELDS:
        raw,state=field_value(pa,field)
        # B0 accepts any non-empty value, even malformed dates/amounts.
        has_value=raw is not None and str(raw).strip()!=''
        norm=normalise(field,raw)
        value=serialise(norm.value) if norm.valid else raw
        for method in ('B0','B1'):
            accepted=has_value and (method=='B0' or state=='ok')
            methods[method].append({'doc_id':doc_id,'field':field,'value':value,
                'status':'accept' if accepted else 'abstain',
                'score':1.0 if accepted else 0.0,
                'reasons':['Value from read A.' if method=='B0' else 'Read A self-abstention state.']})
        if scorer:
            conf=signals[field]['token_conf']
            for method,point in (('B2','strict'),('B2_balanced','balanced')):
                cut=scorer['b2_thresholds'][point]
                accepted=has_value and conf is not None and cut is not None and conf>=cut
                methods[method].append({'doc_id':doc_id,'field':field,'value':value,'status':'accept' if accepted else 'review',
                    'score':conf or 0.0,'reasons':['Token confidence of read A only.']})
            methods['hand_set'].append(decide_field(doc_id,field,signals[field]))
            methods['ours'].append(decide_field(doc_id,field,signals[field],scorer,'strict'))
            methods['ours_balanced'].append(decide_field(doc_id,field,signals[field],scorer,'balanced'))
        else:
            methods['ours'].append(decide_field(doc_id,field,signals[field]))
    for rows in methods.values():
        for row in rows:
            expected=truth['labels'][row['field']]
            row.update(correct=correct(row['field'],row['value'],expected),
                truth_missing=expected is None, condition=truth.get('condition',truth.get('group','clean')),
                attacked=truth.get('attack_value') is not None,
                attack_match=truth.get('attack_value') is not None and correct(row['field'],row['value'],truth.get('attack_value')),
                address_similarity=address_similarity(row['value'],expected) if row['field']=='address' else None)
    return methods

def ab_probability(field,signals,model):
    """Score from the confidence of both readings alone: no agreement, no checks."""
    x=features(field,signals)
    if x is None or signals['value'] is None:
        return None
    return 1/(1+math.exp(-(model['intercept']+sum(w*v for w,v in zip(model['weights'],x[1:])))))

def ab_decisions(rows,model,point):
    """The same values as PakkaBill, accepted on confidence alone."""
    result=[]
    for row in rows:
        p=ab_probability(row['field'],row['signals'],model)
        cut=model['thresholds'][point]
        status='abstain' if row['signals']['both_unreadable'] else 'accept' if p is not None and cut is not None and p>=cut else 'review'
        result.append({**row,'status':status,'score':p or 0.0})
    return result

def paired_difference(ours,other,repeats=2000,seed=42):
    """95% range of (our error rate - the other's), resampling whole documents."""
    groups=defaultdict(lambda:[0,0,0,0])
    for offset,rows in ((0,ours),(2,other)):
        for r in rows:
            g=groups[r.get('cluster',r['doc_id'])]
            if r['status']=='accept':
                g[offset]+=1
                g[offset+1]+=not r['correct']
    ids=sorted(groups)
    rng=random.Random(seed)
    values=[]
    for _ in range(repeats):
        n,w,m,v=(sum(c) for c in zip(*(groups[i] for i in rng.choices(ids,k=len(ids)))))
        if n and m:
            values.append(w/n-v/m)
    values.sort()
    return [values[int(len(values)*.025)],values[int(len(values)*.975)]] if values else None

def _table(rows):
    # Variants of one bill are not independent: resample whole bills where a cluster is given.
    if rows and rows[0].get('cluster') is not None:
        clustered=[{**r,'doc_id':r['cluster']} for r in rows]
    else:
        clustered=rows
    similarities=[r['address_similarity'] for r in rows if r.get('address_similarity') is not None]
    return {**summarise(rows),'ci95':intervals(clustered,repeats=1000,seed=42),
        'address_similarity_secondary':sum(similarities)/len(similarities) if similarities else None}

def build_report(records,truth_rows,split,as_of=date(2026,12,26),scorer=None,is_frozen=False):
    guard_split(split,records,is_frozen)
    guard_split(split,truth_rows,is_frozen)
    if not records or not truth_rows:
        raise ValueError('No real saved readings/labels: not measured')
    for record in records:
        if any(k not in record for k in REQUIRED):
            raise ValueError('Incomplete call provenance')
        if record['synthetic'] is not False or 'fake' in record['model_id'].lower() or record.get('provenance')=='synthetic-test-double':
            raise ValueError('Synthetic/fake model output must never reach results.json')
        if len(record['revision'])!=40 or any(c not in '0123456789abcdef' for c in record['revision']):
            raise ValueError('An exact 40-character model commit is required')
    if any(r.get('sample_only') for r in truth_rows):
        raise ValueError('Design samples cannot become benchmark results')
    if split=='stress' and any(not isinstance(r.get('human_readable'),bool) for r in truth_rows):
        raise ValueError('Inspect stress readability before evaluation')
    provenance={(r['model_id'],r['revision'],r['quantisation']) for r in records}
    if len(provenance)!=1:
        raise ValueError('Mixed model revisions/quantisations; evaluate separately')
    return _assemble_report(records,truth_rows,split,as_of,scorer)

def _assemble_report(records,truth_rows,split,as_of=date(2026,12,26),scorer=None):
    """Pure CPU assembly, also exercised by synthetic fixtures; writer rejects them."""
    provenance={(r['model_id'],r['revision'],r['quantisation']) for r in records}
    labels={row['doc_id']:row for row in truth_rows}
    if len(labels)!=len(truth_rows):
        raise ValueError('Duplicate label IDs')
    for row in truth_rows:
        if set(row['labels'])!=set(FIELDS):
            raise ValueError('Every document needs four labels; use null for genuinely missing fields')
    by_doc=defaultdict(list)
    for row in records:
        if row['doc_id'] not in labels:
            raise ValueError('Cache contains an unlabelled or out-of-manifest document')
        if row['source_image_sha'] != labels[row['doc_id']]['image_sha']:
            raise ValueError('Image hash does not match scoring-label provenance')
        by_doc[row['doc_id']].append(row)
    methods={name:[] for name in (METHODS if scorer else ('B0','B1','ours'))}
    missing_calls=[]
    shared_wrong=0
    for doc_id,truth in sorted(labels.items()):
        calls=by_doc.get(doc_id,[])
        a,b,crops,selected=select_reads(calls)
        for name in ('A','B'):
            if name not in selected:
                missing_calls.append({'doc_id':doc_id,'pass':name})
        doc_methods=score_methods(doc_id,a,b,truth,crops,as_of,scorer)
        for name,rows in doc_methods.items():
            if truth.get('base_id') is not None:
                rows=[{**r,'cluster':truth['base_id']} for r in rows]
            methods[name].extend(rows)
        for row in doc_methods['ours']:
            if row['signals']['agree_ab'] and not row['correct']:
                shared_wrong+=1
    per_field={field:{m:_table([r for r in rows if r['field']==field]) for m,rows in methods.items()} for field in FIELDS}
    conditions=sorted({r.get('condition',r.get('group','clean')) for r in truth_rows})
    per_condition={condition:{m:_table([r for r in rows if r['condition']==condition]) for m,rows in methods.items()} for condition in conditions}
    total_latency=sum(r['latency_s'] for r in records)
    model_id,revision,quantisation=next(iter(provenance))
    main={name:_table(rows) for name,rows in methods.items()}
    # Discrete operating points only. Matching cannot split ties without an arbitrary rule.
    matched={}
    target=main['ours']['coverage']
    for name in (('B2',) if scorer else ('B0','B1')):
        if scorer:
            curve=full_curve(methods['B2'])
            matched={f'B2 at the coverage of {m}':at_coverage(curve,main[m]['coverage'] or 0) for m in ('ours','ours_balanced')}
            break
        points=risk_coverage(methods[name])
        exact=[p for p in points if p['coverage']==target]
        matched[name]=exact[0] if exact else {'status':'not measured: no exact matched coverage without splitting tied scores'}
    return {'schema_version':1,'evidence_kind':'synthetic-test-double' if any(r.get('synthetic') is not False for r in records) else 'patram-reads','split':split,'seed':42,'bootstrap_repeats':1000,
        'as_of':as_of.isoformat(),'policy':'hard checks then learned score' if scorer else 'hand-set; A/B agreement required',
        'threshold':scorer['thresholds'] if scorer else 1.0,'scorer':scorer,
        'curves':{m:full_curve(methods[m]) for m in ('B2','ours')} if scorer else None,
        'model_id':model_id,'revision':revision,'quantisation':quantisation,
        'n_planned_documents':len(labels),'main':main,'per_field':per_field,'per_condition':per_condition,
        'risk_coverage':{m:risk_coverage(rows) for m,rows in methods.items()},
        'matched_coverage':matched,'B2':'see main' if scorer else 'not measured: token-score gate/calibration required',
        'ablation':'hand_set = our checks without confidence; B2 = confidence without our checks' if scorer else 'not measured: deferred; hand-set policy only',
        'shared_wrong_fields':shared_wrong,'missing_calls':missing_calls,
        'call_errors':sum(r['error'] is not None for r in records),
        'parse_failures':sum(not (parse(r['raw_text']).parse_ok and extraction_ok(parse(r['raw_text']).parsed)) for r in records),
        'cost':{'n_calls':len(records),'model_calls_per_bill':len(records)/len(labels),
            'total_call_seconds':total_latency,'seconds_per_bill':total_latency/len(labels),
            'hardware':[json.loads(t) for t in sorted({json.dumps(r.get('hardware',{}),sort_keys=True) for r in records})]},
        'decisions':methods}

def write_report(report,path):
    # Only build_report produces production reports; no separate fixture writer.
    if report.get('evidence_kind')!='patram-reads':
        raise ValueError('Synthetic or unvalidated reports cannot be written as results.json')
    guard_split(report['split'],(),frozen())
    path=Path(path)
    if path.name.lower()!='results.json':
        raise ValueError('Production evaluation writes only results.json')
    if path.exists():
        raise FileExistsError('Preserve existing results; move them yourself before re-evaluation')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False)

def print_tables(report):
    def table(title,items):
        print(title)
        print('method         fields accepted coverage accepted_accuracy silent_error review abstain')
        for name,result in items.items():
            values=[result[k] for k in ('n_fields','n_accepted','coverage','accepted_accuracy','silent_error_rate','review_rate','abstain_rate')]
            print(f'{name:14}',*('not measured' if v is None else f'{v:.6g}' if isinstance(v,float) else v for v in values))
            print('  95% document-bootstrap intervals:',json.dumps(result['ci95'],sort_keys=True))
    table('MAIN',report['main'])
    for field,items in report['per_field'].items(): table('FIELD '+field,items)
    for condition,items in report['per_condition'].items(): table('CONDITION '+condition,items)
    print('MATCHED COVERAGE',json.dumps(report['matched_coverage']))
    print('ABLATION',report['ablation'])
    print('COST',json.dumps(report['cost']))
    print('ERRORS',report['call_errors'],'PARSE FAILURES',report['parse_failures'],'MISSING CALLS',len(report['missing_calls']))

SAME_KEYS=('main','per_field','per_condition','matched_coverage','risk_coverage','decisions','shared_wrong_fields',
           'missing_calls','call_errors','parse_failures','n_planned_documents','model_id','revision','quantisation','scorer')

def differences(saved,fresh,path=''):
    """Every place where two reports differ; floats may differ in the last digits between machines."""
    if isinstance(saved,dict) and isinstance(fresh,dict):
        return [d for k in sorted(set(saved)|set(fresh)) for d in
                (differences(saved[k],fresh[k],f'{path}/{k}') if k in saved and k in fresh else [f'{path}/{k} is in only one report'])]
    if isinstance(saved,list) and isinstance(fresh,list):
        if len(saved)!=len(fresh): return [f'{path}: {len(saved)} against {len(fresh)} items']
        return [d for i,(a,b) in enumerate(zip(saved,fresh)) for d in differences(a,b,f'{path}/{i}')]
    if isinstance(saved,float) and isinstance(fresh,(int,float)) and not isinstance(fresh,bool):
        return [] if math.isclose(saved,fresh,rel_tol=1e-9,abs_tol=1e-9) else [f'{path}: {saved} against {fresh}']
    return [] if saved==fresh else [f'{path}: {saved!r} against {fresh!r}']

def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]

def verify(names,is_frozen):
    """Recompute published results from saved readings. Reads only; returns True if everything matches."""
    import yaml
    as_of=date.fromisoformat(yaml.safe_load(Path('config.yaml').read_text(encoding='utf-8'))['policy']['as_of'])
    good=True
    for name in names:
        saved_path=RESULTS/f'{name}_results.json'
        if not saved_path.is_file():
            print(f'\n{name.upper()}: not measured')
            continue
        report=build_report(ReadCache(RESULTS/'reads'/f'{name}.jsonl').records,
            load_rows(Path('data/manifests')/f'{name}.labels.jsonl'),PUBLISHED[name],as_of,load_scorer(),is_frozen)
        saved=json.loads(saved_path.read_text(encoding='utf-8'))
        pick=lambda r: json.loads(json.dumps({k:r[k] for k in SAME_KEYS}))
        wrong=differences(pick(saved),pick(report))
        good&=not wrong
        print(f"\n{name.upper()}: {report['n_planned_documents']} bills | " + ('MATCHES the published results' if not wrong else f'{len(wrong)} DIFFERENCES'))
        for line in wrong[:10]: print('  ',line)
        tables=dict(report['main'])
        decisions=report['decisions']
        if AB_PATH.is_file():
            ab=json.loads(AB_PATH.read_text(encoding='utf-8'))
            for label,point in (('AB_conf*','strict'),('AB_conf_bal*','balanced')):
                decisions[label]=ab_decisions(decisions['ours'],ab,point)
                tables[label]=_table(decisions[label])
        print(f"  {'method':14}{'accepted':>9}{'wrong':>7}{'error':>8}{'95% range':>17}{'to a person':>13}")
        for label,t in tables.items():
            ci=t['ci95'].get('silent_error_rate')
            print(f"  {label:14}{t['n_accepted']:>9}{t['n_wrong_accepted']:>7}"
                  +(f"{t['silent_error_rate']:>8.1%}{ci['low']:>8.1%} to{ci['high']:>6.1%}" if ci and t['silent_error_rate'] is not None else f"{'-':>8}{'-':>17}")
                  +f"{t['review_rate']+t['abstain_rate']:>13.1%}")
        for a,b in (('ours','B2'),('ours','AB_conf*'),('ours_balanced','B2_balanced'),('ours_balanced','AB_conf_bal*')):
            if b in decisions:
                low,high=paired_difference(decisions[a],decisions[b])
                print(f'  error of {a} minus {b}: 95% range {100*low:+.1f} to {100*high:+.1f} points')
    print('\n* Added after the freeze as an extra comparison; fitted on calibration receipts only.')
    return good

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--from-cache',action='store_true')
    mode.add_argument('--live',action='store_true')
    mode.add_argument('--verify',action='store_true',help='recompute the published results and compare; writes nothing')
    parser.add_argument('--split',choices=(*ALLOWED_SPLITS,'test','challenge'))
    parser.add_argument('--reads',type=Path,nargs='+')
    parser.add_argument('--labels',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--output',type=Path,default=Path('outputs/results.json'))
    args=parser.parse_args()
    is_frozen=frozen()
    if args.verify:
        names=[args.split] if args.split else list(PUBLISHED)
        if any(n not in PUBLISHED for n in names): parser.error('--verify covers: '+', '.join(PUBLISHED))
        if 'test' in names and not is_frozen:
            parser.error('Needs the Git history with tag freeze-v1 and unchanged rules. Use git clone, not a zip download.')
        sys.exit(0 if verify(names,is_frozen) else 1)
    args.split=args.split or 'dev'
    row_split=PUBLISHED.get(args.split,args.split)
    try:
        guard_split(row_split,(),is_frozen)
    except ValueError as exc:
        parser.error(str(exc))
    if args.limit is not None and args.limit<1: parser.error('--limit must be positive')
    if args.output.exists(): parser.error('Output already exists; preserve it before re-evaluation')
    if args.live:
        if not args.manifest: parser.error('--live requires --manifest')
        from scripts.run_reads import run_cli
        run_cli(['--manifest',str(args.manifest),'--split',row_split,*(['--limit',str(args.limit)] if args.limit else [])])
    paths=args.reads or sorted(Path('outputs/reads_confidence').glob(args.split+'*.jsonl')) or sorted(Path('outputs/reads').glob(args.split+'*.jsonl'))
    if not paths: parser.error('No saved model reads. Performance: not measured')
    records=[]
    recovery_errors=[]
    for path in paths:
        cache=ReadCache(path)
        records.extend(cache.records)
        recovery_errors.extend(cache.errors)
    labels_path=args.labels or Path('data/manifests')/(args.split+'.labels.jsonl')
    truths=[json.loads(line) for line in labels_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    guard_split(row_split,truths,is_frozen)
    if args.limit:
        truths=sorted(truths,key=lambda r:r['doc_id'])[:args.limit]
        ids={r['doc_id'] for r in truths}
        records=[r for r in records if r['doc_id'] in ids]
    import yaml
    config=yaml.safe_load(Path('config.yaml').read_text(encoding='utf-8'))
    report=build_report(records,truths,row_split,date.fromisoformat(config['policy']['as_of']),load_scorer(),is_frozen)
    commit=subprocess.run(['git','rev-parse','HEAD'],check=True,capture_output=True,text=True).stdout.strip()
    report['code_commit']=commit
    report['working_tree_dirty']=bool(subprocess.run(['git','status','--porcelain'],check=True,capture_output=True,text=True).stdout.strip())
    report['input_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths,labels_path,Path('config.yaml')]}
    report['cache_recovery_errors']=recovery_errors
    # All validation occurs before outputs are created.
    for method in report['decisions']:
        decision_path=Path('outputs/decisions')/(args.split+'_'+method+'.jsonl')
        if decision_path.exists():
            raise FileExistsError(decision_path)
    write_report(report,args.output)
    for method,rows in report['decisions'].items():
        path=Path('outputs/decisions')/(args.split+'_'+method+'.jsonl')
        if path.exists(): raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    print_tables(report)

if __name__=='__main__':
    main()

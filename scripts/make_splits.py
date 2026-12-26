"""Generate split IDs from an image-hash inventory, without inspecting labels."""
from pathlib import Path
import argparse
import json
import random

SIZES = {'Full':(20,80,80,30,361), 'Reduced':(20,50,50,10,150), 'Minimal':(10,40,40,5,100)}

def make_splits(inventory, size, gate_ids=()):
    if size not in SIZES:
        raise ValueError('Choose Full, Reduced or Minimal after the gate.')
    ids, hashes = set(), {}
    for row in inventory:
        if set(row) - {'doc_id','source_split','image_sha'}:
            raise ValueError('Inventory may contain only doc_id, source_split, image_sha')
        if row['doc_id'] in ids:
            raise ValueError('Duplicate document ID')
        ids.add(row['doc_id'])
        if row['image_sha'] in hashes:
            raise ValueError(f"Duplicate image across inventory: {hashes[row['image_sha']]} and {row['doc_id']}")
        hashes[row['image_sha']] = row['doc_id']
        if row['source_split'] not in ('train','test'):
            raise ValueError('Unknown source split')
    train = sorted(r['doc_id'] for r in inventory if r['source_split']=='train')
    test = sorted(r['doc_id'] for r in inventory if r['source_split']=='test')
    gate_ids = sorted(set(gate_ids))
    if not set(gate_ids) <= set(train):
        raise ValueError('Gate IDs must all come from train')
    dev,fit,threshold,stress,ntest = SIZES[size]
    if len(gate_ids)>dev:
        raise ValueError('More gate receipts than development slots')
    if len(train)<dev+fit+threshold+stress or len(test)<ntest:
        raise ValueError('Inventory too small for chosen run size')
    rng = random.Random(42)
    remaining = [i for i in train if i not in gate_ids]
    rng.shuffle(remaining)
    partitions = {'dev':gate_ids+remaining[:dev-len(gate_ids)]}
    offset = dev-len(gate_ids)
    for name,n in [('calib-fit',fit),('calib-threshold',threshold),('stress-source',stress)]:
        partitions[name]=remaining[offset:offset+n]
        offset+=n
    rng.shuffle(test)
    partitions['test']=sorted(test[:ntest])
    all_ids = [i for split in partitions.values() for i in split]
    assert len(set(all_ids))==len(all_ids)
    return {'seed':42,'run_size':size,'gate_train_ids':gate_ids,'splits':partitions,
            'image_hashes':{r['doc_id']:r['image_sha'] for r in inventory if r['doc_id'] in set(all_ids)}}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--gate-report',type=Path,required=True)
    parser.add_argument('--size',choices=SIZES,required=True)
    parser.add_argument('--output',type=Path,default=Path('data/splits.json'))
    args=parser.parse_args()
    report=json.loads(args.gate_report.read_text(encoding='utf-8'))
    if not report.get('gate_train_ids') or report.get('gate_passed') is not True:
        parser.error('A manually inspected passing gate report with gate_train_ids is required.')
    inventory=[json.loads(line) for line in args.inventory.read_text(encoding='utf-8').splitlines() if line.strip()]
    result=make_splits(inventory,args.size,report['gate_train_ids'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
    print({k:len(v) for k,v in result['splits'].items()})

if __name__=='__main__':
    main()

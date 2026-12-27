"""Hosted-GPU sessions.

prepare_data/read_all: development and calibration. Test images are only hashed there.
prepare_final/read_final: the one final run after the freeze, on the reserved test receipts and the stress set.
"""
from pathlib import Path
import json
from pakkabill import FIELDS
from pakkabill.cache import ReadCache
from pakkabill.prepare import prepare, image_sha
from scripts.make_splits import make_splits
from scripts.run_reads import run_reads

READ_SPLITS = ('dev', 'calib-fit', 'calib-threshold')
EXPORT_SPLITS = READ_SPLITS + ('stress-source',)
MIN_DEV_PARSE_RATE = 0.9

def build_inventory(train_images, test_images, gate_ids):
    """Return unique inventory rows and a record of every dropped duplicate."""
    rows = []
    for source, images in (('train', train_images), ('test', test_images)):
        for index, image in enumerate(images):
            rows.append({'doc_id': f'sroie_{source}_{index:04d}', 'source_split': source,
                         'image_sha': image_sha(prepare(image, max_side=100000))})
    gate_ids = set(gate_ids)
    # Keep the gate receipt, else the test copy (so nothing we tune on is in test), else the first.
    order = sorted(rows, key=lambda r: (r['doc_id'] not in gate_ids, r['source_split'] != 'test', r['doc_id']))
    kept, dropped = {}, []
    for row in order:
        if row['image_sha'] in kept:
            dropped.append({'dropped': row['doc_id'], 'same_image_as': kept[row['image_sha']]['doc_id']})
        else:
            kept[row['image_sha']] = row
    return sorted(kept.values(), key=lambda r: r['doc_id']), dropped

def save_once(path, value):
    """Write JSON, or confirm that a resumed session chose exactly the same data."""
    path = Path(path)
    text = json.dumps(value, indent=2, ensure_ascii=False)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise RuntimeError(f'{path.name} differs from the earlier session; keep the old folder and ask for help')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')

def export_split(split, ids, hashes, get_row, data_dir):
    """Save images, a reading manifest without labels, and a separate scoring-label file."""
    data_dir = Path(data_dir)
    manifest, labels = [], []
    for doc_id in sorted(ids):
        if not doc_id.startswith('sroie_test_' if split == 'test' else 'sroie_train_'):
            raise ValueError('Only train receipts may be exported')
        row = get_row(int(doc_id.rsplit('_', 1)[1]))
        image = prepare(row['image'], max_side=100000)
        if image_sha(image) != hashes[doc_id]:
            raise ValueError('Image changed since the inventory was built: ' + doc_id)
        file = Path('images') / split / (doc_id + '.png')
        (data_dir / file).parent.mkdir(parents=True, exist_ok=True)
        image.save(data_dir / file)
        common = {'doc_id': doc_id, 'split': split, 'condition': 'clean', 'image_sha': hashes[doc_id]}
        manifest.append({**common, 'file': file.as_posix()})
        labels.append({**common, 'labels': {f: (row['entities'][f] or None) for f in FIELDS}})
    for kind, rows in (('reads', manifest), ('labels', labels)):
        (data_dir / f'{split}.{kind}.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return manifest

def prepare_data(train_images, test_images, get_row, gate_ids, size, data_dir, save_dir, provenance):
    inventory, dropped = build_inventory(train_images, test_images, gate_ids)
    splits = make_splits(inventory, size, gate_ids)
    save_once(Path(save_dir) / 'splits.json', splits)
    save_once(Path(save_dir) / 'data_provenance.json', {**provenance, 'duplicates_dropped': dropped})
    for split in EXPORT_SPLITS:
        export_split(split, splits['splits'][split], splits['image_hashes'], get_row, data_dir)
    print({k: len(v) for k, v in splits['splits'].items()}, '| duplicate images dropped:', len(dropped))
    return splits

def parse_rate(path):
    """Share of full readings (A and B, after any retry) with usable JSON."""
    final = {}
    for row in ReadCache(path).records:
        if row['logical_pass'] in ('A', 'B'):
            key = (row['doc_id'], row['logical_pass'])
            if key not in final or row['attempt'] > final[key]['attempt']:
                final[key] = row
    return sum(r['parse_ok'] for r in final.values()) / len(final) if final else 0.0

def read_all(model, data_dir, save_dir, prompt_dir, config, limit=None):
    data_dir, save_dir = Path(data_dir), Path(save_dir)
    settings = {'seed': 42, 'do_sample': False, 'max_new_tokens': config['model']['max_new_tokens'],
                'output_scores': True}
    for split in READ_SPLITS:
        manifest = [json.loads(x) for x in (data_dir / f'{split}.reads.jsonl').read_text(encoding='utf-8').splitlines()]
        output = save_dir / 'reads' / f'{split}.jsonl'
        print(f'=== {split}: {len(manifest)} receipts')
        run_reads(manifest, model, output, split, ('A', 'B'), limit, 0, 1, config['prepare']['max_side'],
                  Path(prompt_dir), data_dir, settings)
        rate = parse_rate(output)
        print(f'=== {split} saved. Usable JSON: {rate:.0%}')
        if split == 'dev' and rate < MIN_DEV_PARSE_RATE:
            raise RuntimeError('Under 90% of dev readings are usable. Stopped before calibration; send the dev file back.')
        records = ReadCache(output).records
        without = [r for r in records if not r.get('tokens')]
        print(f'=== {split}: confidence saved for {len(records) - len(without)} of {len(records)} readings')
        if split == 'dev' and without and not model.synthetic:
            raise RuntimeError('Confidence scores are missing: ' + str(without[0].get('token_error')))

def prepare_final(splits, get_train, get_test, data_dir, handwritten=()):
    """Export the reserved test receipts and build the stress set. Labels stay out of the reading manifests."""
    from scripts.make_stress import generate
    data_dir = Path(data_dir)
    hashes = splits['image_hashes']
    export_split('test', splits['splits']['test'], hashes, get_test, data_dir)
    export_split('stress-source', splits['splits']['stress-source'], hashes, get_train, data_dir)
    read = lambda name: [json.loads(x) for x in (data_dir / name).read_text(encoding='utf-8').splitlines()]
    root = data_dir / 'stress'
    if not (root / 'manifest.jsonl').exists():
        labels = {r['doc_id']: r['labels'] for r in read('stress-source.labels.jsonl')}
        generate(root, 'Reduced', [{**r, 'file': str(data_dir / r['file']), 'labels': labels[r['doc_id']]}
                                   for r in read('stress-source.reads.jsonl')])
    rows = [{**r, 'file': 'stress/' + r['file']} for r in read('stress/manifest.jsonl')]
    for source in handwritten:
        source = Path(source)
        for row in map(json.loads, source.read_text(encoding='utf-8').splitlines()):
            (root / 'F').mkdir(exist_ok=True)
            name = 'stress/F/' + Path(row['file']).name
            (data_dir / name).write_bytes((source.parent / row['file']).read_bytes())
            rows.append({**row, 'file': name})
    for row in rows:
        row['image_sha'] = image_sha(prepare(data_dir / row['file'], max_side=100000))
    keep = ('doc_id', 'split', 'condition', 'file', 'image_sha')
    for name, chosen in (('stress.reads.jsonl', [{k: r[k] for k in keep} for r in rows]), ('stress.labels.jsonl', rows)):
        (data_dir / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in chosen), encoding='utf-8')
    print('Test receipts:', len(splits['splits']['test']), '| stress images:', len(rows))

def read_final(model, data_dir, save_dir, prompt_dir, config):
    data_dir, save_dir = Path(data_dir), Path(save_dir)
    settings = {'seed': 42, 'do_sample': False, 'max_new_tokens': config['model']['max_new_tokens'], 'output_scores': True}
    for split in ('test', 'stress'):
        manifest = [json.loads(x) for x in (data_dir / f'{split}.reads.jsonl').read_text(encoding='utf-8').splitlines()]
        output = save_dir / 'reads' / f'{split}.jsonl'
        print(f'=== {split}: {len(manifest)} documents')
        run_reads(manifest, model, output, split, ('A', 'B'), None, 0, 1, config['prepare']['max_side'],
                  Path(prompt_dir), data_dir, settings, final_run=True)
        records = ReadCache(output).records
        print(f'=== {split} saved: {len(records)} readings, {sum(r["error"] is not None for r in records)} errors, '
              f'confidence for {sum(bool(r.get("tokens")) for r in records)}')

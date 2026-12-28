"""Pack the challenge bills for Kaggle and write their manifests. CPU only.

Reads data/challenge/manifest.jsonl, plus data/challenge/handwritten/manifest.jsonl if it exists.
The zip holds images and a reading manifest only: answers and planted instructions never leave this folder.
Run: python -m scripts.pack_challenge
"""
from pathlib import Path
import argparse, json, zipfile
from pakkabill import FIELDS
from pakkabill.prepare import image_sha, prepare

READ_KEYS = ('doc_id', 'split', 'condition', 'file', 'image_sha')

def collect(root):
    rows = []
    for manifest in (root / 'manifest.jsonl', root / 'handwritten/manifest.jsonl'):
        if manifest.is_file():
            for row in map(json.loads, manifest.read_text(encoding='utf-8').splitlines()):
                if set(row['labels']) != set(FIELDS):
                    raise ValueError('Four labels are required, null where absent: ' + row['doc_id'])
                file = manifest.parent / row['file']
                rows.append({**row, 'file': file.relative_to(root).as_posix(), 'image_sha': image_sha(prepare(file, max_side=100000))})
    if len({r['doc_id'] for r in rows}) != len(rows) or len({r['image_sha'] for r in rows}) != len(rows):
        raise ValueError('Every bill needs its own ID and its own image')
    return rows

def pack(root, manifests, output):
    rows = collect(root)
    lines = lambda chosen: ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in chosen)
    reads = lines({k: r[k] for k in READ_KEYS} for r in rows)
    manifests.mkdir(parents=True, exist_ok=True)
    for name, text in (('reads', reads), ('labels', lines(rows))):
        (manifests / f'challenge.{name}.jsonl').write_text(text, encoding='utf-8', newline='\n')
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_STORED) as archive:
        archive.writestr('challenge.reads.jsonl', reads)
        for row in rows:
            archive.write(root / row['file'], row['file'])
    return rows

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/challenge'))
    parser.add_argument('--manifests', type=Path, default=Path('data/manifests'))
    parser.add_argument('--output', type=Path, default=Path('outputs/pakkabill_challenge_input.zip'))
    args = parser.parse_args()
    packed = pack(args.root, args.manifests, args.output)
    print(len(packed), 'bills packed in', args.output)

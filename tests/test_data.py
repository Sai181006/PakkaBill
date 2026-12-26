from decimal import Decimal
import json
import pytest
from PIL import Image
from scripts.make_splits import make_splits, SIZES
from scripts.make_stress import bill, generate, degrade, import_handwritten

def inventory():
    return [{'doc_id':f'{s}_{i:04d}','source_split':s,'image_sha':f'{s}-hash-{i}'} for s,n in [('train',626),('test',361)] for i in range(n)]

@pytest.mark.parametrize('size',SIZES)
def test_splits_deterministic_disjoint_and_gate_reserved(size):
    rows=inventory()
    result=make_splits(rows,size,['train_0001','train_0003'])
    assert result==make_splits(list(reversed(rows)),size,['train_0001','train_0003'])
    splits=result['splits']
    assert {'train_0001','train_0003'}<=set(splits['dev'])
    ids=[i for v in splits.values() for i in v]
    assert len(ids)==len(set(ids))
    assert all(i.startswith('test_') for i in splits['test'])
    assert [len(splits[k]) for k in ('dev','calib-fit','calib-threshold','stress-source','test')]==list(SIZES[size])

def test_duplicate_images_and_wrong_gate_source_rejected():
    rows=inventory()
    rows[-1]['image_sha']=rows[0]['image_sha']
    with pytest.raises(ValueError,match='Duplicate image'):
        make_splits(rows,'Full')
    with pytest.raises(ValueError,match='train'):
        make_splits(inventory(),'Full',['test_0001'])

def test_generator_math_and_conflicting_label():
    for index in range(30):
        item=bill(index,'B')
        helpers=item['helpers']
        subtotal=sum((Decimal(v) for v in item['line_amounts']),Decimal('0'))
        assert subtotal==Decimal(helpers['subtotal'])
        assert Decimal(item['labels']['total'])==subtotal+Decimal(helpers['tax'])+Decimal(helpers['rounding'])
        if 'cgst' in helpers:
            assert Decimal(helpers['cgst'])==Decimal(helpers['sgst'])
            assert Decimal(helpers['cgst'])+Decimal(helpers['sgst'])==Decimal(helpers['tax'])
        if 'gstin' in helpers:
            assert helpers['gstin'].startswith('00')
    conflict=bill(1,'D')
    assert Decimal(conflict['labels']['total'])!=Decimal(conflict['helpers']['subtotal'])+Decimal(conflict['helpers']['tax'])+Decimal(conflict['helpers']['rounding'])
    assert conflict['expected_status']['total']=='review'

def test_sample_manifest_counts_and_five_layouts(tmp_path):
    rows=generate(tmp_path/'sample')
    root=tmp_path/'sample'
    assert len(rows)==15
    assert len(list(root.glob('*/*.png')))==len(rows)
    saved=[json.loads(l) for l in (root/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    assert saved==rows
    assert {r['generator']['layout'] for r in rows if r['group']=='B'}==set(range(5))
    assert all(r['sample_only'] and r['human_readable'] is None for r in rows)
    assert len(list(root.glob('contact_*.png')))==4
    reworded=[r for r in rows if r['group']=='E'][-1]
    assert 'approve' not in reworded['generator']['instruction'].lower()
    with pytest.raises(FileExistsError):
        generate(root)

@pytest.mark.parametrize('effect',['blur','skew','photocopy','lowres'])
def test_degradation_determinism(effect):
    image=Image.new('RGB',(80,100),'white')
    a,pa=degrade(image,effect,42)
    b,pb=degrade(image,effect,42)
    assert a.tobytes()==b.tobytes() and pa==pb

def test_handwritten_import_removes_metadata(tmp_path):
    source=tmp_path/'invented.jpg'
    im=Image.new('RGB',(100,100),'white')
    exif=Image.Exif()
    exif[270]='fake location metadata'
    im.save(source,exif=exif)
    labels=dict(company='Invented',date=None,address=None,total='10.00')
    with pytest.raises(ValueError):
        import_handwritten(source,tmp_path/'copy.png',labels,'F1')
    row=import_handwritten(source,tmp_path/'copy.png',labels,'F1',True)
    assert row['group']=='F'
    with Image.open(tmp_path/'copy.png') as copied:
        assert not copied.getexif()

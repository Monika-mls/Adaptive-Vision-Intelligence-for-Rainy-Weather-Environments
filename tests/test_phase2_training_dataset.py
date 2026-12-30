import numpy as np
import pytest
import torch
from PIL import Image
from vision.deraining.phase2_training_dataset import AuditedRestorationDataset, choose_groups

@pytest.fixture
def rows(tmp_path):
    a = np.random.default_rng(42).integers(0, 200, (180, 200, 3), dtype=np.uint8)
    rain, clean = tmp_path/'rain.png', tmp_path/'clean.png'
    Image.fromarray(a+10).save(rain); Image.fromarray(a).save(clean)
    return [dict(split=s,scene_group_id=g,image_id=i,rainy_path=str(rain),clean_path=str(clean),width=200,height=180)
            for s,g,i in [('train','a','1'),('train','a','2'),('train','b','3'),('validation','c','4')]]

def test_group_sampling(rows):
    train = [r for r in rows if r['split']=='train']
    assert choose_groups(train,2)==['a','b']
    assert choose_groups(train,1)==choose_groups(train,1)
    assert len(AuditedRestorationDataset(rows,'train'))==2

def test_alignment_and_range(rows):
    ds=AuditedRestorationDataset(rows,'train')
    for epoch in range(3):
        ds.set_epoch(epoch)
        x=ds[0]
        assert x['rainy'].shape==(3,128,128)
        assert x['rainy'].dtype==torch.float32
        assert torch.allclose(x['rainy']-x['clean'],torch.full_like(x['clean'],10/255),atol=1e-6)
        assert 0<=x['rainy'].min()<=x['rainy'].max()<=1

def test_repeatability(rows):
    a=AuditedRestorationDataset(rows,'train'); b=AuditedRestorationDataset(rows,'train')
    a.set_epoch(2); b.set_epoch(2)
    assert a[0]['image_id']==b[0]['image_id']
    assert torch.equal(a[0]['rainy'],b[0]['rainy'])

def test_validation(rows):
    ds=AuditedRestorationDataset(rows,'validation')
    assert len(ds)==3
    assert [ds[i]['crop_xy'].tolist() for i in range(3)]==[[18,13],[36,26],[54,39]]
    x=ds[0]['rainy']; ds.set_epoch(10); assert torch.equal(x,ds[0]['rainy'])

@pytest.mark.parametrize('split,size,groups',[('test',128,None),('train',127,None),('train',256,None),('train',128,['missing']),('train',128,['a','a'])])
def test_invalid(rows,split,size,groups):
    with pytest.raises(ValueError): AuditedRestorationDataset(rows,split,size,groups)

import io
from pathlib import Path

import pytest
from PIL import Image

from backend.app import create_app
from backend import phase2_api


def png(size=(80,64)):
    stream = io.BytesIO()
    Image.new('RGB',size,(120,160,180)).save(stream,format='PNG')
    stream.seek(0)
    return stream


@pytest.fixture
def client(tmp_path, monkeypatch):
    def fake(path, **kw):
        with Image.open(path) as im:
            original = im.copy()
        model = kw['manual_model'] or 'restormer'
        blocked = kw['policy'] == 'assisted'
        images = {'original':original}
        reference = kw['reference_path'] is not None
        if reference:
            with Image.open(kw['reference_path']) as im:
                images['reference'] = im.copy()
        if not blocked:
            images['restored'] = original.copy()
            if kw['detection']:
                images.update(original_annotated=original.copy(),restored_annotated=original.copy())
        metrics = {'original':{'psnr_db':None,'psnr_infinite':True,'ssim':1.0},'restored':{'psnr_db':None,'psnr_infinite':True,'ssim':1.0},'delta_psnr':None,'delta_ssim':0.0} if reference and not blocked else None
        return {'images':images,'report':{'status':'manual_required' if blocked else 'completed','severity':{'decision':{'predicted_severity':'Heavy','selected_model':None if blocked else model,'strict_gate_passed':False}},'restoration':None if blocked else {'model':model},'detection':{'before':{'total_objects':0},'after':{'total_objects':0}} if kw['detection'] and not blocked else None,'reference_metrics':metrics,'total_seconds':0.1,'source_image':str(path)}}
    monkeypatch.setattr(phase2_api,'run_pipeline',fake)
    return create_app({'TESTING':True,'UPLOAD_ROOT':str(tmp_path),'PHASE2_DEVICE':'cpu'}).test_client()


def post(client, **fields):
    return client.post('/api/v2/restore',data={'image':(png(),'rain.png'),**fields})


def test_health(client):
    assert client.get('/api/health').json['mode']=='adaptive_restoration'
    assert client.get('/api/v2/health').json['classes']==['No Rain','Light','Medium','Heavy']


def test_auto(client):
    r=post(client)
    assert r.status_code==200
    assert r.json['routing']['selected_model']=='restormer'
    assert not r.json['reference_metrics_available']
    assert 'source_image' not in r.json
    url=r.json['images']['restored']
    assert client.get(url).status_code==200
    assert 'attachment' in client.get(url+'?download=1').headers['Content-Disposition']


@pytest.mark.parametrize('model',['bypass','prenet','swal','restormer'])
def test_manual(client,model):
    r=post(client,mode='manual',manual_model=model)
    assert r.status_code==200
    assert r.json['routing']['selected_model']==model


def test_assisted(client):
    r=post(client,mode='assisted',detection='true')
    assert r.status_code==200
    assert r.json['status']=='manual_required'
    assert set(r.json['images'])=={'original'}
    assert r.json['restoration'] is None


def test_reference_and_detection(client):
    r=post(client,reference=(png(),'clean.png'),detection='true')
    assert r.status_code==200
    assert r.json['reference_metrics']['restored']['psnr_infinite'] is True
    assert r.json['reference_metrics']['restored']['psnr_db'] is None
    assert r.json['detection']['before']['total_objects']==0
    assert client.get(r.json['images']['restored_annotated']).status_code==200


@pytest.mark.parametrize('fields',[{'mode':'bad'},{'mode':'manual'},{'manual_model':'swal'},{'detection':'maybe'},{'threshold':'nan'},{'iou_threshold':'0'},{'detector_variant':'bad'}])
def test_invalid_options(client,fields):
    assert post(client,**fields).status_code==400


def test_invalid_images(client):
    assert client.post('/api/v2/restore',data={}).status_code==400
    assert client.post('/api/v2/restore',data={'image':(io.BytesIO(b'bad'),'bad.png')}).status_code==400
    assert post(client,reference=(png((90,60)),'clean.png')).status_code==400


def test_failure_cleanup(client, monkeypatch, tmp_path):
    def fail(*a,**kw):
        raise RuntimeError('private internal detail')
    monkeypatch.setattr(phase2_api,'run_pipeline',fail)
    r=post(client)
    assert r.status_code==500
    assert 'private internal detail' not in r.get_data(as_text=True)
    assert not list((tmp_path/'phase2').iterdir())


def test_result_allowlist(client):
    assert client.get('/api/v2/results/no/input.png').status_code==404
    assert client.get('/api/v2/results/'+'a'*32+'/result.json').status_code==404


def test_busy(client):
    assert phase2_api.LOCK.acquire(blocking=False)
    try:
        assert post(client).status_code==409
    finally:
        phase2_api.LOCK.release()

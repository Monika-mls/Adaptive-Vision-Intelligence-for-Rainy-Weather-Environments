import pytest
from PIL import Image
from vision.pipeline import adaptive_vision as avi

@pytest.fixture
def setup(tmp_path,monkeypatch):
    path=tmp_path/'input.png'; Image.new('RGB',(17,19),(10,20,30)).save(path)
    events=[]; state={'selected':'swal','status':'automatic_selected','fail':False,'wrong_size':False}
    class Predictor:
        def predict(self,path,**kwargs):
            events.append('predict');assert avi.read_rgb(path).size==(17,19)
            return {'decision':{'selected_model':state['selected'],'status':state['status']}}
        def unload(self):events.append('predictor_unload')
    class Restorer:
        def restore(self,image):
            events.append('restore')
            if state['fail']:raise RuntimeError('restore failed')
            return {'image':Image.new('RGB',(1,1)) if state['wrong_size'] else image.copy(),'metadata':{'model':state['selected']}}
        def unload(self):events.append('restorer_unload')
    class Detector:
        model=object()
        def warmup(self,iterations):events.append('warmup')
    detector=Detector()
    monkeypatch.setattr(avi,'make_predictor',lambda d:Predictor())
    monkeypatch.setattr(avi,'make_restorer',lambda k,d:Restorer())
    monkeypatch.setattr(avi,'make_detector',lambda v,d:detector)
    def compare(d,b,a,*args):
        events.append('compare'); return {'comparison':{}},b.copy(),a.copy()
    monkeypatch.setattr(avi,'compare_pair',compare)
    monkeypatch.setattr(avi,'clear_memory',lambda d:None)
    monkeypatch.setattr(avi,'reference_metrics',lambda *args:{'computed':True})
    return path,events,state,detector

@pytest.mark.parametrize('model',['swal','prenet','restormer'])
def test_sequential(setup,model):
    path,events,state,detector=setup;state['selected']=model
    result=avi.run_pipeline(path,device='cpu')
    assert events==['predict','predictor_unload','restore','restorer_unload','warmup','compare']
    assert detector.model is None and result['report']['status']=='completed'
    assert result['images']['restored'].size==(17,19)
    assert result['report']['reference_metrics'] is None

def test_bypass(setup):
    path,events,state,_=setup;state['selected']='bypass'
    r=avi.run_pipeline(path,device='cpu',detection=False)
    assert events==['predict','predictor_unload']
    assert r['images']['original'].tobytes()==r['images']['restored'].tobytes()
    assert r['report']['restoration']['inference_seconds']==0

def test_blocked(setup):
    path,events,state,_=setup;state.update(selected=None,status='manual_required')
    r=avi.run_pipeline(path,device='cpu',policy='assisted')
    assert events==['predict','predictor_unload']
    assert r['report']['status']=='manual_required' and 'restored' not in r['images']
    assert r['report']['detection'] is None

def test_no_detection(setup):
    path,events,_,_=setup;r=avi.run_pipeline(path,device='cpu',detection=False)
    assert 'compare' not in events and r['report']['detection'] is None

def test_reference(setup):
    path,_,_,_=setup;r=avi.run_pipeline(path,reference_path=path,device='cpu',detection=False)
    assert r['report']['reference_metrics']=={'computed':True}

def test_reference_mismatch(setup,tmp_path):
    path,events,_,_=setup;ref=tmp_path/'ref.png';Image.new('RGB',(1,1)).save(ref)
    with pytest.raises(ValueError):avi.run_pipeline(path,reference_path=ref,device='cpu')
    assert not events

def test_restore_failure_cleanup(setup):
    path,events,state,_=setup;state['fail']=True
    with pytest.raises(RuntimeError):avi.run_pipeline(path,device='cpu')
    assert events==['predict','predictor_unload','restore','restorer_unload']

def test_wrong_size(setup):
    path,events,state,_=setup;state['wrong_size']=True
    with pytest.raises(RuntimeError):avi.run_pipeline(path,device='cpu')
    assert 'compare' not in events and 'restorer_unload' in events

@pytest.mark.parametrize('kwargs',[{'policy':'invalid'},{'policy':'manual'},{'manual_model':'swal'},{'threshold':float('nan')},{'iou_threshold':0},{'detector_variant':'invalid'}])
def test_invalid_options(setup,kwargs):
    path,events,_,_=setup
    with pytest.raises(ValueError):avi.run_pipeline(path,device='cpu',**kwargs)
    assert not events

def test_manual(setup):
    path,_,state,_=setup;state.update(selected='restormer',status='manual_selected')
    r=avi.run_pipeline(path,device='cpu',policy='manual',manual_model='restormer',detection=False)
    assert r['report']['restoration']['model']=='restormer'

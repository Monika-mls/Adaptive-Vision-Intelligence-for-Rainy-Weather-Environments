import pytest
from phase2_checks.evaluate_paired_detection import select_scenes, agreement, aggregate


def prediction(name='car'):
    return {'class_id':3,'class_name':name,'confidence':0.9,'bbox':[0,0,10,10]}


def screen():
    return {'status':'completed','processed_scenes':110,'details':[
        {'scene_group_id':str(i),'image_paths':{k:k for k in ('No Rain','Light','Medium','Heavy')},
         'detector_result':{'detections':[prediction('car' if i<10 else 'chair')] if i<50 else []}}
        for i in range(110)]}


def test_selection():
    selected=select_scenes(screen())
    assert [c for c,_ in selected]==['traffic']*10+['other']*5+['zero']*5
    assert len({x['scene_group_id'] for _,x in selected})==20
    assert selected==select_scenes(screen())


def test_incomplete_report():
    r=screen(); r['processed_scenes']=5
    with pytest.raises(ValueError): select_scenes(r)


def test_identity():
    x=agreement([prediction()],[prediction()]); assert x['agreement_f1']==1 and x['mean_matched_iou']==1


def test_empty():
    x=agreement([],[]); assert x['agreement_f1'] is None and x['reference_retention'] is None


def test_extra():
    x=agreement([],[prediction()]); assert x['extra_predictions']==1 and x['agreement_f1']==0


def test_missing():
    x=agreement([prediction()],[]); assert x['missing_reference']==1 and x['reference_retention']==0


def test_aggregate():
    row={'policy':'balanced','cohort':'traffic','severity':'Light','selected_model':'bypass','delta_psnr':0,'delta_ssim':0}
    for phase, m in [('rainy',0),('restored',1)]:
        row.update({f'{phase}_reference_count':1,f'{phase}_prediction_count':1,f'{phase}_matched':m})
    x=aggregate([row])[0]; assert x['restored_micro_f1']==1 and x['rainy_micro_f1']==0 and x['rainy_bypass_count']==1

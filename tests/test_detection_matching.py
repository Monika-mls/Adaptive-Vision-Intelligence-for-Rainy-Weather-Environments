import pytest
from vision.detection.detection_matching import box_iou, compare_predictions


def detection(box=(0,0,10,10), confidence=.8, class_id=3, class_name='car'):
    return dict(bbox=box, confidence=confidence, class_id=class_id, class_name=class_name)


@pytest.mark.parametrize('a,b,expected', [((0,0,10,10),(0,0,10,10),1),((0,0,10,10),(10,0,20,10),0),((0,0,10,10),(5,0,15,10),1/3)])
def test_iou(a,b,expected):
    assert box_iou(a,b)==pytest.approx(expected)


@pytest.mark.parametrize('box', [(0,0,0,1),(0,0,1),(0,0,float('nan'),1)])
def test_invalid_boxes(box):
    with pytest.raises(ValueError): box_iou(box,(0,0,10,10))


def test_confidence_change():
    r=compare_predictions([detection(confidence=.6)],[detection(confidence=.9)])
    assert r['matched_count']==1
    assert r['mean_matched_confidence_delta']==pytest.approx(.3)


def test_class_mismatch():
    r=compare_predictions([detection()],[detection(class_id=1,class_name='person')])
    assert (r['matched_count'],r['new_count'],r['lost_count'])==(0,1,1)


def test_one_to_one():
    r=compare_predictions([detection(),detection()],[detection()])
    assert r['matched_count']==1 and r['lost_indices']==[1]


def test_highest_iou_first():
    r=compare_predictions([detection((1,0,11,10)),detection()],[detection()])
    assert r['matches'][0]['before_index']==1


@pytest.mark.parametrize('before,after,counts', [([],[],(0,0)),([],[detection()],(1,0)),([detection()],[],(0,1))])
def test_empty(before,after,counts):
    r=compare_predictions(before,after)
    assert (r['new_count'],r['lost_count'])==counts
    assert r['mean_matched_iou'] is None
    assert r['mean_matched_confidence_delta'] is None


def test_threshold():
    assert compare_predictions([detection()],[detection((5,0,15,10))])['matched_count']==0


@pytest.mark.parametrize('threshold',[0,1.1,float('nan')])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError): compare_predictions([],[],threshold)


def test_invalid_confidence():
    with pytest.raises(ValueError): compare_predictions([detection(confidence=1.1)],[])

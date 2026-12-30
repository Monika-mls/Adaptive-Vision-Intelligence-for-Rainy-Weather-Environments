from phase2_checks.install_detection_d14 import patch
from vision.detection.restoration_fusion import fuse_original_first

def d(label,score,box):
    return {'class_name':label,'confidence':score,'bbox':box}

def test_original_first():
    raw=[d('car',.8,[0,0,10,10]),d('person',.2,[40,40,50,50])]
    restored=[d('bus',.99,[0,0,10,10]),d('car',.95,[0,0,10,10]),
              d('person',.7,[40,40,50,50]),d('truck',.54,[70,70,80,80])]
    result=fuse_original_first(raw,restored)
    assert [(x['class_name'],x['confidence'],x['evidence_view']) for x in result]==[
        ('car',.8,'original'),('person',.7,'restored')]
    assert raw[1]['confidence']==.2
    assert len(fuse_original_first(raw,restored,identical=True))==2

def test_installer():
    source='<Detection data={result.detection} images={images}/>'
    updated=patch(source)
    assert source in updated and 'OriginalDetectionOverlay' in updated
    assert patch(updated)==updated
    try: patch('<Other/>')
    except ValueError: pass
    else: raise AssertionError('Missing hook should fail')

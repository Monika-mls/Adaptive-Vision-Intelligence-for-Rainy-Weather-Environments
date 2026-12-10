import pytest
from PIL import Image
from vision.detection.detection_comparison import compare_images


class DummyDetector:
    def __init__(self): self.calls=[]
    def detect(self,source,threshold):
        self.calls.append((source.size,threshold))
        return dict(model='dummy',weights='dummy',device='cpu',confidence_threshold=threshold,image_size=list(source.size),total_objects=0,detections=[]),source.copy()


def test_same_detector_twice():
    detector=DummyDetector(); image=Image.new('RGB',(31,33))
    report,a,b=compare_images(detector,image,image,.7)
    assert detector.calls==[((31,33),.7),((31,33),.7)]
    assert report['comparison']['matched_count']==0
    assert a.size==b.size==image.size


def test_size_mismatch():
    detector=DummyDetector()
    with pytest.raises(ValueError): compare_images(detector,Image.new('RGB',(10,10)),Image.new('RGB',(11,10)))
    assert not detector.calls


def test_invalid_source():
    with pytest.raises(TypeError): compare_images(DummyDetector(),'path',None)


def test_settings_mismatch():
    class Changed(DummyDetector):
        def detect(self,source,threshold):
            r,a=super().detect(source,threshold)
            r['model']=str(len(self.calls))
            return r,a
    image=Image.new('RGB',(10,10))
    with pytest.raises(RuntimeError): compare_images(Changed(),image,image)

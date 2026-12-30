import io,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from phase2_checks import dawn_detection_d4 as d


def item(name,c='car'):
    return {'name':name,'width':8,'height':8,'boxes':[{'class_name':c,'bbox':[1,1,5,5],'ignore':False}]}


class TestD4(unittest.TestCase):
    def test_split_class_coverage_disjoint_reproducible(self):
        rows=[item(f'{c}{i}',c) for c in d.CLASSES for i in range(8)]
        train,val,attempt=d.internal_split(rows,2026,10)
        self.assertEqual((train,val,attempt),d.internal_split(list(reversed(rows)),2026,10))
        self.assertEqual(len(train),30);self.assertEqual(len(val),10)
        self.assertEqual(set(d.counts(train)),set(d.CLASSES));self.assertEqual(set(d.counts(val)),set(d.CLASSES))
        self.assertTrue({i['name'] for i in train}.isdisjoint(i['name'] for i in val))

    def test_impossible_coverage(self):
        rows=[item(c,c) for c in d.CLASSES]
        with self.assertRaisesRegex(ValueError,'Cannot cover'):d.internal_split(rows,2026,2)

    def test_training_views_only_nonbypass_twice(self):
        rows=[item('a'),item('b')];r={'a':{'selected_model':'bypass'},'b':{'selected_model':'swal'}}
        self.assertEqual([(i['name'],a) for i,a in d.training_views(rows,r)],[('a',0.),('b',0.),('b',1.)])

    def test_category_ids_and_target_boxes(self):
        categories=['__background__','person','bicycle','car','motorcycle','truck','bus']
        mapping=d.label_ids(categories);self.assertEqual(mapping['car'],3);self.assertEqual(mapping['truck'],5)
        self.assertEqual(d.target_lists(item('a'),mapping),([[1,1,5,5]],[3]))
        with self.assertRaises(ValueError):d.label_ids(['__background__','car'])

    def test_invalid_targets(self):
        row=item('a');mapping={c:idx+1 for idx,c in enumerate(d.CLASSES)}
        row['boxes'][0]['ignore']=True
        with self.assertRaisesRegex(ValueError,'ignored'):d.target_lists(row,mapping)
        row['boxes'][0]['ignore']=False;row['boxes'][0]['bbox']=[1,1,20,5]
        with self.assertRaisesRegex(ValueError,'Invalid'):d.target_lists(row,mapping)

    def test_freeze_predictor_only(self):
        class Param:
            def __init__(self):self.requires_grad=True
            def requires_grad_(self,v):self.requires_grad=v
        p1,p2,p3=Param(),Param(),Param();predictor=SimpleNamespace(parameters=lambda:iter([p2,p3]))
        model=SimpleNamespace(parameters=lambda:iter([p1,p2,p3]),roi_heads=SimpleNamespace(box_predictor=predictor))
        self.assertEqual(d.configure_predictor(model),(predictor,[p2,p3]));self.assertFalse(p1.requires_grad);self.assertTrue(p2.requires_grad)

    def test_training_modes(self):
        class Mod:
            def __init__(self):self.training=True
            def eval(self):self.training=False
        model=SimpleNamespace(train=lambda:None,backbone=Mod(),rpn=Mod(),roi_heads=SimpleNamespace(training=True,box_head=Mod(),box_roi_pool=Mod()))
        d.training_mode(model);self.assertFalse(model.backbone.training);self.assertFalse(model.rpn.training);self.assertTrue(model.roi_heads.training)

    def test_mock_evaluate_uses_current_detector_for_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);images=root/'images';images.mkdir();run=root/'run';run.mkdir();(run/'restored').mkdir()
            rows=[item('a.jpg'),item('b.jpg')];r={'a.jpg':{'selected_model':'bypass'},'b.jpg':{'selected_model':'swal'}}
            for row in rows:
                Image.new('RGB',(8,8)).save(images/row['name']);Image.new('RGB',(8,8)).save(d.restored_path(run,row['name']))
            calls=[]
            class Detector:
                model=SimpleNamespace(eval=lambda:None)
                def detect(self,im,threshold):
                    calls.append(im);return {'image_size':[8,8],'detections':[{'class_name':'car','bbox':[1,1,5,5],'confidence':.9}],'inference_ms':1.0,'peak_gpu_allocated_mib':None},None
            stream=io.StringIO();metrics=d.evaluate(Detector(),rows,images,run,r,0,stream)
            self.assertEqual(len(calls),4);self.assertEqual(len(stream.getvalue().splitlines()),6)
            self.assertEqual(d.metric_key(metrics),(1.,1.))


if __name__=='__main__':unittest.main()

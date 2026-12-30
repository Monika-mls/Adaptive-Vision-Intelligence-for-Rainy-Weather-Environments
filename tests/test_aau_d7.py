"""Small deterministic checks; no GPU, weights or dataset required."""
import unittest

import numpy as np

from phase2_checks.aau_detection_d7 import (
    check_masks, classify_annotation, evaluate, compare, ignore_fraction, iou, detect,
)


def item(boxes=(), ignore=None, iid=1):
    ignore = np.zeros((10,10), dtype=np.int32) if ignore is None else ignore
    return {"id":iid,"width":10,"height":10,"boxes":list(boxes),
            "ignore_integral":np.pad(ignore,((1,0),(1,0))).cumsum(0).cumsum(1)}


def gt(iid=1, box=(0,0,5,5), hidden=False, label="car"):
    return {"id":iid,"bbox":box,"class_name":label,"ignore":hidden}


def pred(box=(0,0,5,5), conf=.9, label="car"):
    return {"bbox":box,"confidence":conf,"class_name":label}


class TestD7(unittest.TestCase):
    def test_mask_consistency(self):
        full=np.array([[170,201],[0,0]])
        no=np.array([[200,201],[0,0]])
        only=np.array([[200,0],[0,0]])
        self.assertTrue(check_masks(full,no,only)[0,0])
        with self.assertRaises(RuntimeError): check_masks(full,no,np.zeros_like(only))

    def test_visible_hidden_and_unresolved(self):
        f=np.array([[170,201],[0,0]])
        n=np.array([[200,201],[0,0]])
        o=np.array([[200,0],[0,0]])
        self.assertEqual(classify_annotation([0,0,1,1],200,f,n,o),"mask_supported_hidden_instance")
        self.assertEqual(classify_annotation([1,0,2,1],201,f,n,o),"visible_instance")
        self.assertEqual(classify_annotation([0,0,1,1],202,f,n,o),"unresolved_retained")
        self.assertEqual(classify_annotation([0,0,1,1],201,f,n,o),"unresolved_retained")

    def test_hidden_requires_absence_globally(self):
        f=np.array([[170,200],[0,0]])
        n=np.array([[200,200],[0,0]])
        o=np.array([[200,0],[0,0]])
        self.assertEqual(classify_annotation([0,0,1,1],200,f,n,o),"unresolved_retained")

    def test_iou(self):
        self.assertAlmostEqual(iou([0,0,2,2],[1,0,3,2]),1/3)
        self.assertEqual(iou([0,0,1,1],[1,0,2,1]),0)

    def test_ignore_fraction(self):
        mask=np.zeros((10,10),dtype=int); mask[:5,:3]=1
        self.assertAlmostEqual(ignore_fraction(item(ignore=mask),[0,0,5,5]),.6)
        self.assertEqual(ignore_fraction(item(ignore=mask),[0,0,.2,.2]),0)

    def test_match_before_ignore_and_duplicates(self):
        mask=np.ones((10,10),dtype=int)
        i=item([gt()],mask)
        p={1:[pred(),pred(conf=.8),pred(box=(6,6,9,9),conf=.7)]}
        s=evaluate([i],p)
        self.assertEqual((s["at_0.5"]["tp"],s["at_0.5"]["fp"],s["ignored_predictions_at_0.5"]),(1,1,1))
        self.assertEqual(s["map50_retained"],1.)

    def test_strict_vs_masked(self):
        i=item([gt(hidden=True)])
        p={1:[pred()]}
        a=evaluate([i],p,True); b=evaluate([i],p,False)
        self.assertEqual(a["at_0.5"]["tp"],0)
        self.assertEqual(a["ignored_predictions_at_0.5"],1)
        self.assertIsNone(a["map50_retained"])
        self.assertEqual(b["at_0.5"]["tp"],1)

    def test_unsupported_class_false_positive(self):
        i=item([gt()])
        s=evaluate([i],{1:[pred(),pred(label="motorcycle")]})
        self.assertEqual(s["classes_in_map"],1)
        self.assertIsNone(s["classes"]["motorcycle"]["ap50_retained"])
        self.assertEqual(s["at_0.5"]["fp"],1)

    def test_low_score_ap_not_operating_point(self):
        i=item([gt()])
        s=evaluate([i],{1:[pred(conf=.2)]})
        self.assertEqual(s["map50_retained"],1.)
        self.assertEqual(s["at_0.5"]["fn"],1)

    def test_paired_delta(self):
        i=item([gt()])
        c=compare([i],{1:[]},{1:[pred()]})
        self.assertEqual(c["delta_map50_retained"],1.)
        self.assertEqual(c["delta_at_0.5"]["recall"],1.)

    def test_empty_frame_contributes_fp(self):
        i=item([gt()]); j=item(iid=2)
        s=evaluate([i,j],{1:[pred(conf=.8)],2:[pred()]})
        self.assertEqual(s["at_0.5"]["fp"],1)
        self.assertAlmostEqual(s["map50_retained"],.5)

    def test_detector_dict_box_and_motorbike_alias(self):
        class Dummy:
            def detect(self, name, threshold):
                self.threshold=threshold
                return {"image_size":[10,10],"inference_ms":1.0,"detections":[
                    {"class_name":"motorbike","confidence":.9,"bbox":{"x1":-2,"y1":1,"x2":9,"y2":5}},
                    {"class_name":"dog","confidence":.8,"bbox":[0,0,3,3]}]},None
        d=Dummy(); predictions,elapsed,peak=detect(d,"dummy",item())
        self.assertEqual(d.threshold,.01)
        self.assertEqual(predictions,[{"class_name":"motorcycle","confidence":.9,"bbox":[0.,1.,9.,5.]}])

    def test_missed_prediction_image_rejected(self):
        with self.assertRaises(RuntimeError): evaluate([item()],{})


if __name__ == "__main__":
    unittest.main()

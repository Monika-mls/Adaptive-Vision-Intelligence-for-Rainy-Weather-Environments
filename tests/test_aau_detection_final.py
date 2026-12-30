import unittest
from phase2_checks.aau_detection_final import (
    choose_candidate, key, targets, label_ids, report_pair, D7_HASHES,
)
from phase2_checks import aau_detection_d7 as d7
import numpy as np


def metric(ap,f1):
    return {"mask_aware":{"restored":{"map50_retained":ap,"at_0.5":{"f1":f1}}}}


class TestFinalAAU(unittest.TestCase):
    def test_improvement(self):
        base=metric(.15,.32); good=metric(.18,.34)
        self.assertTrue(choose_candidate(base,good,base))
        self.assertEqual(key(good),(.18,.34))

    def test_reject_f1_regression(self):
        base=metric(.15,.32)
        self.assertFalse(choose_candidate(base,metric(.20,.30),base))

    def test_reject_ap_regression(self):
        base=metric(.15,.32)
        self.assertFalse(choose_candidate(base,metric(.14,.50),base))

    def test_tie_retains_earlier_epoch(self):
        base=metric(.15,.32)
        self.assertFalse(choose_candidate(base,base,base))
        self.assertFalse(choose_candidate(base,metric(.18,.33),metric(.18,.34)))

    def test_flip_and_hidden_target(self):
        i={"width":100,"height":50,"boxes":[
            {"bbox":[10,3,30,20],"class_name":"car","ignore":True},
            {"bbox":[40,10,55,22],"class_name":"person","ignore":False}]}
        b,l=targets(i,{"car":3,"person":1},True)
        self.assertEqual(b,[[70,3,90,20],[45,10,60,22]])
        self.assertEqual(l,[3,1])

    def test_invalid_box(self):
        with self.assertRaises(RuntimeError):
            targets({"width":100,"height":50,"boxes":[{"bbox":[-1,0,10,20],"class_name":"car"}]},{"car":3})

    def test_label_mapping(self):
        cats=["background","person","bicycle","car","motorcycle","airplane","bus","train","truck"]
        self.assertEqual(label_ids(cats)["car"],3)
        with self.assertRaises(RuntimeError): label_ids(cats+["car"])

    def test_pair_strict_and_masked(self):
        i={"id":1,"width":10,"height":10,"boxes":[
            {"id":1,"bbox":[0,0,5,5],"class_name":"car","ignore":False}],
            "ignore_integral":np.zeros((11,11),dtype=int)}
        raw={1:[]}
        restored={1:[{"bbox":[0,0,5,5],"class_name":"car","confidence":.9}]}
        report=report_pair([i],raw,restored)
        self.assertEqual(report["mask_aware"]["delta_map50_retained"],1.)
        self.assertEqual(report["strict_all_boxes"]["delta_map50_retained"],1.)

    def test_lock_keys(self):
        self.assertEqual(set(D7_HASHES),{"plan.json","summary.json","predictions.jsonl","restoration_reports.json"})
        self.assertTrue(all(len(v)==64 for v in D7_HASHES.values()))


if __name__=="__main__": unittest.main()

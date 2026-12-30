import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from phase2_checks import dawn_detection_d5 as d


def item(name, sha="a", dhash=0):
    return {"name": name, "image_sha256": sha, "dhash": dhash, "width": 8, "height": 8,
            "boxes": [{"class_name": "car", "bbox": [1,1,5,5], "ignore": False}]}


class TestD5(unittest.TestCase):
    def test_canonical_hash(self):
        self.assertEqual(d.canonical_items_hash([{"b":2,"a":1}]),d.canonical_items_hash([{"a":1,"b":2}]))
        self.assertNotEqual(d.canonical_items_hash([{"a":1}]),d.canonical_items_hash([{"a":2}]))

    def test_overlap_and_unique(self):
        dev=[item("a.jpg")]
        with self.assertRaisesRegex(RuntimeError,"overlap"): d.reject_overlap(dev,[item("b.jpg","a",63)])
        with self.assertRaisesRegex(RuntimeError,"overlap"): d.reject_overlap(dev,[item("b.jpg","b",15)])
        with self.assertRaisesRegex(RuntimeError,"overlap"): d.reject_overlap(dev,[item("a.jpg","b",63)])
        d.reject_overlap(dev,[item("b.jpg","b",63)])
        with self.assertRaisesRegex(RuntimeError,"Duplicate"): d.reject_overlap(dev,[item("b.jpg","b",63)]*2)

    def test_pinned_hash_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"x"; f.write_bytes(b"ok")
            d.check_hash(f,d.digest(b"ok"))
            with self.assertRaisesRegex(RuntimeError,"changed"):d.check_hash(f,d.digest(b"bad"))

    def test_head_contract(self):
        summary={"target_class_ids":{"car":3},"trainable_params":42,
                 "best":{"1.0":{"overall":{"map50_retained":.5,"threshold_sweep":{"0.5":{"f1":.6}}}}}}
        cats=["background","car"]
        payload={"format":"avi_dawn_roi_predictor_v1","predictor_state_dict":{"x":1},
                 "metadata":{"base_model":"Faster R-CNN MobileNetV3-Large High FPN COCO_V1",
                    "detector_variant":"high","epoch":2,"categories":cats,"target_class_ids":{"car":3},
                    "trainable_params":42,"plan_sha256":d.D4_PLAN_SHA,"validation_full_restored_map50":.5,
                    "validation_full_restored_f1_at_0.5":.6}}
        self.assertEqual(d.validate_head(payload,{},summary,cats),{"x":1})
        with self.assertRaisesRegex(RuntimeError,"metadata"):d.validate_head(payload,{},summary,list(reversed(cats)))
        payload["metadata"]["epoch"]=3
        with self.assertRaisesRegex(RuntimeError,"metadata"):d.validate_head(payload,{},summary,cats)

    def test_paired_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/"run";(out/"restored").mkdir(parents=True)
            items=[item("a.jpg"),item("b.jpg")]
            records={"a.jpg":{"selected_model":"bypass"},"b.jpg":{"selected_model":"swal"}}
            for i in items:
                Image.new("RGB",(8,8)).save(root/i["name"])
                Image.new("RGB",(8,8)).save(out/"restored"/(Path(i["name"]).stem+".png"))
            calls=[]
            class Det:
                def detect(self, im, threshold):
                    calls.append(threshold)
                    return {"image_size":[8,8],"detections":[{"class_name":"car","bbox":[1,1,5,5],"confidence":.9}],
                            "inference_ms":4.,"peak_gpu_allocated_mib":20.},None
            pred={};timing={}
            for model in d.MODELS:
                stream=io.StringIO()
                pred[model],timing[model]=d.evaluate(Det(),model,items,root,out,records,stream)
                self.assertEqual(len(stream.getvalue().splitlines()),4)
                self.assertEqual(timing[model]["new_inferences"],3)
                rows=[json.loads(line) for line in stream.getvalue().splitlines()]
                self.assertEqual(sum(r["inference_ms"] is None for r in rows),1)
            self.assertEqual(calls,[.01]*6)
            report=d.summarize(items,records,pred,timing)
            self.assertEqual(report["primary_fine_tuning_effect_on_restored"]["map50_retained"],0.)
            self.assertEqual(report["secondary_end_to_end_effect"]["f1"],0.)
            self.assertEqual(report["metrics"]["fine_tuned"]["restored"]["map50_retained"],1.)
            self.assertFalse(report["training_performed"])
            self.assertFalse(report["deployment_changed"])


if __name__=="__main__": unittest.main()

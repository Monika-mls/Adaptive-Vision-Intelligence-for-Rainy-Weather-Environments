import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

from phase2_checks import dawn_detection_d2 as d


def xml(filename="rain_storm-985", width=100, height=80, label="car", xmax=50):
    return f"""<annotation><filename>{filename}</filename><size><width>{width}</width><height>{height}</height></size><object><name>{label}</name><difficult>0</difficult><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>{xmax}</xmax><ymax>60</ymax></bndbox></object></annotation>""".encode()


def item(name, dhash, sha=None):
    return {"name":name,"dhash":dhash,"image_sha256":sha or name,
            "boxes":[{"class_name":"car","bbox":[10,20,50,60],"ignore":False}]}


class TestDawnD2(unittest.TestCase):
    def test_actual_filename_omits_extension(self):
        self.assertEqual(d.parse_xml(xml(),"rain_storm-985.jpg",100,80)[0]["bbox"], [10,20,50,60])

    def test_invalid_annotation(self):
        for source,filename in [(xml(width=99),"rain_storm-985.jpg"),
             (xml(xmax=101),"rain_storm-985.jpg"),(xml(label="unknown"),"rain_storm-985.jpg"),
             (xml(),"different.jpg")]:
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                d.parse_xml(source,filename,100,80)

    def test_group_transitive_and_exact(self):
        items=[item("a",0),item("b",15),item("c",255),item("d",2**64-1,"b"),item("e",0xF0F0F0F0F0F0F0F0)]
        groups=d.group_duplicates(items)
        self.assertEqual(sorted(sorted(x["name"] for x in g) for g in groups),[["a","b","c","d"],["e"]])

    def test_split_deterministic_and_no_duplicate_leakage(self):
        items=[item("a",0),item("b",1),item("c",0xFFFF),item("d",0xFFFFFFFF),item("e",0xFFFFFFFFFFFFFFFF)]
        first=d.split_items(items,2,42)
        self.assertEqual(first,d.split_items(items,2,42))
        dev, holdout, duplicates=first
        self.assertEqual((len(dev),len(holdout)),(2,2))
        self.assertTrue({i["name"] for i in dev}.isdisjoint(i["name"] for i in holdout))
        self.assertEqual(duplicates,[["a","b"]])

    def test_score_perfect_target(self):
        items=[item("a",0)]
        predictions={"a":[{"class_name":"car","bbox":[10,20,50,60],"confidence":.95}]}
        s=d.score(items,predictions)
        self.assertEqual((s["map50_retained"],s["threshold_sweep"]["0.5"]["f1"]),(1,1))

    def test_score_false_positive_and_missed_object(self):
        items=[item("a",0)]
        predictions={"a":[{"class_name":"truck","bbox":[10,20,50,60],"confidence":.95}]}
        s=d.score(items,predictions)
        self.assertEqual((s["map50_retained"],s["threshold_sweep"]["0.5"]["fp"],s["threshold_sweep"]["0.5"]["fn"]),(0,1,1))

    def test_holdout_rejected(self):
        with self.assertRaisesRegex(ValueError,"holdout"):
            d.validate_development({"dataset":"DAWN v3 Rain","split":"holdout","classes":list(d.CLASSES)})

    def test_changed_image_rejected(self):
        with tempfile.TemporaryDirectory() as dirname:
            path=Path(dirname); (path/"a.jpg").write_bytes(b"not original")
            m={"dataset":"DAWN v3 Rain","split":"development","classes":list(d.CLASSES),"images_root":str(path),"items":[item("a.jpg",0)]}
            with self.assertRaisesRegex(ValueError,"changed"): d.validate_development(m)

    def test_benchmark_with_dummy_detector(self):
        with tempfile.TemporaryDirectory() as dirname:
            tmp_path=Path(dirname)
            path=tmp_path/"sample.jpg"; path.write_bytes(b"fixture")
            row={**item(path.name,0,hashlib.sha256(b"fixture").hexdigest()),"width":100,"height":80}
            manifest=tmp_path/"development_manifest.json"
            manifest.write_text(json.dumps({"dataset":"DAWN v3 Rain","split":"development","classes":list(d.CLASSES),"images_root":str(tmp_path),"items":[row]}))
            class Dummy:
                def __init__(self,**kwargs): pass
                def warmup(self,iterations): pass
                def detect(self,path,threshold):
                    return {"image_size":[100,80],"inference_ms":10,"peak_gpu_allocated_mib":None,
                            "detections":[{"class_name":"car","bbox":[10,20,50,60],"confidence":.95}]},None
            mods={name:ModuleType(name) for name in ("vision","vision.detection","vision.detection.faster_rcnn_adapter","vision.detection.ssdlite_adapter","torch")}
            mods["vision.detection.faster_rcnn_adapter"].FasterRCNNDetector=Dummy
            mods["vision.detection.ssdlite_adapter"].SSDLiteDetector=Dummy
            with patch.dict(sys.modules, mods):
                d.benchmark(SimpleNamespace(manifest=manifest,device="cpu",variants=["high","320","ssdlite"]))
            summary=json.loads(next(tmp_path.glob("benchmark_*/summary.json")).read_text())
            self.assertEqual([m["rainy"]["map50_retained"] for m in summary["models"]],[1,1,1])


if __name__=="__main__": unittest.main()

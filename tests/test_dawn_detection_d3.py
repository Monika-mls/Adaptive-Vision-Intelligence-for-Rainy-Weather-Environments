import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from PIL import Image
from phase2_checks import dawn_detection_d3 as d


def item(path,label="car"):
    return {"name":path.name,"width":100,"height":80,"image_sha256":d.file_digest(path),
            "boxes":[{"class_name":label,"bbox":[10,10,50,60],"ignore":False}]}


def create_image(root,name,orientation=1):
    path=root/name
    im=Image.new("RGB",(100,80),(5,40,100))
    exif=im.getexif();exif[274]=orientation
    im.save(path,exif=exif)
    return path


def result_for(image,severity="No Rain",route="bypass"):
    return {"report":{"status":"completed","policy":"original","training_performed":False,
        "severity":{"decision":{"predicted_severity":severity,"selected_model":route,"confidence":.8}},
        "restoration":{"model":route,"inference_seconds":.1,"resizing_performed":False}},
        "images":{"original":image,"restored":image.copy()}}


class TestDawnD3(unittest.TestCase):
    def test_plan_class_coverage_and_exif(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rows=[item(create_image(root,f"{i}.jpg"),label) for i,label in enumerate(["car","car","truck","bus","motorcycle","person"])]
            rows.append(item(create_image(root,"mirror.jpg",2)))
            ordered,excluded=d.make_plan(rows,root)
            self.assertEqual([x["name"] for x in ordered[:5]],["3.jpg","0.jpg","4.jpg","5.jpg","2.jpg"])
            self.assertEqual(excluded,[{"name":"mirror.jpg","orientation":2}])

    def test_route_mismatch_rejected(self):
        im=Image.new("RGB",(100,80))
        with self.assertRaisesRegex(RuntimeError,"mapping"):
            d.check_pipeline_result(result_for(im,"Heavy","swal"),{"name":"x","width":100,"height":80})

    def test_changed_bypass_rejected(self):
        im=Image.new("RGB",(100,80)); result=result_for(im)
        result["images"]["restored"].putpixel((5,5),(1,2,3))
        with self.assertRaisesRegex(RuntimeError,"Bypass"):
            d.check_pipeline_result(result,{"name":"x","width":100,"height":80})

    def test_result_geometry_rejected(self):
        im=Image.new("RGB",(100,80)); result=result_for(im)
        result["images"]["restored"]=Image.new("RGB",(50,40))
        with self.assertRaisesRegex(RuntimeError,"geometry"):
            d.check_pipeline_result(result,{"name":"x","width":100,"height":80})

    def test_summary_counts(self):
        rows=[{"name":"a","boxes":[{"class_name":"car","bbox":[10,10,50,60],"ignore":False}]}]
        p={"a":[]}; q={"a":[{"class_name":"car","bbox":[10,10,50,60],"confidence":.9}]}
        summary=d.summarize(rows,p,q)
        self.assertEqual(summary["delta_map50_retained"],1)
        self.assertEqual(summary["delta_at_0.5"]["tp"],1)

    def test_restore_cache_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=create_image(root,"a.jpg");row=item(p)
            (root/"restored").mkdir();(root/"records").mkdir()
            calls=[]
            def restore(path,**kwargs):
                calls.append(path)
                with Image.open(path) as im:return result_for(im.convert("RGB"))
            record,dest,cached=d.restore_one(row,root,root,"cpu",restore,{})
            self.assertFalse(cached)
            _,_,cached=d.restore_one(row,root,root,"cpu",restore,{})
            self.assertTrue(cached);self.assertEqual(len(calls),1)
            dest.write_bytes(b"bad")
            with self.assertRaisesRegex(RuntimeError,"Cached image changed"):
                d.restore_one(row,root,root,"cpu",restore,{})

    def test_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); images=root/"images"; images.mkdir()
            rows=[item(create_image(images,f"{i}.jpg")) for i in range(3)]
            manifest=root/"development_manifest.json"
            manifest.write_text(json.dumps({"dataset":"DAWN v3 Rain","split":"development","classes":list(d.CLASSES),"images_root":str(images),"items":rows}))
            calls=[]
            def restore(path,**kwargs):
                calls.append(path.name)
                with Image.open(path) as im:return result_for(im.convert("RGB"))
            class Detector:
                model=True
                def warmup(self,iterations):pass
                def detect(self,source,threshold):
                    return {"image_size":[100,80],"inference_ms":1.0,"peak_gpu_allocated_mib":None,
                            "detections":[{"class_name":"car","bbox":[10,10,50,60],"confidence":.9}]},None
            modules={n:ModuleType(n) for n in ("torch","vision","vision.pipeline","vision.pipeline.adaptive_vision")}
            pipeline=modules["vision.pipeline.adaptive_vision"]
            pipeline.run_pipeline=restore;pipeline.make_detector=lambda *args:Detector();pipeline.clear_memory=lambda *args:None
            import os
            cwd=os.getcwd()
            try:
                os.chdir(root)
                with patch.dict(sys.modules,modules),patch.object(sys,"argv",["d3","--manifest",str(manifest),"--device","cpu","--limit","2"]):d.main()
                run=next((root/"outputs/detection_d3_dawn").iterdir())
                self.assertEqual(len(calls),2)
                with patch.dict(sys.modules,modules),patch.object(sys,"argv",["d3","--manifest",str(manifest),"--device","cpu","--limit","0","--run-dir",str(run)]):d.main()
                self.assertEqual(len(calls),3)
                report=json.loads((run/"summary_3.json").read_text())
                self.assertEqual(report["overall"]["delta_map50_retained"],0)
                self.assertEqual(len((run/"predictions_3.jsonl").read_text().splitlines()),6)
                self.assertFalse(report["holdout_used"])
            finally:os.chdir(cwd)


if __name__=="__main__":unittest.main()

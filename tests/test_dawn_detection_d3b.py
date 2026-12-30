import io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from phase2_checks import dawn_detection_d3b as d
from phase2_checks.dawn_detection_d2 import CLASSES

BOX={"class_name":"car","bbox":[1,1,5,5],"ignore":False}
DET={"class_name":"car","bbox":[1,1,5,5],"confidence":.9}


class TestD3B(unittest.TestCase):
    def fixture(self,root):
        imgs=root/"images";imgs.mkdir();run=root/"d3";run.mkdir();(run/"restored").mkdir()
        rows=[];records=[];preds={"raw":{},"restored":{}}
        for i,route in enumerate(("bypass","prenet")):
            name=f"{i}.jpg";a=imgs/name;b=d.restored_path(run,name)
            Image.new("RGB",(8,8),(0,0,0)).save(a)
            Image.new("RGB",(8,8),(0,0,0) if i==0 else (200,200,200)).save(b)
            sha=d.file_digest(a)
            rows.append({"name":name,"width":8,"height":8,"image_sha256":sha,"boxes":[BOX]})
            records.append({"name":name,"selected_model":route,"predicted_severity":"No Rain" if i==0 else "Light","source_sha256":sha,"restored_sha256":d.file_digest(b)})
            for condition in preds:preds[condition][name]=[DET]
        m=root/"manifest.json";d.write_json(m,{"dataset":"DAWN v3 Rain","split":"development","classes":list(CLASSES),"images_root":str(imgs),"items":rows});
        d.write_json(run/"plan.json",{"manifest_sha256":d.file_digest(m),"plan":[i["name"] for i in rows],"excluded_exif":[],"device":"cpu","policy":"original","detector":"high","pipeline_fingerprints":{}})
        d.write_json(run/"restoration_reports_2.json",records)
        summary={"status":"completed","images":2,"split":"development","holdout_used":False,"overall":{c:d.score(rows,preds[c]) for c in preds}}
        d.write_json(run/"summary_2.json",summary)
        with (run/"predictions_2.jsonl").open("w") as f:
            for r in records:
                for c in preds:f.write(json.dumps({"name":r["name"],"condition":c,"route":r["selected_model"],"detections":preds[c][r["name"]]})+"\n")
        return m,run,rows

    def test_blend_endpoints_and_middle(self):
        a=Image.new("RGB",(2,2),(0,0,0));b=Image.new("RGB",(2,2),(200,100,40))
        self.assertEqual(d.blend(a,b,0.).tobytes(),a.tobytes());self.assertEqual(d.blend(a,b,1.).tobytes(),b.tobytes())
        self.assertEqual(d.blend(a,b,.5).getpixel((0,0)),(100,50,20))

    def test_invalid_blend(self):
        with self.assertRaises(ValueError):d.blend(Image.new("RGB",(2,2)),Image.new("RGB",(3,3)),.5)
        with self.assertRaises(ValueError):d.blend(Image.new("RGB",(2,2)),Image.new("RGB",(2,2)),.4)

    def test_prepare_sweep_and_score(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,"pipeline_fingerprints",return_value={}):
            m,run,rows=self.fixture(Path(tmp));items,root,records,old,summary=d.prepare_inputs(m,run,"cpu")
            calls=[]
            class Detector:
                def detect(self,im,threshold):
                    calls.append(im.getpixel((0,0))[0]);return {"image_size":[8,8],"detections":[DET],"inference_ms":1.0,"peak_gpu_allocated_mib":None},None
            stream=io.StringIO();pred,times,peaks=d.sweep(items,root,run,records,old,Detector(),stream)
            report=d.summarize(items,records,pred,times,peaks,summary)
            self.assertEqual(sorted(calls),[0,50,100,150,200]);self.assertEqual(len(stream.getvalue().splitlines()),10)
            self.assertEqual(report["active_images"],1);self.assertEqual(report["bypass_reused"],1);self.assertEqual(report["new_inferences"],5)
            self.assertEqual(report["best_development_alpha"],1.);self.assertEqual(report["best_delta_map_vs_raw"],0)
    def test_changed_cache_fails(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,"pipeline_fingerprints",return_value={}):
            m,run,_=self.fixture(Path(tmp));d.restored_path(run,"1.jpg").write_bytes(b"tampered")
            with self.assertRaisesRegex(RuntimeError,"cache mismatch"):d.prepare_inputs(m,run,"cpu")
    def test_holdout_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            m,run,_=self.fixture(Path(tmp));v=d.read_json(m);v["split"]="holdout";d.write_json(m,v)
            with self.assertRaises(ValueError):d.prepare_inputs(m,run,"cpu")
    def test_mismatched_fingerprints_fail(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(d,"pipeline_fingerprints",return_value={"changed":"hash"}):
            m,run,_=self.fixture(Path(tmp))
            with self.assertRaisesRegex(RuntimeError,"source or known checkpoint changed"):d.prepare_inputs(m,run,"cpu")


if __name__=="__main__":unittest.main()

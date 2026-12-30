"""D3B: development-only restoration-strength sweep for detector input."""
import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageChops
from phase2_checks.dawn_detection_d2 import CLASSES, counts, score, validate_development, file_digest
from phase2_checks.dawn_detection_d3 import make_plan,pipeline_fingerprints,write_json,MAP
from phase2_checks.bdd_detection_d2 import clip_box

STRENGTHS=(0.0,0.25,0.5,0.75,1.0)


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def prepare_inputs(manifest_path, d3, device):
    items,root=validate_development(read_json(manifest_path))
    ordered,excluded=make_plan(items,root)
    plan=read_json(d3/"plan.json")
    if (plan["manifest_sha256"]!=file_digest(manifest_path) or plan["plan"]!=[i["name"] for i in ordered] or
        plan["excluded_exif"]!=excluded or plan["device"]!=device or plan["policy"]!="original" or plan["detector"]!="high"):
        raise RuntimeError("D3 plan/manifest/device mismatch")
    if plan["pipeline_fingerprints"]!=pipeline_fingerprints():
        raise RuntimeError("D3 source or known checkpoint changed: do not mix experiments")
    n=len(ordered)
    summary=read_json(d3/f"summary_{n}.json")
    if summary["status"]!="completed" or summary["images"]!=n or summary["split"]!="development" or summary["holdout_used"]:
        raise RuntimeError("A complete development D3 run is required")
    reports=read_json(d3/f"restoration_reports_{n}.json")
    records={r["name"]:r for r in reports}
    names={i["name"] for i in ordered}
    if len(reports)!=n or set(records)!=names:
        raise RuntimeError("D3 restoration records incomplete")
    predictions={"raw":{},"restored":{}}
    for line in (d3/f"predictions_{n}.jsonl").read_text(encoding="utf-8").splitlines():
        row=json.loads(line); name=row["name"]; condition=row["condition"]
        if condition not in predictions or name not in records or name in predictions[condition] or row["route"]!=records[name]["selected_model"]:
            raise RuntimeError("Invalid D3 prediction record")
        predictions[condition][name]=row["detections"]
    if any(set(p)!=names for p in predictions.values()):
        raise RuntimeError("Missing D3 paired predictions")
    for i in ordered:
        name=i["name"];r=records[name]; path=restored_path(d3,name)
        if r["selected_model"]!=MAP.get(r["predicted_severity"]) or r["source_sha256"]!=i["image_sha256"] or r["restored_sha256"]!=file_digest(path):
            raise RuntimeError(f"Source/restoration cache mismatch for {name}")
        if r["selected_model"]=="bypass":
            if predictions["raw"][name]!=predictions["restored"][name]:
                raise RuntimeError(f"Bypass predictions differ: {name}")
            original,restored=load_pair(root/name,path,i)
            if ImageChops.difference(original,restored).getbbox():
                raise RuntimeError(f"Bypass pixels differ: {name}")
    for condition in predictions:
        actual=score(ordered,predictions[condition]); expected=summary["overall"][condition]
        if abs(actual["map50_retained"]-expected["map50_retained"])>1e-10 or actual["threshold_sweep"]["0.5"]!=expected["threshold_sweep"]["0.5"]:
            # Integer TP/FP/FN checks also work across Python implementations; exact arithmetic for PRF expected.
            raise RuntimeError("D3 prediction score mismatch")
    return ordered,root,records,predictions,summary


def restored_path(d3,name):
    return d3/"restored"/(Path(name).stem+".png")


def load_pair(original,restored,item):
    with Image.open(original) as a,Image.open(restored) as b:
        # D3 already excluded nontrivial EXIF; keep native coordinates and clear metadata.
        if a.getexif().get(274,1)!=1 or b.getexif().get(274,1)!=1 or list(a.size)!=[item["width"],item["height"]] or a.size!=b.size:
            raise RuntimeError("Image orientation or size changed")
        a=a.convert("RGB");b=b.convert("RGB")
        return Image.frombytes("RGB",a.size,a.tobytes()),Image.frombytes("RGB",b.size,b.tobytes())


def blend(a,b,alpha):
    if alpha not in STRENGTHS or a.mode!="RGB" or b.mode!="RGB" or a.size!=b.size:
        raise ValueError("Invalid blend strength or RGB geometry")
    return Image.blend(a,b,alpha)


def detect(detector,im,item):
    result,annotated=detector.detect(im,threshold=.01)
    del annotated
    if list(result["image_size"])!=[item["width"],item["height"]]:
        raise RuntimeError("Detector geometry mismatch")
    detections=[{"class_name":x["class_name"],"confidence":float(x["confidence"]),
        "bbox":clip_box(x["bbox"],item["width"],item["height"])} for x in result["detections"] if x["class_name"] in CLASSES]
    return detections,float(result["inference_ms"]),result["peak_gpu_allocated_mib"]


def sweep(items,root,d3,records,d3_predictions,detector,stream):
    pred={alpha:{} for alpha in STRENGTHS};times={alpha:[] for alpha in STRENGTHS};peaks=[]
    active=0
    for idx,item in enumerate(items,1):
        name=item["name"]; route=records[name]["selected_model"]
        if route=="bypass":
            for alpha in STRENGTHS:
                ds=d3_predictions["raw"][name];pred[alpha][name]=ds
                stream.write(json.dumps({"name":name,"route":route,"alpha":alpha,"source":"verified_identical_d3_bypass","detections":ds,"inference_ms":None},allow_nan=False)+"\n")
            continue
        active+=1
        a,b=load_pair(root/name,restored_path(d3,name),item)
        # Rotate order to reduce systematic first/last timing effects.
        offset=idx%len(STRENGTHS);order=STRENGTHS[offset:]+STRENGTHS[:offset]
        for alpha in order:
            ds,ms,peak=detect(detector,blend(a,b,alpha),item);pred[alpha][name]=ds;times[alpha].append(ms)
            if peak is not None:peaks.append(peak)
            stream.write(json.dumps({"name":name,"route":route,"alpha":alpha,"source":"new_inference","detections":ds,"inference_ms":ms},allow_nan=False)+"\n")
        stream.flush();print(f"Active pair {active} | {name} | {route} | five strengths complete",flush=True)
    return pred,times,peaks


def summarize(items,records,pred,times,peaks,d3_summary):
    active=[i for i in items if records[i["name"]]["selected_model"]!="bypass"]
    results=[]
    for alpha in STRENGTHS:
        overall=score(items,pred[alpha]); by_route={}
        for route in MAP.values():
            group=[i for i in items if records[i["name"]]["selected_model"]==route]
            if group and counts(group):by_route[route]=score(group,pred[alpha])
        results.append({"alpha":alpha,"overall":overall,"active_only":score(active,pred[alpha]) if active else None,
                        "by_route":by_route,"mean_new_inference_ms":statistics.mean(times[alpha]) if times[alpha] else None})
    raw=results[0]["overall"];restored=results[-1]["overall"]
    # Development ranking only. Do not choose a route-specific strength from tiny subgroups.
    best=max(results,key=lambda x:(x["overall"]["map50_retained"],x["overall"]["threshold_sweep"]["0.5"]["f1"],x["alpha"]))
    control={"raw_map_delta_vs_d3":raw["map50_retained"]-d3_summary["overall"]["raw"]["map50_retained"],
             "restored_map_delta_vs_d3":restored["map50_retained"]-d3_summary["overall"]["restored"]["map50_retained"]}
    return {"status":"completed","dataset":"DAWN v3 Rain","split":"development","images":len(items),"active_images":len(active),
        "bypass_reused":len(items)-len(active),"new_inferences":sum(len(v) for v in times.values()),"boxes":counts(items),
        "results":results,"best_development_alpha":best["alpha"],"best_delta_map_vs_raw":best["overall"]["map50_retained"]-raw["map50_retained"],
        "best_delta_map_vs_full_restored":best["overall"]["map50_retained"]-restored["map50_retained"],"control_parity":control,
        "peak_detection_gpu_allocated_mib":max(peaks) if peaks else None,"policy":"original","detector":"high",
        "fixed_operating_threshold":.5,"retention_threshold":.01,"training_performed":False,"holdout_used":False,
        "deployment_changed":False,"restored_display_changed":False,"limitations":["Development tuning only; not independent test", "Strength shared by all routes; no route-specific tuning", "Retained target-class mAP50, not official COCO AP", "Bypass predictions reused from D3; unchanged pixels verified", "No clean references or severity ground truth on DAWN"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--d3-run",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda");args=p.parse_args()
    items,root,records,old,summary=prepare_inputs(args.manifest,args.d3_run,args.device)
    import torch
    from vision.pipeline.adaptive_vision import make_detector,clear_memory
    if args.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    out=Path("outputs/detection_d3b_dawn")/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    print("Output:",out,flush=True)
    write_json(out/"plan.json",{"manifest_sha256":file_digest(args.manifest),"d3_summary_sha256":file_digest(args.d3_run/f"summary_{len(items)}.json"),"d3_predictions_sha256":file_digest(args.d3_run/f"predictions_{len(items)}.jsonl"),"d3_run":str(args.d3_run.resolve()),"strengths":list(STRENGTHS),"device":args.device})
    detector=make_detector("high",args.device)
    try:
        detector.warmup(iterations=2)
        with (out/"predictions.jsonl").open("w",encoding="utf-8") as stream:
            pred,times,peaks=sweep(items,root,args.d3_run,records,old,detector,stream)
    finally:
        detector.model=None;del detector;clear_memory(args.device)
    report=summarize(items,records,pred,times,peaks,summary);write_json(out/"summary.json",report)
    for r in report["results"]:
        print(f"Alpha {r['alpha']:.2f} | mAP50={r['overall']['map50_retained']:.6f} | F1@.5={r['overall']['threshold_sweep']['0.5']['f1']:.6f}",flush=True)
    print("Status: completed | Output:",out,flush=True)


if __name__=="__main__":main()

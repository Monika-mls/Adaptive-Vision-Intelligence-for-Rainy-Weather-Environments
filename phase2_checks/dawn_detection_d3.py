"""D3: paired raw vs production-adaptive restoration on DAWN development only."""
import argparse
import csv
import gc
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageChops
from phase2_checks.dawn_detection_d2 import CLASSES, counts, score, validate_development, file_digest
from phase2_checks.bdd_detection_d2 import clip_box

POLICY = "original"
VARIANT = "high"
MAP = {"No Rain":"bypass", "Light":"prenet", "Medium":"swal", "Heavy":"restormer"}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def make_plan(items, root):
    eligible, excluded = [], []
    for item in items:
        with Image.open(root/item["name"]) as im:
            orientation = im.getexif().get(274,1)
            if list(im.size) != [item["width"],item["height"]]:
                raise RuntimeError(f"Source dimensions changed: {item['name']}")
        # The production image loader transposes EXIF. DAWN boxes use native pixels.
        # Exclude uncertain geometry (including mirror cases) before seeing results.
        if orientation != 1:
            excluded.append({"name":item["name"],"orientation":orientation})
        else:
            eligible.append(item)
    if not eligible:
        raise ValueError("No geometry-safe development images")
    ordered = []
    seen = set()
    # Guarantee available class coverage in small prefix using source labels only.
    for c in CLASSES:
        candidate = next((i for i in eligible if any(b["class_name"]==c and not b["ignore"] for b in i["boxes"])),None)
        if candidate and candidate["name"] not in seen:
            ordered.append(candidate); seen.add(candidate["name"])
    for item in eligible:
        if item["name"] not in seen:
            ordered.append(item); seen.add(item["name"])
    return ordered, excluded


def pipeline_fingerprints():
    root = Path(__file__).resolve().parents[1]
    paths = ["vision/pipeline/adaptive_vision.py", "vision/severity_phase2/inference.py",
        "vision/severity_phase2/cache_finetuned_features.py", "vision/deraining/phase2_policy.py",
        "vision/deraining/restormer_production.py", "vision/deraining/phase2_adapters.py",
        "vision/deraining/swal_adapter.py", "vision/detection/faster_rcnn_adapter.py",
        "vision/detection/ssdlite_adapter.py", "checkpoints/severity_phase2/finetune_run_01/best.pt",
        "outputs/restormer/phase2_extended/20261213_232439_873560/best.pt",
        "phase2_checks/dawn_detection_d2.py", "phase2_checks/bdd_detection_d2.py",
        "phase2_checks/dawn_detection_d3.py"]
    return {name:file_digest(root/name) for name in paths if (root/name).is_file()}


def check_pipeline_result(result, item):
    report=result["report"]; images=result["images"]
    if report["status"]!="completed" or report["policy"]!=POLICY or report["training_performed"]:
        raise RuntimeError("Expected completed original-policy inference only")
    decision=report["severity"]["decision"]
    if MAP.get(decision["predicted_severity"]) != decision["selected_model"]:
        raise RuntimeError("Original severity-to-model mapping changed")
    for key in ("original","restored"):
        im=images[key]
        if im.mode!="RGB" or list(im.size)!=[item["width"],item["height"]]:
            raise RuntimeError(f"Native RGB geometry changed: {item['name']}")
    if decision["selected_model"]=="bypass" and ImageChops.difference(images["original"],images["restored"]).getbbox():
        raise RuntimeError("Bypass modified pixels")
    if report["restoration"].get("resizing_performed"):
        raise RuntimeError("Restoration resized image")
    return decision


def checkpoint_provenance(report, memo):
    value=report["restoration"].get("checkpoint")
    if not isinstance(value,str) or not Path(value).is_file():
        return None
    p=Path(value).resolve()
    key=str(p)
    if key not in memo:
        memo[key]=file_digest(p)
    return {"path":key,"sha256":memo[key]}


def restore_one(item, root, directory, device, run_pipeline, memo):
    stem=Path(item["name"]).stem
    dest=directory/"restored"/(stem+".png")
    record_path=directory/"records"/(stem+".json")
    if dest.is_file() and record_path.is_file():
        record=json.loads(record_path.read_text(encoding="utf-8"))
        if record["source_sha256"]!=item["image_sha256"] or record["restored_sha256"]!=file_digest(dest):
            raise RuntimeError(f"Cached image changed, start a new run: {item['name']}")
        ck=record.get("restoration_checkpoint")
        if ck:
            if ck["path"] not in memo:
                memo[ck["path"]]=file_digest(Path(ck["path"]))
            if memo[ck["path"]]!=ck["sha256"]:
                raise RuntimeError("Restoration checkpoint changed; start a new run")
        return record, dest, True
    # Incomplete previous write is safely regenerated. Never touch the source.
    result=run_pipeline(root/item["name"],device=device,policy=POLICY,detection=False)
    decision=check_pipeline_result(result,item)
    restored=result["images"]["restored"]
    # Save lossless RGB, remove metadata to avoid a second EXIF transform.
    rgb=Image.frombytes("RGB",restored.size,restored.tobytes())
    temporary=dest.with_suffix(".tmp.png");rgb.save(temporary);temporary.replace(dest)
    record={"name":item["name"],"source_sha256":item["image_sha256"],
            "restored_sha256":file_digest(dest),"predicted_severity":decision["predicted_severity"],
            "selected_model":decision["selected_model"],"confidence":decision["confidence"],
            "report":result["report"],"restoration_checkpoint":checkpoint_provenance(result["report"],memo)}
    write_json(record_path,record)
    return record,dest,False


def detect_one(detector, source, item):
    result, annotated=detector.detect(str(source),threshold=.01)
    del annotated
    if list(result["image_size"])!=[item["width"],item["height"]]:
        raise RuntimeError("Detection size mismatch")
    detections=[{"class_name":d["class_name"], "confidence":float(d["confidence"]),
                 "bbox":clip_box(d["bbox"],item["width"],item["height"])}
                for d in result["detections"] if d["class_name"] in CLASSES]
    return detections,float(result["inference_ms"]),result["peak_gpu_allocated_mib"]


def summarize(items, raw, restored):
    before=score(items,raw); after=score(items,restored)
    a=before["threshold_sweep"]["0.5"]; b=after["threshold_sweep"]["0.5"]
    return {"raw":before,"restored":after,"delta_map50_retained":after["map50_retained"]-before["map50_retained"],
            "delta_at_0.5":{k:b[k]-a[k] for k in ("tp","fp","fn","precision","recall","f1")}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--limit",type=int,default=24,help="Prefix of fixed class-coverage plan; 0 = all eligible")
    p.add_argument("--run-dir",type=Path,help="Resume the same run directory; may increase limit")
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text(encoding="utf-8"))
    items,root=validate_development(manifest)
    ordered,excluded=make_plan(items,root)
    limit=len(ordered) if a.limit==0 else a.limit
    if not 1<=limit<=len(ordered):p.error(f"Limit must be 1..{len(ordered)} or 0")
    selected=ordered[:limit]
    identity={"dataset":manifest["dataset"],"manifest_sha256":file_digest(a.manifest),
              "plan":[i["name"] for i in ordered],"excluded_exif":excluded,"device":a.device,
              "policy":POLICY,"detector":VARIANT,"pipeline_fingerprints":pipeline_fingerprints()}
    out=a.run_dir.resolve() if a.run_dir else (Path("outputs/detection_d3_dawn")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if a.run_dir:
        if json.loads((out/"plan.json").read_text(encoding="utf-8"))!=identity:
            raise RuntimeError("Resume plan/source/code/device mismatch; start a new run")
    else:
        out.mkdir(parents=True,exist_ok=False); write_json(out/"plan.json",identity)
    (out/"restored").mkdir(exist_ok=True);(out/"records").mkdir(exist_ok=True)
    print("Output:",out,flush=True); print("Selected",limit,"of",len(ordered),"| excluded EXIF:",excluded,"| boxes:",counts(selected),flush=True)
    import torch
    from vision.pipeline.adaptive_vision import run_pipeline, make_detector, clear_memory
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    records={}; paths={}; memo={}
    for i,item in enumerate(selected,1):
        record,path,cached=restore_one(item,root,out,a.device,run_pipeline,memo)
        records[item["name"]]=record; paths[item["name"]]=path
        print(f"Restore {i}/{limit} | {item['name']} | {record['predicted_severity']} -> {record['selected_model']} | cached={cached}",flush=True)
    # A separate detector-only phase protects 2GB VRAM; no restorer is resident.
    clear_memory(a.device)
    detector=make_detector(VARIANT,a.device)
    raw={}; restored={}; times={"raw":[],"restored":[]}; peaks=[]; per_image=[]
    pred_file=out/f"predictions_{limit}.jsonl"; temp=pred_file.with_suffix(".tmp")
    try:
        detector.warmup(iterations=2)
        with temp.open("w",encoding="utf-8") as stream:
            for i,item in enumerate(selected,1):
                name=item["name"];r=records[name]
                # Alternate order to reduce systematic first/second timing bias.
                sources=[("raw",root/name),("restored",paths[name])]
                if i%2==0:sources.reverse()
                for condition,path in sources:
                    det,elapsed,peak=detect_one(detector,path,item)
                    (raw if condition=="raw" else restored)[name]=det
                    times[condition].append(elapsed)
                    if peak is not None:peaks.append(peak)
                    stream.write(json.dumps({"name":name,"condition":condition,"route":r["selected_model"],
                        "predicted_severity":r["predicted_severity"],"inference_ms":elapsed,"detections":det},allow_nan=False)+"\n")
                detail=summarize([item],raw,restored)["delta_at_0.5"] if counts([item]) else None
                per_image.append({"name":name,"predicted_severity":r["predicted_severity"],"route":r["selected_model"],
                    "confidence":r["confidence"],"restoration_seconds":r["report"]["restoration"].get("inference_seconds"),
                    **({"delta_"+k:v for k,v in detail.items()} if detail else {})})
                print(f"Detect pair {i}/{limit} | {name}",flush=True)
        temp.replace(pred_file)
    finally:
        detector.model=None;del detector;gc.collect();clear_memory(a.device)
    overall=summarize(selected,raw,restored)
    routes={}
    for route in MAP.values():
        group=[item for item in selected if records[item["name"]]["selected_model"]==route]
        if group and counts(group):routes[route]={"images":len(group),"boxes":counts(group),**summarize(group,raw,restored)}
    report={"status":"completed","dataset":manifest["dataset"],"split":"development","images":limit,
        "eligible_images":len(ordered),"selection":"source-label-coverage prefix; pilot is class-enriched, not representative",
        "excluded_exif":excluded,"boxes":counts(selected),"routes":dict(Counter(r["selected_model"] for r in records.values())),
        "predicted_severity_counts":dict(Counter(r["predicted_severity"] for r in records.values())),
        "policy":POLICY,"detector":VARIANT,"fixed_operating_threshold":.5,"retention_threshold":.01,
        "mean_detection_inference_ms":{k:statistics.mean(v) for k,v in times.items()},
        "peak_detection_gpu_allocated_mib":max(peaks) if peaks else None,"overall":overall,"by_route":routes,
        "training_performed":False,"holdout_used":False,"severity_ground_truth_available":False,
        "reference_metrics_available":False,"deployment_changed":False,
        "limitations":["DAWN rain only; no severity labels or clean references", "Retained mAP50, not official COCO AP", "Small, imbalanced pilot; no independent test claim", "Route groups are observational, not head-to-head specialist comparison"]}
    write_json(out/f"summary_{limit}.json",report)
    fields=sorted(set().union(*(r.keys() for r in per_image)))
    with (out/f"per_image_{limit}.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(per_image)
    write_json(out/f"restoration_reports_{limit}.json",list(records.values()))
    print("Status: completed | Output:",out,flush=True)
    print("Raw mAP50:",overall["raw"]["map50_retained"],"Restored mAP50:",overall["restored"]["map50_retained"],flush=True)


if __name__=="__main__":main()

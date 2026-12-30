"""D2: deterministic BDD100K development subset and label-based detector evaluation."""
import argparse
import csv
import gc
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

VARIANTS = ("high", "320", "ssdlite")
# Traffic sign != COCO stop sign; exclude it. Rider/person mapping is explicit.
MAP = {"pedestrian":"person", "person":"person", "rider":"person",
       "car":"car", "truck":"truck", "bus":"bus", "train":"train",
       "bicycle":"bicycle", "bike":"bicycle", "motorcycle":"motorcycle",
       "motor":"motorcycle", "traffic light":"traffic light"}
CLASSES=tuple(sorted(set(MAP.values())))
THRESHOLDS=(.15,.25,.35,.5,.65,.75)


def frames(path):
    blob=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(blob,dict):
        blob=blob.get("frames")
    if not isinstance(blob,list) or not blob:
        raise ValueError("Expected BDD/Scalabel list or frames object")
    if len({r["name"] for r in blob}) != len(blob):
        raise ValueError("Duplicate image names in label file")
    return blob


def weather_of(r):
    return str((r.get("attributes") or {}).get("weather","")).strip().lower()


def choose(rows, rainy, clear, seed, legacy=None):
    pool=defaultdict(list)
    occurrences=Counter()
    for r in rows:
        name=r["name"]
        w=weather_of(r)
        if legacy and w not in ("rainy","clear","snowy","foggy","overcast","partly cloudy"):
            w=legacy.get(name,"")
        occurrences[w or "missing"]+=1
        if w in ("rainy","clear"):
            # Every selected image must have a detection annotation list.
            if not isinstance(r.get("labels"),list):
                raise ValueError(f"Labels absent for {name}")
            pool[w].append(r)
    rng=random.Random(seed)
    selected=[]
    for w,k in (("rainy",rainy),("clear",clear)):
        if k<1 or len(pool[w])<k:
            raise ValueError(f"Requested {k} {w} frames but only {len(pool[w])} available. Weather counts: {dict(occurrences)}. Supply matching legacy weather labels if attributes are absent.")
        for r in rng.sample(sorted(pool[w],key=lambda r:r["name"]),k):
            selected.append((w,r))
    return selected, dict(occurrences)


def box_coords(raw):
    if isinstance(raw,dict):
        raw=[raw[k] for k in ("x1","y1","x2","y2")]
    if len(raw)!=4:
        raise ValueError("Expected xyxy bounding box")
    v=[float(x) for x in raw]
    if not all(math.isfinite(x) for x in v):
        raise ValueError("Nonfinite bounding box")
    return v


def clip_box(raw,w,h):
    x1,y1,x2,y2=box_coords(raw)
    v=[max(0,min(x1,w)),max(0,min(y1,h)),max(0,min(x2,w)),max(0,min(y2,h))]
    if v[2]<=v[0] or v[3]<=v[1]:
        raise ValueError(f"Degenerate box {v}")
    return v


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def area(a):
    return max(0,a[2]-a[0])*max(0,a[3]-a[1])


def iou(a,b):
    i=intersection(a,b); u=area(a)+area(b)-i
    return i/u if u else 0.


def truthy(x):
    return x is True or str(x).lower() in ("true","1","yes")


def prepare(a):
    from PIL import Image
    if a.labels.resolve().name != "det_train.json":
        raise ValueError("For this development experiment, use official det_train.json and train images. Keep val untouched.")
    rows=frames(a.labels)
    legacy={r["name"]:weather_of(r) for r in frames(a.weather_labels)} if a.weather_labels else None
    selected,weather_counts=choose(rows,a.rainy,a.clear,a.seed,legacy)
    root=a.images.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    items=[]; counts=Counter()
    for weather,row in selected:
        name=row["name"]
        if Path(name).name!=name or "\\" in name:
            raise ValueError("Unexpected image name")
        path=root/name
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as im:
            w,h=im.size
        target=[]
        for label in row["labels"]:
            cls=MAP.get(str(label.get("category","")).lower())
            if not cls:
                counts["excluded_category:"+str(label.get("category",""))]+=1
                continue
            if "box2d" not in label:
                raise ValueError(f"Missing supported-class bbox in {name}")
            attrs=label.get("attributes") or {}
            ignored=any(truthy(label.get(k)) or truthy(attrs.get(k)) for k in ("crowd","iscrowd","ignore"))
            box=clip_box(label["box2d"],w,h)
            target.append({"class_name":cls,"bbox":box,"ignore":ignored})
            counts[("ignored:" if ignored else weather+":")+cls]+=1
        items.append({"name":name,"weather":weather,"width":w,"height":h,"boxes":target})
    if not any(not b["ignore"] for x in items for b in x["boxes"]):
        raise RuntimeError("No usable ground truth")
    out=Path("outputs/detection_d2")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    manifest={"dataset":"BDD100K Detection 2020","split":"train-development",
              "label_file_sha256":hashlib.sha256(a.labels.read_bytes()).hexdigest(),
              "weather_labels_sha256":hashlib.sha256(a.weather_labels.read_bytes()).hexdigest() if a.weather_labels else None,
              "images_root":str(root),"seed":a.seed,"classes":list(CLASSES),
              "weather_distribution_source":weather_counts,"ground_truth_counts":dict(counts),
              "items":items}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in manifest.items() if k!="items"},indent=2))
    print("Selected:",len(items),"images | Output:",out)
    print("Status: prepared; no training or validation-split access")


def ranked_matches(items, predictions, cls, match_iou=.5):
    """Score retained boxes against same-class GT, one-to-one; crowd/ignore absorbs overlap."""
    gt={x["name"]:[b for b in x["boxes"] if b["class_name"]==cls] for x in items}
    n=sum(not b["ignore"] for boxes in gt.values() for b in boxes)
    ranked=[]
    for name in gt:
        for d in predictions[name]:
            if d["class_name"]==cls:
                ranked.append((float(d["confidence"]),name,d["bbox"]))
    ranked.sort(key=lambda x:-x[0])
    used={name:set() for name in gt}
    results=[]
    for score,name,box in ranked:
        candidates=[(iou(box,b["bbox"]),j) for j,b in enumerate(gt[name])
                    if not b["ignore"] and j not in used[name]]
        quality,j=max(candidates,default=(0.,-1))
        if j>=0 and quality>=match_iou:
            used[name].add(j); results.append((score,1,0))
            continue
        # COCO-like crowd handling: intersection / detection area for ignored regions.
        if any(b["ignore"] and area(box)>0 and
               intersection(box,b["bbox"])/area(box)>=match_iou for b in gt[name]):
            continue
        results.append((score,0,1))
    return n,results


def ap101(n,matches):
    """101-point interpolated AP, across retained predictions only."""
    if not n:
        return None
    tp=fp=0
    curve=[]
    for _,t,f in matches:
        tp+=t; fp+=f
        curve.append((tp/n,tp/(tp+fp)))
    return sum(max((p for r,p in curve if r>=k/100),default=0.) for k in range(101))/101


def prf(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0.
    r=tp/(tp+fn) if tp+fn else 0.
    return {"tp":tp,"fp":fp,"fn":fn,"precision":p,"recall":r,
            "f1":2*p*r/(p+r) if p+r else 0.}


def score(items,predictions):
    curves={c:ranked_matches(items,predictions,c) for c in CLASSES}
    classes={}
    for c,(n,curve) in curves.items():
        classes[c]={"gt":n,"ap50_retained":ap101(n,curve)}
    valid=[x["ap50_retained"] for x in classes.values() if x["ap50_retained"] is not None]
    sweep={}
    for threshold in THRESHOLDS:
        tp=fp=n=0
        for k,curve in curves.values():
            tp+=sum(t for s,t,f in curve if s>=threshold)
            fp+=sum(f for s,t,f in curve if s>=threshold)
            n+=k
        sweep[str(threshold)]=prf(tp,fp,n-tp)
    return {"images":len(items),"map50_retained":statistics.mean(valid) if valid else None,
            "classes_with_gt":len(valid),"per_class":classes,"threshold_sweep":sweep}


def benchmark(a):
    import torch
    from PIL import Image
    from vision.detection.faster_rcnn_adapter import FasterRCNNDetector
    from vision.detection.ssdlite_adapter import SSDLiteDetector
    manifest=json.loads(a.manifest.read_text(encoding="utf-8"))
    if manifest["split"]!="train-development" or manifest["classes"]!=list(CLASSES):
        raise RuntimeError("Unexpected manifest split/classes")
    items=manifest["items"]
    if not items or len({x["name"] for x in items})!=len(items):
        raise RuntimeError("Invalid manifest items")
    root=Path(manifest["images_root"])
    out=a.manifest.parent/("benchmark_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    if a.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    details=[]
    with (out/"predictions.jsonl").open("w",encoding="utf-8") as stream:
        for variant in a.variants:
            detector=(SSDLiteDetector(device=a.device) if variant=="ssdlite"
                      else FasterRCNNDetector(device=a.device,variant=variant))
            predictions={}; times=[]; memory=[]
            try:
                detector.warmup(iterations=2)
                for i,item in enumerate(items,1):
                    name=item["name"]
                    if Path(name).name!=name or "\\" in name:
                        raise ValueError("Unsafe image name")
                    path=root/name
                    result,annotated=detector.detect(str(path),threshold=.01)
                    del annotated
                    if list(result["image_size"])!=[item["width"],item["height"]]:
                        raise RuntimeError("Detection geometry mismatch")
                    det=[{"class_name":d["class_name"],"confidence":float(d["confidence"]),
                          "bbox":clip_box(d["bbox"],item["width"],item["height"])}
                         for d in result["detections"] if d["class_name"] in CLASSES]
                    predictions[name]=det
                    times.append(result["inference_ms"])
                    if result["peak_gpu_allocated_mib"] is not None:
                        memory.append(result["peak_gpu_allocated_mib"])
                    stream.write(json.dumps({"variant":variant,"name":name,"weather":item["weather"],
                                             "detections":det,"inference_ms":times[-1]},allow_nan=False)+"\n")
                    stream.flush()
                    if i%10==0 or i==len(items):
                        print(f"{variant} | {i}/{len(items)}",flush=True)
                report={"variant":variant,"mean_inference_ms":statistics.mean(times),
                        "median_inference_ms":statistics.median(times),
                        "peak_gpu_allocated_mib":max(memory) if memory else None,
                        "overall":score(items,predictions),
                        "rainy":score([x for x in items if x["weather"]=="rainy"],predictions),
                        "clear":score([x for x in items if x["weather"]=="clear"],predictions)}
                details.append(report)
                print(variant,"rainy retained mAP50:",report["rainy"]["map50_retained"],flush=True)
            finally:
                del detector
                gc.collect()
                if a.device=="cuda":
                    torch.cuda.empty_cache()
    summary={"status":"completed","split":"train-development","models":details,
             "classes":list(CLASSES),"official_validation_used":False,
             "ap_protocol":"101-point interpolation at IoU=.50, retained detections with score >=.01 after native model NMS and internal filtering; not official COCO/BDD AP",
             "precision_recall_protocol":"micro pooled across mapped target classes; class-aware one-to-one IoU=.50; other classes out of scope",
             "restoration_applied":False,"deployment_changed":False}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print("Status: completed | Output:",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare")
    a.add_argument("--labels",type=Path,required=True)
    a.add_argument("--images",type=Path,required=True)
    a.add_argument("--weather-labels",type=Path)
    a.add_argument("--rainy",type=int,default=60)
    a.add_argument("--clear",type=int,default=30)
    a.add_argument("--seed",type=int,default=42)
    b=sub.add_parser("benchmark")
    b.add_argument("--manifest",type=Path,required=True)
    b.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    b.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS))
    args=p.parse_args()
    if args.command=="prepare": prepare(args)
    else:
        if len(set(args.variants))!=len(args.variants):
            p.error("Variants must be unique")
        benchmark(args)


if __name__=="__main__":
    main()

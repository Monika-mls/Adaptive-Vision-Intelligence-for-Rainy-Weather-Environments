"""D7: paired validation-only detection on the audited AAU RainSnow export."""
import argparse
import csv
import gc
import hashlib
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
from phase2_checks.audit_aau_d6b import (
    ANNOTATION_SHA, MANIFEST_SHA, KINDS, checked_bytes, filter_annotations,
    load_mask, safe_relative,
)

CLASSES = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
MAP = {"No Rain": "bypass", "Light": "prenet", "Medium": "swal", "Heavy": "restormer"}
CLEANED_SHA = "269b77baaffa4896dcc37a4256f97541fa46e8800adeb6e195103ff966079b92"
RETENTION = .01
OPERATING = .5
IOU_THRESHOLD = .5
IGNORE_FRACTION = .5


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def canonical(value):
    return "motorcycle" if value == "motorbike" else value


def box_pixels(box, width, height):
    # Pixel-center inclusion for half-open xyxy boxes, clipped to the image.
    x1, y1, x2, y2 = box
    return (max(0, min(width, math.ceil(x1 - .5))),
            max(0, min(height, math.ceil(y1 - .5))),
            max(0, min(width, math.ceil(x2 - .5))),
            max(0, min(height, math.ceil(y2 - .5))))


def classify_annotation(box, value, full, no, only):
    x1, y1, x2, y2 = box_pixels(box, full.shape[1], full.shape[0])
    f, n, o = (m[y1:y2, x1:x2] for m in (full, no, only))
    if np.any(f == value):
        return "visible_instance"
    if np.any((f == 170) & ((n == value) | (o == value))) and not np.any(full == value):
        return "mask_supported_hidden_instance"
    # Absence alone is not evidence for removing an annotated object.
    return "unresolved_retained"


def check_masks(full, no, only):
    ignore = full == 170
    require(np.array_equal(ignore, full != no), "Full/no-dontcare mismatch")
    require(np.array_equal(ignore, only != 0), "Full/only-dontcare mismatch")
    for plane, allowed in ((full, (0,170)), (no, (0,)), (only, (0,))):
        require(np.all(np.isin(np.unique(plane), allowed + tuple(range(200,256)))),
                "Unexpected mask value")
    return ignore


def prepare(root, audit):
    report = read_json(audit / "report.json")
    require(report["status"] == "audit_completed_mask_semantics_pending"
            and report["images_verified"] == 390 and report["masks_verified"] == 1170
            and report["removed_empty_annotations"] == 251
            and report["locations_disjoint"] and report["exact_duplicate_images"] == 0
            and report["near_duplicate_candidate_count"] == 0
            and report["cleaned_annotations_sha256"] == CLEANED_SHA,
            "Unexpected D6B audit report")
    source = json.loads(checked_bytes(root / "annotations.json", ANNOTATION_SHA))
    cleaned = json.loads(checked_bytes(audit / "cleaned_annotations.json", CLEANED_SHA))
    require(filter_annotations(source)[0] == cleaned, "Cleaned annotations differ from source")
    rows = list(csv.DictReader(io.StringIO(checked_bytes(root / "manifest.csv", MANIFEST_SHA).decode("utf-8-sig"))))
    manifest = {int(r["image_id"]): r for r in rows}
    with (root / "mask_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        mr = list(csv.DictReader(f))
    masks = {(int(r["image_id"]), r["kind"]): r for r in mr}
    require(len(rows) == len(manifest) == 390 and len(mr) == len(masks) == 1170,
            "Manifest size mismatch")
    require(set(masks) == {(i,k) for i in manifest for k in KINDS}, "Mask manifest IDs mismatch")
    cats = {c["id"]: canonical(c["name"]) for c in cleaned["categories"]}
    val = [i for i in cleaned["images"] if i["split"] == "validation"]
    require(len(val) == 90 and {i["location"] for i in val} == {"Ostre"}, "Validation split changed")
    by_id = defaultdict(list)
    for a in cleaned["annotations"]:
        by_id[a["image_id"]].append(a)
    items, notes = [], []
    for im in sorted(val, key=lambda i: i["id"]):
        iid = im["id"]
        r = manifest[iid]
        name = im["file_name"]
        size = (im["width"], im["height"])
        require(r["path"] == name and all(r[k] == im[k] for k in ("split","sequence","location")),
                f"Manifest mismatch: {iid}")
        rel = safe_relative(name)
        b = checked_bytes(root / "images" / rel, r["sha256"], r["bytes"])
        with Image.open(io.BytesIO(b)) as rgb:
            require(rgb.size == size and rgb.format == "PNG" and rgb.getexif().get(274,1) == 1,
                    f"Unsupported geometry: {name}")
        planes = []
        for k in KINDS:
            m = masks[iid,k]
            expected = "masks/" + k + "/" + name
            require(m["mask_path"] == expected and m["image_path"] == name, "Mask path mismatch")
            planes.append(load_mask(checked_bytes(root / safe_relative(expected), m["sha256"], m["bytes"]), size))
        full, no, only = planes
        ignore = check_masks(full, no, only)
        boxes = []
        for a in by_id[iid]:
            x,y,w,h = a["bbox"]
            box = [x,y,x+w,y+h]
            value = int(a["original_grayscale_value"])
            label = cats[a["category_id"]]
            require(label in CLASSES and 200 <= value <= 255, "Unexpected annotation class/value")
            reason = classify_annotation(box, value, full, no, only)
            hidden = reason == "mask_supported_hidden_instance"
            boxes.append({"id":a["id"],"class_name":label,"bbox":box,"ignore":hidden,"reason":reason})
            notes.append({"annotation_id":a["id"],"image_id":iid,"class_name":label,"status":reason})
        # Integral image gives O(1) ignore coverage queries with < 115 MB for all 90 frames.
        integral = np.pad(ignore.astype(np.int32), ((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
        items.append({"id":iid,"name":name,"width":size[0],"height":size[1],
                      "sequence":im["sequence"],"image_sha256":r["sha256"],"boxes":boxes,
                      "ignore_integral":integral,"ignore_pixels":int(ignore.sum())})
    require(len(notes) == 483, "Validation box count changed")
    return items, notes


def iou(a,b):
    x = max(0., min(a[2],b[2])-max(a[0],b[0]))
    y = max(0., min(a[3],b[3])-max(a[1],b[1]))
    inter = x*y
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.


def ignore_fraction(item, box):
    x1,y1,x2,y2 = box_pixels(box,item["width"],item["height"])
    if x2<=x1 or y2<=y1:
        return 0.
    q = item["ignore_integral"]
    return (int(q[y2,x2])-int(q[y1,x2])-int(q[y2,x1])+int(q[y1,x1])) / ((x2-x1)*(y2-y1))


def precision_recall(tp, fp, fn):
    p = tp/(tp+fp) if tp+fp else 0.
    r = tp/(tp+fn) if tp+fn else 0.
    return {"tp":tp,"fp":fp,"fn":fn,"precision":p,"recall":r,
            "f1":2*p*r/(p+r) if p+r else 0.}


def evaluate(items, predictions, mask_aware=True):
    ids = {i["id"]: i for i in items}
    require(set(ids) <= set(predictions), "Missing predictions")
    classes = {}
    for label in CLASSES:
        gt = {iid:[b for b in item["boxes"] if b["class_name"] == label] for iid,item in ids.items()}
        positive = sum(not (mask_aware and b["ignore"]) for boxes in gt.values() for b in boxes)
        ranked = sorted(((d["confidence"], iid, j, d["bbox"])
                         for iid in ids for j,d in enumerate(predictions[iid]) if d["class_name"] == label),
                        key=lambda v:(-v[0],v[1],v[2]))
        matched = defaultdict(set)
        marks = []
        for confidence,iid,j,box in ranked:
            overlaps = [(iou(box,b["bbox"]),b) for b in gt[iid]]
            ordinary = [(v,b) for v,b in overlaps if v>=IOU_THRESHOLD and not(mask_aware and b["ignore"])]
            unmatched = [(v,b) for v,b in ordinary if b["id"] not in matched[iid]]
            if unmatched:
                _, best = max(unmatched,key=lambda v:(v[0],-v[1]["id"]))
                matched[iid].add(best["id"])
                mark = "tp"
            elif ordinary:
                mark = "fp"  # A duplicate of a regular GT is not excused by an ignore region.
            elif mask_aware and (any(v>=IOU_THRESHOLD and b["ignore"] for v,b in overlaps)
                                 or ignore_fraction(ids[iid],box)>=IGNORE_FRACTION):
                mark = "ignored"
            else:
                mark = "fp"
            marks.append((confidence,mark))
        tp=fp=0
        recalls, precisions = [], []
        for _,mark in marks:
            if mark=="ignored": continue
            tp += int(mark=="tp")
            fp += int(mark=="fp")
            if positive:
                recalls.append(tp/positive); precisions.append(tp/(tp+fp))
        ap = None
        if positive:
            ap = sum(max((p for r,p in zip(recalls,precisions) if r+1e-12>=target/100),default=0.)
                     for target in range(101))/101
        at = Counter(mark for conf,mark in marks if conf>=OPERATING)
        classes[label] = {"support":positive,"ignored_gt":len([b for boxes in gt.values() for b in boxes if mask_aware and b["ignore"]]),
                          "ap50_retained":ap,"ignored_predictions_retained":sum(m=="ignored" for _,m in marks),
                          "ignored_predictions_at_0.5":at["ignored"],
                          **precision_recall(at["tp"],at["fp"],positive-at["tp"])}
    vals = [v["ap50_retained"] for v in classes.values() if v["ap50_retained"] is not None]
    totals = precision_recall(*(sum(v[k] for v in classes.values()) for k in ("tp","fp","fn")))
    return {"map50_retained":statistics.mean(vals) if vals else None,
            "classes_in_map":len(vals), "classes":classes,
            "at_0.5":totals, "ignored_predictions_at_0.5":sum(v["ignored_predictions_at_0.5"] for v in classes.values())}


def compare(items, raw, restored, mask_aware=True):
    a,b = (evaluate(items, p, mask_aware) for p in (raw,restored))
    delta = None if a["map50_retained"] is None else b["map50_retained"]-a["map50_retained"]
    return {"raw":a,"restored":b,"delta_map50_retained":delta,
            "delta_at_0.5":{k:b["at_0.5"][k]-v for k,v in a["at_0.5"].items()}}


def restore(item, root, out, device, run_pipeline, check_result, checkpoint_provenance, memo):
    dest = out / "restored" / f"{item['id']}.png"
    rec = out / "records" / f"{item['id']}.json"
    source = root / "images" / safe_relative(item["name"])
    if dest.is_file() and rec.is_file():
        r = read_json(rec)
        require(r["image_id"]==item["id"] and r["source_sha256"]==item["image_sha256"]
                and digest(dest)==r["restored_sha256"], "Cached restoration mismatch")
        ck = r["restoration_checkpoint"]
        if ck:
            if ck["path"] not in memo:
                memo[ck["path"]] = digest(ck["path"])
            require(memo[ck["path"]]==ck["sha256"],"Cached checkpoint changed")
        require(MAP.get(r["predicted_severity"])==r["route"], "Cached route mismatch")
        with Image.open(dest) as im:
            require(im.mode=="RGB" and im.size==(item["width"],item["height"]), "Cached geometry mismatch")
        return r,dest,True
    result = run_pipeline(source, device=device, policy="original", detection=False)
    d = check_result(result, item)
    report = result["report"]
    ck = checkpoint_provenance(report,memo)
    im = result["images"]["restored"]
    with Image.open(source) as src:
        require(not ImageChops.difference(src.convert("RGB"),result["images"]["original"]).getbbox(),
                "Production original image changed")
    tmp = dest.with_suffix(".tmp.png")
    Image.frombytes("RGB",im.size,im.tobytes()).save(tmp)
    tmp.replace(dest)
    r = {"image_id":item["id"],"name":item["name"],"source_sha256":item["image_sha256"],
         "restored_sha256":digest(dest),"predicted_severity":d["predicted_severity"],"route":d["selected_model"],
         "confidence":d["confidence"],"restoration_checkpoint":ck,"report":report}
    write_json(rec,r)
    return r,dest,False


def detect(detector, path, item):
    result, annotated = detector.detect(str(path),threshold=RETENTION)
    del annotated
    require(list(result["image_size"])==[item["width"],item["height"]], "Detection size mismatch")
    predictions = []
    for d in result["detections"]:
        label = canonical(d["class_name"])
        if label not in CLASSES: continue
        confidence = float(d["confidence"])
        raw_box = d["bbox"]
        if isinstance(raw_box, dict):
            raw_box = [raw_box[k] for k in ("x1","y1","x2","y2")]
        box = [float(v) for v in raw_box]
        require(len(box)==4 and all(math.isfinite(v) for v in box) and math.isfinite(confidence)
                and 0<=confidence<=1,"Invalid detector output")
        if confidence<RETENTION: continue
        w,h = item["width"],item["height"]
        x1,y1,x2,y2 = box
        box = [max(0.,min(w,x1)),max(0.,min(h,y1)),max(0.,min(w,x2)),max(0.,min(h,y2))]
        if box[2]>box[0] and box[3]>box[1]:
            predictions.append({"class_name":label,"confidence":confidence,"bbox":box})
    return predictions,float(result["inference_ms"]),result.get("peak_gpu_allocated_mib")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("datasets/aau_rainsnow"))
    p.add_argument("--audit",type=Path,required=True,help="D6B run directory")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--run-dir",type=Path,help="Resume a matching D7 run")
    a = p.parse_args()
    # Preflight only validation images and masks. Never open train or holdout pixels.
    root = a.root.resolve()
    items,notes = prepare(root,a.audit.resolve())
    annotation_audit = {"validation_annotations":len(notes),
                        "statuses":dict(Counter(n["status"] for n in notes)),
                        "classes":dict(Counter(n["class_name"] for n in notes)),
                        "ignore_pixels":sum(i["ignore_pixels"] for i in items),"annotations":notes}
    print("Preflight:",annotation_audit["statuses"],flush=True)
    import torch
    import torchvision
    from phase2_checks.dawn_detection_d3 import pipeline_fingerprints, check_pipeline_result, checkpoint_provenance
    from vision.pipeline.adaptive_vision import run_pipeline, make_detector, clear_memory
    require(a.device!="cuda" or torch.cuda.is_available(),"CUDA unavailable")
    identity = {"root":str(root),"audit_report_sha256":digest(a.audit/"report.json"),"cleaned_sha256":CLEANED_SHA,
                "mask_manifest_sha256":digest(root/"mask_manifest.csv"),"manifest_sha256":MANIFEST_SHA,
                "image_ids":[i["id"] for i in items],"source_code_sha256":digest(__file__),
                "audit_code_sha256":digest(Path(__file__).with_name("audit_aau_d6b.py")),
                "pipeline_fingerprints":pipeline_fingerprints(),"device":a.device,
                "torch":str(torch.__version__),"torchvision":str(torchvision.__version__),
                "policy":"original","detector":"high","retention":RETENTION,"operating":OPERATING,
                "iou":IOU_THRESHOLD,"ignore_fraction":IGNORE_FRACTION}
    out = a.run_dir.resolve() if a.run_dir else (Path("outputs/aau_detection_d7")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if a.run_dir:
        require(read_json(out/"plan.json")==identity,"Resume identity mismatch; start new run")
    else:
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/"plan.json",identity)
    for folder in ("restored","records"):
        (out/folder).mkdir(exist_ok=True)
    write_json(out/"annotation_audit.json",annotation_audit)
    print("Output:",out,flush=True)
    records,paths,memo = {},{},{}
    for j,item in enumerate(items,1):
        r,path,cached = restore(item,root,out,a.device,run_pipeline,check_pipeline_result,checkpoint_provenance,memo)
        iid = item["id"]; records[iid]=r; paths[iid]=path
        print(f"Restore {j}/90 | {item['name']} | {r['predicted_severity']} -> {r['route']} | cached={cached}",flush=True)
    write_json(out/"restoration_reports.json",list(records.values()))
    gc.collect(); clear_memory(a.device)
    detector = make_detector("high",a.device)
    raw,restored = {},{}
    times = {"raw":[],"restored":[]}
    peaks = []
    tmp = out/"predictions.jsonl.tmp"
    try:
        detector.warmup(iterations=2)
        with tmp.open("w",encoding="utf-8") as f:
            for j,item in enumerate(items,1):
                iid = item["id"]
                sources = [("raw",root/"images"/safe_relative(item["name"])),("restored",paths[iid])]
                if j%2==0: sources.reverse()
                for condition,path in sources:
                    pred,elapsed,peak = detect(detector,path,item)
                    (raw if condition=="raw" else restored)[iid] = pred
                    times[condition].append(elapsed)
                    if peak is not None: peaks.append(float(peak))
                    f.write(json.dumps({"image_id":iid,"name":item["name"],"condition":condition,
                                        "route":records[iid]["route"],"inference_ms":elapsed,
                                        "detections":pred},allow_nan=False)+"\n")
                print(f"Detect {j}/90 | {item['name']}",flush=True)
        tmp.replace(out/"predictions.jsonl")
    finally:
        detector.model=None
        del detector
        gc.collect()
        clear_memory(a.device)
    masked = compare(items,raw,restored,True)
    strict = compare(items,raw,restored,False)
    report = {"status":"completed","dataset":"AAU RainSnow rain-only","split":"validation","images":90,
              "valid_geometry_boxes":483,"annotation_statuses":annotation_audit["statuses"],
              "routes":dict(Counter(r["route"] for r in records.values())),
              "policy":"original","detector":"high","mask_aware_local_protocol":masked,
              "all_boxes_no_mask_sensitivity":strict,
              "by_route":{route:{"images":len(group),**compare(group,raw,restored)} for route in MAP.values()
                          if (group:=[i for i in items if records[i["id"]]["route"]==route])},
              "prediction_retention":RETENTION,"operating_threshold":OPERATING,"iou_threshold":IOU_THRESHOLD,
              "ignore_region_fraction":IGNORE_FRACTION,
              "mean_detection_ms":{k:statistics.mean(v) for k,v in times.items()},
              "peak_detection_gpu_allocated_mib":max(peaks) if peaks else None,
              "training_performed":False,"holdout_used_for_inference":False,"deployment_changed":False,
              "limitations":["Local mask-aware scoring, not official AAU or COCO benchmark.",
                             "Unresolved instance labels remain normal GT; strict all-box sensitivity is also reported.",
                             "AP50 uses retained predictions (adapter's own cap/floor may further limit recall).",
                             "Validation has no motorcycle GT; excluded from mAP but predictions count toward micro FP.",
                             "Only six traffic classes evaluated; other detector classes not scored.",
                             "90 correlated frames from one location; not independent test or severity ground truth.",
                             "Route groups are observational. No paired clean reference.",
                             "Checkpoint provenance may be null if adapter does not expose a local checkpoint."]}
    write_json(out/"summary.json",report)
    for k in ("mask_aware_local_protocol","all_boxes_no_mask_sensitivity"):
        s=report[k]
        print(k, "raw mAP50:",s["raw"]["map50_retained"],"restored mAP50:",s["restored"]["map50_retained"],
              "delta:",s["delta_map50_retained"],flush=True)
    print("Output:",out,"\nStatus: completed",flush=True)


if __name__ == "__main__":
    main()

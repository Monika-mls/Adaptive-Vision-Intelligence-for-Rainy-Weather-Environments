"""Fast-track D8–D10: train, select, lock, evaluate once on AAU."""
import argparse
import csv
import gc
import io
import json
import math
import random
import statistics
import time
import hashlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
from phase2_checks import aau_detection_d7 as d7
from phase2_checks.audit_aau_d6b import (
    ANNOTATION_SHA, MANIFEST_SHA, KINDS, checked_bytes, filter_annotations,
    load_mask, safe_relative,
)
from phase2_checks.aau_detection_d7 import (
    CLEANED_SHA, CLASSES, canonical, require, digest, write_json, read_json,
    check_masks, classify_annotation,
)

D7_HASHES = {
    "summary.json":"12b476a8d5c97d329bf9c18fc435bc20565d9ea0db5c03328559ce54c71a07c2",
    "plan.json":"942d7b413c2c1ca3678ae112ff7f3c3387ac5f0ce7d84098360b282d1eedd57c",
    "predictions.jsonl":"d6b12db79b670ccfb6b63098d60a8f95b4aee5bafe61159b2c2ab892c9467234",
    "restoration_reports.json":"0c07bca2e2260c2ad2073bd72b6f59847d639c864d3c8b279e041a0d98e4a4de",
}
SEED = 2026
LR = .0001
EPOCHS = 3


def prepare_split(root, audit, split):
    expected = {"train":(180,1066,{"Egensevej","Hjorringvej","Hobrovej"}), "holdout":(120,660,{"Hasserisvej","Ringvej"})}
    require(split in expected, "Unsupported split")
    count,box_count,locations = expected[split]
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
    val = [i for i in cleaned["images"] if i["split"] == split]
    require(len(val) == count and {i["location"] for i in val} == locations, "Locked split changed")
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
        integral = (np.pad(ignore.astype(np.int32), ((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32) if split == "holdout" else None)
        items.append({"id":iid,"name":name,"width":size[0],"height":size[1],
                      "sequence":im["sequence"],"image_sha256":r["sha256"],"boxes":boxes,
                      "ignore_integral":integral,"ignore_pixels":int(ignore.sum())})
    require(len(notes) == box_count, "Locked box count changed")
    return items, notes



def load_d7(root, audit, run, items, fingerprints, torch, torchvision, device):
    for name, expected in D7_HASHES.items():
        require(digest(run/name)==expected, f"D7 artifact differs from uploaded result: {name}")
    plan = read_json(run/"plan.json")
    require(plan["root"]==str(root) and plan["audit_report_sha256"]==digest(audit/"report.json")
            and plan["mask_manifest_sha256"]==digest(root/"mask_manifest.csv")
            and plan["source_code_sha256"]==digest(d7.__file__)
            and plan["audit_code_sha256"]==digest(Path(d7.__file__).with_name("audit_aau_d6b.py"))
            and plan["pipeline_fingerprints"]==fingerprints and plan["device"]==device
            and plan["torch"]==str(torch.__version__) and plan["torchvision"]==str(torchvision.__version__)
            and plan["image_ids"]==[i["id"] for i in items], "D7 plan/source/environment mismatch")
    records = {r["image_id"]:r for r in read_json(run/"restoration_reports.json")}
    raw, restored, paths, routes = {}, {}, {}, {}
    memo = {}
    for line in (run/"predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        require(r["condition"] in ("raw","restored"),"Unknown D7 condition")
        dst=raw if r["condition"]=="raw" else restored
        require(r["image_id"] not in dst,"Duplicate D7 prediction")
        dst[r["image_id"]]=r["detections"]
    require(set(raw)==set(restored)==set(records)=={i["id"] for i in items}, "D7 prediction IDs changed")
    for item in items:
        iid=item["id"]; r=records[iid]
        p=run/"restored"/f"{iid}.png"
        require(r["source_sha256"]==item["image_sha256"] and r["restored_sha256"]==digest(p),
                f"Restored cache changed: {iid}")
        require(d7.MAP[r["predicted_severity"]]==r["route"],"D7 route mismatch")
        ck=r["restoration_checkpoint"]
        if ck:
            if ck["path"] not in memo: memo[ck["path"]]=digest(ck["path"])
            require(memo[ck["path"]]==ck["sha256"],"Restoration checkpoint changed")
        with Image.open(p) as im:
            require(im.mode=="RGB" and im.size==(item["width"],item["height"]),"Cache geometry changed")
            if r["route"]=="bypass":
                with Image.open(root/"images"/safe_relative(item["name"])) as orig:
                    require(not ImageChops.difference(orig.convert("RGB"),im).getbbox(),"Bypass pixels differ")
        paths[iid]=p; routes[iid]=r["route"]
    baseline = report_pair(items, raw, restored)
    require(baseline["mask_aware"]==read_json(run/"summary.json")["mask_aware_local_protocol"],
            "D7 score reconstruction mismatch")
    return paths, routes, baseline


def report_pair(items,raw,restored):
    return {"mask_aware":d7.compare(items,raw,restored,True),
            "strict_all_boxes":d7.compare(items,raw,restored,False)}


def key(metrics):
    """Primary deployment condition: adaptive/restored AP50, then F1 at .5."""
    m=metrics["mask_aware"]["restored"]
    return m["map50_retained"], m["at_0.5"]["f1"]


def choose_candidate(baseline, current, previous):
    # Require both validation mAP and operating F1 not to degrade.
    a,b,c=key(baseline),key(current),key(previous)
    return b[0]>=a[0] and b[1]>=a[1] and b>c


def label_ids(categories):
    require(all(categories.count(c)==1 for c in CLASSES),"Missing/ambiguous detector categories")
    out={c:categories.index(c) for c in CLASSES}
    require(all(v>0 for v in out.values()),"Invalid background label")
    return out


def targets(item,mapping,flipped=False):
    boxes,labels=[],[]
    for b in item["boxes"]:
        x1,y1,x2,y2=b["bbox"]
        w,h=item["width"],item["height"]
        require(0<=x1<x2<=w and 0<=y1<y2<=h,"Invalid training box")
        boxes.append([w-x2,y1,w-x1,y2] if flipped else [x1,y1,x2,y2])
        # All valid geometry boxes, even mask-supported hidden ones, are retained
        # for training (no native ignore target in this ROI training path).
        labels.append(mapping[b["class_name"]])
    return boxes,labels


def components(model):
    # Train the final ROI representation layer and box predictor; freeze all
    # feature extraction, proposals, and early ROI representation.
    return {"fc7":model.roi_heads.box_head.fc7,"predictor":model.roi_heads.box_predictor}


def configure(model):
    for p in model.parameters(): p.requires_grad_(False)
    comps=components(model)
    for m in comps.values():
        for p in m.parameters(): p.requires_grad_(True)
    params=[p for p in model.parameters() if p.requires_grad]
    require(params and {id(p) for p in params}=={id(p) for m in comps.values() for p in m.parameters()},
            "Unexpected trainable parameter scope")
    return params


def training_mode(model):
    model.train(); model.backbone.eval(); model.rpn.eval()
    model.roi_heads.box_head.eval(); model.roi_heads.box_roi_pool.eval()
    require(model.roi_heads.training and not model.backbone.training and not model.rpn.training,
            "Frozen-module training state mismatch")


def snapshot(model):
    return {name:{k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            for name,m in components(model).items()}


def load_roi(model, state):
    comp=components(model)
    require(set(comp)==set(state),"Invalid checkpoint modules")
    for name,m in comp.items(): m.load_state_dict(state[name],strict=True)


def model_digest(model):
    h=hashlib.sha256()
    for name,t in model.state_dict().items():
        x=t.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(tuple(x.shape)).encode()); h.update(str(x.dtype).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def save_roi(torch,path,model,meta):
    tmp=path.with_suffix(".tmp.pt")
    torch.save({"format":"avi_aau_roi_v1","roi_state_dict":snapshot(model),"metadata":meta},tmp)
    tmp.replace(path)


def train_epoch(detector,torch,optimizer,params,items,root,mapping,device,rng,epoch):
    training_mode(detector.model)
    order=list(items); rng.shuffle(order)
    losses=[]; peaks=[]; start=time.perf_counter()
    for n,item in enumerate(order,1):
        flip=rng.random()<.5
        with Image.open(root/"images"/safe_relative(item["name"])) as src:
            im=src.convert("RGB")
        if flip: im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        b,l=targets(item,mapping,flip)
        t={"boxes":torch.tensor(b,dtype=torch.float32,device=device).reshape(-1,4),
           "labels":torch.tensor(l,dtype=torch.int64,device=device)}
        tensor=detector.preprocess(im).to(device)
        optimizer.zero_grad(set_to_none=True)
        if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
        loss_map=detector.model([tensor],[t])
        require(set(loss_map)=={"loss_classifier","loss_box_reg"},"Unexpected losses")
        loss=loss_map["loss_classifier"]+loss_map["loss_box_reg"]
        require(bool(torch.isfinite(loss).item()),"Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if device.type=="cuda": peaks.append(torch.cuda.max_memory_allocated(device)/2**20)
        if n==1 or n%30==0 or n==len(order):
            print(f"Train epoch {epoch} | {n}/{len(order)} | loss={losses[-1]:.4f}",flush=True)
        del loss,loss_map,tensor,t,im
    return {"updates":len(losses),"mean_loss":statistics.mean(losses),"seconds":time.perf_counter()-start,
            "peak_gpu_allocated_mib":max(peaks) if peaks else None}


def evaluate(detector,items,root,paths,routes,stream,tag):
    detector.model.eval()
    raw,restored={},{}
    for n,i in enumerate(items,1):
        iid=i["id"]
        source=root/"images"/safe_relative(i["name"])
        before,ms,peak=d7.detect(detector,source,i)
        if routes[iid]=="bypass":
            after,ms2,peak2=before,None,None
        else:
            after,ms2,peak2=d7.detect(detector,paths[iid],i)
        raw[iid]=before;restored[iid]=after
        for cond,ds,elapsed,mem in (("raw",before,ms,peak),("restored",after,ms2,peak2)):
            stream.write(json.dumps({"tag":tag,"image_id":iid,"condition":cond,"route":routes[iid],
                                     "inference_ms":elapsed,"peak_gpu_allocated_mib":mem,"detections":ds},
                                    allow_nan=False)+"\n")
        if n%30==0 or n==len(items): print(f"{tag} | detection {n}/{len(items)}",flush=True)
    stream.flush()
    return report_pair(items,raw,restored)


def release(detector,clear_memory,device):
    detector.model=None
    gc.collect()
    clear_memory(device)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("datasets/aau_rainsnow"))
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--d7-run",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--run-dir",type=Path,help="Resume holdout after training selection completes")
    a=p.parse_args()
    import torch, torchvision
    from vision.pipeline.adaptive_vision import make_detector,run_pipeline,clear_memory
    from phase2_checks.dawn_detection_d3 import pipeline_fingerprints,check_pipeline_result,checkpoint_provenance
    require(a.device!="cuda" or torch.cuda.is_available(),"CUDA unavailable")
    device=torch.device(a.device); torch.manual_seed(SEED)
    if device.type=="cuda": torch.cuda.manual_seed_all(SEED);torch.backends.cudnn.benchmark=False
    root=a.root.resolve();audit=a.audit.resolve();d7run=a.d7_run.resolve()
    fp=pipeline_fingerprints()
    val,val_notes=d7.prepare(root,audit)
    paths,routes,baseline=load_d7(root,audit,d7run,val,fp,torch,torchvision,a.device)
    train,train_notes=prepare_split(root,audit,"train")
    identity={"dataset":"AAU RainSnow","train_ids":[i["id"] for i in train],"validation_ids":[i["id"] for i in val],
              "d7_run":str(d7run),"d7_hashes":D7_HASHES,"root":str(root),
              "audit_report_sha256":digest(audit/"report.json"),"mask_manifest_sha256":digest(root/"mask_manifest.csv"),
              "script_sha256":digest(__file__),"pipeline":fp,"device":a.device,"torch":str(torch.__version__),
              "torchvision":str(torchvision.__version__),"lr":LR,"epochs":EPOCHS,"seed":SEED,
              "train_annotation_statuses":dict(Counter(n["status"] for n in train_notes)),
              "selection_rule":"restored mask-aware AP50 then F1; neither below pretrained D7 validation baseline",
              "train_targets":"all geometrically valid boxes including ignore-region annotations; random horizontal flip",
              "policy":"original","detector":"high","holdout_opened_before_selection":False}
    out=a.run_dir.resolve() if a.run_dir else (Path("outputs/aau_detection_final")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if a.run_dir:
        require(read_json(out/"plan.json")==identity,"Resume plan mismatch")
        require((out/"selection.json").is_file(),"Training not completed; start a fresh run")
    else:
        out.mkdir(parents=True,exist_ok=False);write_json(out/"plan.json",identity)
    print("Output:",out,flush=True)
    if not a.run_dir:
        detector=make_detector("high",a.device)
        try:
            base_hash=model_digest(detector.model)
            categories=list(detector.categories); mapping=label_ids(categories)
            params=configure(detector.model)
            optimizer=torch.optim.AdamW(params,lr=LR,weight_decay=.0001)
            rng=random.Random(SEED)
            best=baseline;best_epoch=0
            history=[{"epoch":0,"validation":baseline,"training":None,"source":"locked D7"}]
            with (out/"validation_predictions.jsonl").open("w",encoding="utf-8") as stream:
                # A current-weight validation pass makes reuse of D7 baseline auditable.
                zero=evaluate(detector,val,root,paths,routes,stream,"epoch0")
                require(abs(key(zero)[0]-key(baseline)[0])<=.002 and abs(key(zero)[1]-key(baseline)[1])<=.002,
                        "Pretrained validation parity failed; do not compare incompatible models")
                baseline=zero;best=zero
                history[0]={"epoch":0,"validation":zero,"training":None,"source":"fresh verified D7 parity"}
                for epoch in range(1,EPOCHS+1):
                    tr=train_epoch(detector,torch,optimizer,params,train,root,mapping,device,rng,epoch)
                    metrics=evaluate(detector,val,root,paths,routes,stream,f"epoch{epoch}")
                    if choose_candidate(baseline,metrics,best):
                        best,best_epoch=metrics,epoch
                        save_roi(torch,out/"selected_head.pt",detector.model,
                                 {"epoch":epoch,"base_model_sha256":base_hash,"categories":categories,
                                  "mapping":mapping,"plan_sha256":digest(out/"plan.json")})
                    history.append({"epoch":epoch,"training":tr,"validation":metrics})
                    write_json(out/"history.json",history)
                    print(f"Epoch {epoch} | restored AP50={key(metrics)[0]:.5f} | F1={key(metrics)[1]:.5f} | best={best_epoch}",flush=True)
            selection={"best_epoch":best_epoch,"baseline_validation":baseline,"selected_validation":best,
                       "base_model_sha256":base_hash,"categories":categories,"mapping":mapping,
                       "selected_head_sha256":digest(out/"selected_head.pt") if best_epoch else None,
                       "plan_sha256":digest(out/"plan.json"),"holdout_used_for_selection":False,
                       "trainable_params":sum(p.numel() for p in params)}
            write_json(out/"selection.json",selection)
        finally:
            # Drop optimizer/parameter references before running restoration.
            if "optimizer" in locals(): del optimizer
            if "params" in locals(): del params
            release(detector,clear_memory,a.device);del detector
    selection=read_json(out/"selection.json")
    require(selection["plan_sha256"]==digest(out/"plan.json"),"Selection plan mismatch")
    if selection["best_epoch"]:
        require(digest(out/"selected_head.pt")==selection["selected_head_sha256"],"Selected checkpoint changed")
    print("Locked epoch:",selection["best_epoch"],"| starting independent holdout",flush=True)
    # No holdout image or mask was read until the checkpoint choice above was locked.
    del train,val,train_notes,val_notes,paths,routes
    gc.collect()
    hold,hold_notes=prepare_split(root,audit,"holdout")
    holdout_dir=out/"holdout_cache";holdout_dir.mkdir(exist_ok=True)
    for sub in ("records","restored"): (holdout_dir/sub).mkdir(exist_ok=True)
    routes,paths,memo={}, {}, {}
    for n,item in enumerate(hold,1):
        record,path,cached=d7.restore(item,root,holdout_dir,a.device,run_pipeline,check_pipeline_result,checkpoint_provenance,memo)
        routes[item["id"]]=record["route"];paths[item["id"]]=path
        if n%10==0 or n==1: print(f"Holdout restoration {n}/120 | {record['route']} | cached={cached}",flush=True)
    clear_memory(a.device)
    detector=make_detector("high",a.device)
    try:
        require(model_digest(detector.model)==selection["base_model_sha256"],"Base weights changed")
        require(list(detector.categories)==selection["categories"],"Detector categories changed")
        with (out/"holdout_predictions.jsonl").open("w",encoding="utf-8") as stream:
            pretrained=evaluate(detector,hold,root,paths,routes,stream,"holdout_pretrained")
            selected=pretrained
            if selection["best_epoch"]:
                payload=torch.load(out/"selected_head.pt",map_location="cpu",weights_only=True)
                meta=payload["metadata"]
                require(payload["format"]=="avi_aau_roi_v1" and meta["epoch"]==selection["best_epoch"]
                        and meta["base_model_sha256"]==selection["base_model_sha256"]
                        and meta["plan_sha256"]==selection["plan_sha256"]
                        and meta["categories"]==selection["categories"],"Checkpoint provenance mismatch")
                load_roi(detector.model,payload["roi_state_dict"])
                selected=evaluate(detector,hold,root,paths,routes,stream,"holdout_selected")
    finally:
        release(detector,clear_memory,a.device);del detector
    delta={cond:{"map50":selected["mask_aware"][cond]["map50_retained"]-pretrained["mask_aware"][cond]["map50_retained"],
                 "f1":selected["mask_aware"][cond]["at_0.5"]["f1"]-pretrained["mask_aware"][cond]["at_0.5"]["f1"]}
           for cond in ("raw","restored")}
    eligible=bool(selection["best_epoch"] and delta["restored"]["map50"]>0 and delta["restored"]["f1"]>=0)
    result={"status":"completed","train_images":180,"validation_images":90,"holdout_images":120,
            "train_annotation_statuses":identity["train_annotation_statuses"],
            "holdout_annotation_statuses":dict(Counter(n["status"] for n in hold_notes)),
            "holdout_routes":dict(Counter(routes.values())),"selection":selection,
            "holdout_pretrained":pretrained,"holdout_selected":selected,"holdout_delta":delta,
            "eligible_for_integration":eligible,"deployment_changed":False,
            "limitations":["Local AAU split, local D7 metric, not official benchmark.",
                           "Train all geometry-valid annotations including hidden/ignored; no ignore sampling.",
                           "Head-only adaptation on raw rainy frames; frozen backbone, RPN and early ROI layers.",
                           "Holdout evaluated after locked validation selection. No holdout-driven retraining or threshold tuning.",
                           "No 4-class severity truth; temporally correlated frames and domain-specific dataset."]}
    write_json(out/"summary.json",result)
    print("Holdout restored delta:",delta["restored"],"| eligible for integration:",eligible,flush=True)
    print("Output:",out,"\nStatus: completed",flush=True)


if __name__=="__main__":main()

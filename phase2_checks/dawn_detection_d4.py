"""D4-A: frozen-backbone Faster R-CNN ROI predictor adaptation on DAWN development."""
import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from phase2_checks.dawn_detection_d2 import CLASSES,counts,score,file_digest
from phase2_checks.dawn_detection_d3 import write_json
from phase2_checks.dawn_detection_d3b import prepare_inputs,load_pair,restored_path,blend,detect

ALPHAS=(0.0,0.25,1.0)


def internal_split(items,seed=2026,validation_count=29):
    """First label-coverage split in deterministic seed stream; no prediction dependence."""
    if not 1<=validation_count<len(items):raise ValueError("Invalid validation size")
    labels=set(CLASSES)
    for c in labels:
        if sum(any(b["class_name"]==c and not b["ignore"] for b in i["boxes"]) for i in items)<2:
            raise ValueError(f"Cannot cover both splits for {c}")
    rng=random.Random(seed)
    for attempt in range(1,1001):
        shuffled=sorted(items,key=lambda i:i["name"]);rng.shuffle(shuffled)
        val=shuffled[:validation_count];train=shuffled[validation_count:]
        if set(counts(train))==set(counts(val))==labels:
            return train,val,attempt
    raise RuntimeError("Failed to construct a class-covered split")


def training_views(items,records):
    """One raw view per training scene, one full restored view only for active scenes."""
    return [(i,a) for i in items for a in ((0.0,) if records[i["name"]]["selected_model"]=="bypass" else (0.0,1.0))]


def label_ids(categories):
    output={}
    for c in CLASSES:
        if categories.count(c)!=1:raise ValueError(f"Expected exactly one COCO category {c}")
        output[c]=categories.index(c)
        if output[c]<=0:raise ValueError("Target categories must not be background")
    return output


def target_lists(item,mapping):
    if any(b["ignore"] for b in item["boxes"]):
        raise ValueError(f"Unsupported ignored training annotation in {item['name']}")
    boxes=[];labels=[]
    for obj in item["boxes"]:
        x1,y1,x2,y2=obj["bbox"]
        if not (0<=x1<x2<=item["width"] and 0<=y1<y2<=item["height"]):raise ValueError("Invalid training box")
        boxes.append([x1,y1,x2,y2]);labels.append(mapping[obj["class_name"]])
    return boxes,labels


def configure_predictor(model):
    for param in model.parameters():param.requires_grad_(False)
    predictor=model.roi_heads.box_predictor
    for param in predictor.parameters():param.requires_grad_(True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    if {id(p) for p in trainable}!={id(p) for p in predictor.parameters()} or not trainable:
        raise RuntimeError("Unexpected trainable parameter scope")
    return predictor,trainable


def training_mode(model):
    # GeneralizedRCNN and ROIHeads training produce the two ROI losses.
    # RPN eval generates fixed proposals (no RPN loss), and frozen stages
    # stay eval to avoid modifying running-statistics buffers.
    model.train();model.backbone.eval();model.rpn.eval()
    model.roi_heads.box_head.eval();model.roi_heads.box_roi_pool.eval()
    if not model.roi_heads.training or model.rpn.training or model.backbone.training:
        raise RuntimeError("Incorrect frozen-module training state")


def view_image(item,root,d3,alpha):
    a,b=load_pair(root/item["name"],restored_path(d3,item["name"]),item)
    return blend(a,b,alpha)


def evaluate(detector,val,root,d3,records,epoch,stream):
    detector.model.eval()
    pred={a:{} for a in ALPHAS};times={a:[] for a in ALPHAS}
    for item in val:
        name=item["name"];route=records[name]["selected_model"]
        raw,restored=load_pair(root/name,restored_path(d3,name),item)
        cache=None
        for alpha in ALPHAS:
            if route=="bypass" and cache is not None:
                ds=cache;ms=None
            else:
                ds,ms,_=detect(detector,blend(raw,restored,alpha),item);times[alpha].append(ms)
                if route=="bypass":cache=ds
            pred[alpha][name]=ds
            stream.write(json.dumps({"epoch":epoch,"name":name,"alpha":alpha,"route":route,"inference_ms":ms,"detections":ds},allow_nan=False)+"\n")
    stream.flush()
    result={str(a):{"overall":score(val,pred[a]),"new_inferences":len(times[a]),
                     "mean_new_inference_ms":statistics.mean(times[a]) if times[a] else None} for a in ALPHAS}
    return result


def metric_key(metrics):
    # Full restoration is primary (not optimized on blend or raw).
    full=metrics["1.0"]["overall"]
    return full["map50_retained"],full["threshold_sweep"]["0.5"]["f1"]


def save_head(path,torch,predictor,metadata):
    payload={"format":"avi_dawn_roi_predictor_v1","predictor_state_dict":{k:v.detach().cpu().clone() for k,v in predictor.state_dict().items()},"metadata":metadata}
    tmp=path.with_suffix(".tmp.pt");torch.save(payload,tmp);tmp.replace(path)


def train_epoch(detector,torch,optimizer,params,views,root,d3,mapping,device,rng,epoch):
    training_mode(detector.model)
    viewlist=list(views);rng.shuffle(viewlist); losses=[];classification=[];regression=[];peaks=[];reserved=[]
    start=time.perf_counter()
    for index,(item,alpha) in enumerate(viewlist,1):
        im=view_image(item,root,d3,alpha);boxes,labels=target_lists(item,mapping)
        target={"boxes":torch.tensor(boxes,dtype=torch.float32,device=device).reshape(-1,4),"labels":torch.tensor(labels,dtype=torch.int64,device=device)}
        tensor=detector.preprocess(im).to(device)
        optimizer.zero_grad(set_to_none=True)
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        loss_map=detector.model([tensor],[target])
        if set(loss_map)!={"loss_classifier","loss_box_reg"}:
            raise RuntimeError(f"Expected only ROI losses, received {list(loss_map)}")
        loss=loss_map["loss_classifier"]+loss_map["loss_box_reg"]
        if not bool(torch.isfinite(loss).item()):raise RuntimeError("Nonfinite training loss")
        loss.backward()
        grad_norm=torch.nn.utils.clip_grad_norm_(params,max_norm=1.0,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().item()));classification.append(float(loss_map["loss_classifier"].detach().item()));regression.append(float(loss_map["loss_box_reg"].detach().item()))
        if device.type=="cuda":
            peaks.append(torch.cuda.max_memory_allocated(device)/2**20);reserved.append(torch.cuda.max_memory_reserved(device)/2**20)
        if index==1 or index%20==0 or index==len(viewlist):
            print(f"Epoch {epoch} | step {index}/{len(viewlist)} | loss={losses[-1]:.5f} | peak={peaks[-1]:.1f} MiB" if peaks else f"Epoch {epoch} | step {index}/{len(viewlist)} | loss={losses[-1]:.5f}",flush=True)
        del loss,loss_map,tensor,target,grad_norm,im
    return {"updates":len(losses),"mean_loss":statistics.mean(losses),"mean_cls_loss":statistics.mean(classification),
            "mean_box_loss":statistics.mean(regression),"seconds":time.perf_counter()-start,
            "peak_allocated_mib":max(peaks) if peaks else None,"peak_reserved_mib":max(reserved) if reserved else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--d3-run",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda");p.add_argument("--epochs",type=int,default=3)
    args=p.parse_args()
    if not 1<=args.epochs<=10:p.error("epochs must be 1..10")
    items,root,records,_,_=prepare_inputs(args.manifest,args.d3_run,args.device)
    train,val,attempt=internal_split(items);views=training_views(train,records)
    # Validate every training target before initializing training, no ignored boxes.
    temporary_ids={c:i+1 for i,c in enumerate(CLASSES)}
    for item in train:target_lists(item,temporary_ids)
    import torch,torchvision
    from vision.pipeline.adaptive_vision import make_detector,clear_memory
    if args.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    torch.manual_seed(2026)
    if args.device=="cuda":torch.cuda.manual_seed_all(2026);torch.backends.cudnn.benchmark=False
    device=torch.device(args.device)
    out=Path("outputs/detection_d4_dawn")/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    plan={"dataset":"DAWN v3 Rain","split":"development-only internal model-selection split","manifest_sha256":file_digest(args.manifest),
          "d3_run":str(args.d3_run.resolve()),"seed":2026,"class_coverage_split_attempt":attempt,"train_names":[i["name"] for i in train],
          "validation_names":[i["name"] for i in val],"train_boxes":counts(train),"validation_boxes":counts(val),
          "train_routes":dict(Counter(records[i["name"]]["selected_model"] for i in train)),"validation_routes":dict(Counter(records[i["name"]]["selected_model"] for i in val)),
          "train_views_per_epoch":len(views),"epochs":args.epochs,"lr":.0001,"batch_size":1,"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),"device":args.device,"holdout_used":False}
    write_json(out/"plan.json",plan)
    print("Output:",out,flush=True);print("Train:",len(train),"| Validation:",len(val),"| Views per epoch:",len(views),flush=True)
    detector=make_detector("high",args.device)
    history=[];best_epoch=0;best_key=None
    try:
        mapping=label_ids(list(detector.categories));predictor,params=configure_predictor(detector.model)
        trainable=sum(x.numel() for x in params);total=sum(x.numel() for x in detector.model.parameters())
        print("Trainable ROI predictor params:",trainable,"/",total,flush=True)
        optimizer=torch.optim.AdamW(params,lr=.0001,weight_decay=.0001)
        detector.model.eval();detector.warmup(iterations=2)
        rng=random.Random(2026)
        with (out/"validation_predictions.jsonl").open("w",encoding="utf-8") as stream:
            for epoch in range(args.epochs+1):
                training=None if epoch==0 else train_epoch(detector,torch,optimizer,params,views,root,args.d3_run,mapping,device,rng,epoch)
                metrics=evaluate(detector,val,root,args.d3_run,records,epoch,stream)
                key=metric_key(metrics)
                entry={"epoch":epoch,"training":training,"validation":metrics};history.append(entry)
                metadata={"base_model":"Faster R-CNN MobileNetV3-Large High FPN COCO_V1","detector_variant":"high",
                          "epoch":epoch,"categories":list(detector.categories),"target_class_ids":mapping,"trainable_params":trainable,
                          "plan_sha256":file_digest(out/"plan.json"),"validation_full_restored_map50":key[0],"validation_full_restored_f1_at_0.5":key[1]}
                if best_key is None or key>best_key:
                    best_key=key;best_epoch=epoch;save_head(out/"best_head.pt",torch,predictor,metadata)
                save_head(out/"last_head.pt",torch,predictor,metadata)
                write_json(out/"history.json",history)
                print(f"Epoch {epoch} | raw mAP50={metrics['0.0']['overall']['map50_retained']:.5f} | blended={metrics['0.25']['overall']['map50_retained']:.5f} | restored={key[0]:.5f} | best epoch={best_epoch}",flush=True)
        baseline=history[0]["validation"];best=history[best_epoch]["validation"]
        report={"status":"completed","dataset":plan["dataset"],"split":plan["split"],"train_images":len(train),"validation_images":len(val),
                "train_views_per_epoch":len(views),"epochs_completed":args.epochs,"trainable_params":trainable,"total_params":total,"target_class_ids":mapping,
                "best_epoch":best_epoch,"baseline":baseline,"best":best,"selection":"maximum full-restored retained mAP50, then F1@.5; exact ties retain earlier epoch including pretrained baseline",
                "delta_full_restored_map50":metric_key(best)[0]-metric_key(baseline)[0],"delta_full_restored_f1":metric_key(best)[1]-metric_key(baseline)[1],
                "best_head_sha256":file_digest(out/"best_head.pt"),"training_performed":True,"holdout_used":False,"deployment_changed":False,
                "limitations":["119 previously explored development images partitioned into train and internal model selection, not independent test", "Only five DAWN classes evaluated; other COCO classes may degrade", "Rare class AP is unstable", "Only ROI box predictor updated; no backbone/RPN tuning", "No four-class severity labels or clean references"]}
        write_json(out/"summary.json",report)
        print("Status: completed | Output:",out,flush=True)
    except torch.OutOfMemoryError:
        print("CUDA OOM: stopped without changing resolution or existing production weights. Send the terminal error and plan.json.",flush=True)
        raise
    finally:
        detector.model=None;del detector;clear_memory(args.device)


if __name__=="__main__":main()

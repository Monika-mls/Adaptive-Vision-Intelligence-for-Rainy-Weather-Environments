"""E9: frozen MobileNetV3 detail checkpoint + native patch evidence and train-only severity ranking."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

CLASSES = ("No Rain", "Light", "Medium", "Heavy")
MANIFEST_SHA = "bf281ac4eca184dc12a0ab4dc7c3ec2c66b95ed3eb73adfae1f8fb70e48f2e97"
E8_PATH = Path("checkpoints/severity_phase2/e8_multiresolution/20261225_143858_251729/detail/best.pt")
E8_MATRIX = [[105,3,1,1],[4,80,10,16],[5,24,46,35],[2,26,30,52]]
E8_CORRECT = 283
PATCH_SIZE = 224
FEATURE_DIM = 576
CANDIDATES = {"local_ce": 0.0, "local_ordinal": 0.5}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def patch_boxes(width, height, size=PATCH_SIZE):
    """Four deterministic native-resolution crops, each centered in a quadrant."""
    if min(width, height, size) < 1:
        raise ValueError("Invalid image dimensions")
    side = min(width, height, size)
    boxes = []
    for cy in (.25, .75):
        for cx in (.25, .75):
            x = max(0, min(width-side, round(cx*width-side/2)))
            y = max(0, min(height-side, round(cy*height-side/2)))
            boxes.append((x, y, x+side, y+side))
    return boxes


def read_manifest(path):
    if file_hash(path) != MANIFEST_SHA:
        raise RuntimeError("Different finalized Phase II dataset manifest; do not mix experiments")
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    sets = {"train": [], "validation": []}
    for r in raw:
        if r["split"] not in sets:
            raise RuntimeError("Unexpected split")
        y = int(r["label_index"])
        if y not in range(4) or CLASSES[y] != r["severity"]:
            raise RuntimeError("Manifest class index mismatch")
        p = Path(r["image_path"])
        if p.is_absolute() or ".." in p.parts:
            raise RuntimeError("Unexpected manifest path")
        sets[r["split"]].append({"path": Path("datasets")/p, "label": y,
            "group": r["scene_group_id"], "pixel_hash": r["pixel_sha256"],
            "width": int(r["width"]), "height": int(r["height"])})
    t,v = sets["train"],sets["validation"]
    if (len(t),len(v)) != (3100,440) or Counter(r["label"] for r in v) != {i:110 for i in range(4)}:
        raise RuntimeError("Unexpected split sizes")
    if {r["group"] for r in t} & {r["group"] for r in v}:
        raise RuntimeError("Scene leakage between train and validation")
    if {r["pixel_hash"] for r in t} & {r["pixel_hash"] for r in v}:
        raise RuntimeError("Identical-image leakage between train and validation")
    for rows in (t,v):
        if len({r["path"] for r in rows}) != len(rows):
            raise RuntimeError("Duplicate manifest paths")
        if any(not r["path"].is_file() for r in rows):
            raise RuntimeError("Missing source image; run from project root")
    return t,v


def group_indices(rows):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["group"]].append(i)
    return dict(groups)


def complete_groups(rows):
    """Only unambiguous four-level scenes contribute ranking supervision."""
    return {g for g,ids in group_indices(rows).items()
            if sorted(rows[i]["label"] for i in ids) == [0,1,2,3]}


def scene_batches(rows, max_batch, seed):
    """Keep each scene intact; every source row appears once per epoch."""
    groups = list(group_indices(rows).values())
    random.Random(seed).shuffle(groups)
    batch = []
    for ids in groups:
        if len(ids)>max_batch:
            raise ValueError("Batch too small for one scene group")
        if batch and len(batch)+len(ids)>max_batch:
            yield batch
            batch=[]
        batch.extend(ids)
    if batch:
        yield batch


def ranking_pairs(rows, ids, valid_groups):
    """Return positions (low, high, label distance) within a training batch."""
    groups = defaultdict(list)
    for position,i in enumerate(ids):
        row=rows[i]
        if row["group"] in valid_groups:
            groups[row["group"]].append((row["label"],position))
    pairs=[]
    for entries in groups.values():
        entries.sort()
        if [y for y,_ in entries] != [0,1,2,3]:
            raise RuntimeError("Complete ranking group split across a batch")
        for k,(y,i) in enumerate(entries):
            for z,j in entries[k+1:]:
                pairs.append((i,j,z-y))
    return pairs


def ordinal_diagnostics(rows, logits, torch):
    """Validation-only descriptive metric; model inference is per image."""
    probs=logits.softmax(dim=1)
    values=probs @ torch.arange(4,dtype=probs.dtype)
    groups=group_indices(rows)
    eligible=complete_groups(rows)
    ok=Counter(); total=0
    for g in eligible:
        ids=sorted(groups[g], key=lambda i:rows[i]["label"])
        ordered=[float(values[i]) for i in ids]
        results=[a<b for a,b in zip(ordered,ordered[1:])]
        for k,result in enumerate(results):ok[k]+=int(result)
        total+=int(all(results))
    return {"complete_groups":len(eligible),"all_adjacent_ordered":total,
        "adjacent_order_counts":{f"{CLASSES[k]}<{CLASSES[k+1]}":ok[k] for k in range(3)}}


def dataset(rows):
    import torch
    from PIL import Image
    from torchvision.models import MobileNet_V3_Small_Weights
    from torchvision.transforms import functional as TF
    transform=MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms(crop_size=320,resize_size=366)
    class Views(torch.utils.data.Dataset):
        def __len__(self):return len(rows)
        def __getitem__(self,i):
            r=rows[i]
            with Image.open(r["path"]) as source:
                im=source.convert("RGB")
                if im.size!=(r["width"],r["height"]):
                    raise RuntimeError(f"Source dimensions changed: {r['path']}")
                global_view=transform(im)
                patches=[]
                for box in patch_boxes(*im.size):
                    patch=im.crop(box)
                    if patch.size!=(PATCH_SIZE,PATCH_SIZE):
                        patch=patch.resize((PATCH_SIZE,PATCH_SIZE),Image.Resampling.BILINEAR)
                    patches.append(TF.normalize(TF.to_tensor(patch),mean=transform.mean,std=transform.std))
            return global_view,torch.stack(patches),r["label"]
    return Views()


def encode(model,views,patches,device,chunk):
    import torch
    from vision.severity_phase2.multi_resolution_e8 import encode as embed
    # Model backbone remains frozen. Patch-level predictions are never used.
    with torch.no_grad():
        g=embed(model,views.to(device)).cpu()
        batch=views.shape[0]
        p=patches.flatten(0,1)
        f=torch.cat([embed(model,x.to(device)).cpu() for x in p.split(chunk)])
        f=f.reshape(batch,4,FEATURE_DIM)
        combined=torch.cat([g,f.mean(dim=1),f.std(dim=1,unbiased=False)],dim=1)
    if combined.shape!=(batch,3*FEATURE_DIM) or not torch.isfinite(combined).all():
        raise RuntimeError("Invalid patch features")
    return g,combined


def cache(model,head,loader,device,chunk,split):
    import torch
    xs=[];ls=[];ys=[]
    model.eval();head.eval()
    with torch.no_grad():
        for i,(views,patches,y) in enumerate(loader,1):
            g,x=encode(model,views,patches,device,chunk)
            # E8 validation extracted and classified one image at a time.
            l=head(g.to(device)).cpu()
            xs.append(x);ls.append(l);ys.append(y.cpu())
            if i%100==0 or i==len(loader):
                print(f"E9 {split} features: {i}/{len(loader)} batches",flush=True)
    return torch.cat(xs),torch.cat(ls),torch.cat(ys)


def train_normalization(X):
    mean=X.mean(0)
    std=X.std(0,unbiased=False).clamp_min(1e-3)
    return mean,std


def normalized(X,mean,std):
    return ((X-mean)/std).clamp(-10,10)


def make_residual(torch):
    layer=torch.nn.Sequential(torch.nn.Linear(3*FEATURE_DIM,128),torch.nn.ReLU(),
                             torch.nn.Dropout(.30),torch.nn.Linear(128,4))
    # At epoch 0 the original E8 detail classifier is exactly preserved.
    torch.nn.init.zeros_(layer[-1].weight)
    torch.nn.init.zeros_(layer[-1].bias)
    return layer


def ranking_loss(logits,pairs,torch):
    if not pairs:return logits.sum()*0
    dtype=logits.dtype; device=logits.device
    low=torch.tensor([x[0] for x in pairs],dtype=torch.long,device=device)
    high=torch.tensor([x[1] for x in pairs],dtype=torch.long,device=device)
    margin=torch.tensor([.25*x[2] for x in pairs],dtype=dtype,device=device)
    score=logits.softmax(1) @ torch.arange(4,dtype=dtype,device=device)
    return (margin-score[high]+score[low]).clamp_min(0).mean()


def evaluate(logits,y,rows):
    import torch
    from vision.severity_phase2.metrics import calculate_metrics,confusion_matrix
    result=calculate_metrics(confusion_matrix(logits,y))
    result["loss"]=float(torch.nn.functional.cross_entropy(logits,y))
    result["ordinal_diagnostics"]=ordinal_diagnostics(rows,logits,torch)
    m=result["confusion_matrix"]
    result["rainy_predicted_no_rain"]=sum(m[i][0] for i in range(1,4))
    result["heavy_underestimation"]=sum(m[3][:3])
    return result


def metric_key(m):
    return m["accuracy"],m["macro_f1"]


def validate_parent(payload,model,source_hash,class_names,torch):
    if (payload.get("experiment_type")!="phase2_e8_multiresolution_candidate"
        or payload.get("architecture")!="mobilenet_v3_small"
        or payload.get("sizes")!=[320] or payload.get("epoch")!=11
        or list(payload.get("classes",[]))!=list(class_names)
        or payload.get("source_checkpoint_sha256")!=source_hash
        or payload.get("config",{}).get("manifest_sha256")!=MANIFEST_SHA
        or payload["validation_metrics"]["confusion_matrix"]!=E8_MATRIX):
        raise RuntimeError("Expected your exact E8 detail epoch 11 checkpoint")
    reference=model.model.features.state_dict()
    actual=payload["feature_state_dict"]
    if set(reference)!=set(actual) or any(not torch.equal(v.cpu(),actual[k].cpu()) for k,v in reference.items()):
        raise RuntimeError("E8 detail backbone differs from frozen E3")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true");mode.add_argument("--execute",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--e8-checkpoint",type=Path,default=E8_PATH)
    p.add_argument("--extract-batch",type=int,default=4)
    p.add_argument("--head-batch",type=int,default=32)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--patience",type=int,default=7)
    a=p.parse_args()
    if not (1<=a.extract_batch<=16 and a.head_batch>=8 and a.epochs>=1 and a.patience>=1):
        p.error("Use extract batch 1..16, head batch >=8 and positive epoch/patience")
    import copy
    import torch
    from torch.utils.data import DataLoader
    from vision.severity_phase2.cache_finetuned_features import load_finetuned_model,EXPECTED_SOURCE_HASH
    from vision.severity_phase2.dataset import CLASS_NAMES,DEFAULT_MANIFEST
    from vision.severity_phase2.train import set_seed,write_json,atomic_save_checkpoint
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if tuple(CLASS_NAMES)!=CLASSES:raise RuntimeError("Class order mismatch")
    set_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    train,val=read_manifest(DEFAULT_MANIFEST)
    groups=complete_groups(train)
    if len(groups)!=755 or len(complete_groups(val))!=110:
        raise RuntimeError("Unexpected complete scene-group counts")
    model,source=load_finetuned_model(device)
    model.eval().requires_grad_(False)
    payload=torch.load(a.e8_checkpoint,map_location="cpu",weights_only=True)
    validate_parent(payload,model,source["source_checkpoint_sha256"],CLASS_NAMES,torch)
    head=copy.deepcopy(model.model.classifier)
    head.load_state_dict(payload["classifier_state_dict"],strict=True)
    head.to(device).eval().requires_grad_(False)
    del payload
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    tl=DataLoader(dataset(train),batch_size=a.extract_batch,shuffle=False,num_workers=0)
    vl=DataLoader(dataset(val),batch_size=1,shuffle=False,num_workers=0)
    print("E9 | frozen E8 detail + 4 native patches | train:",len(train),"| val:",len(val),
          "| complete training groups:",len(groups),flush=True)
    if a.preflight:
        views,patches,y=next(iter(tl))
        g,x=encode(model,views,patches,device,a.extract_batch)
        with torch.no_grad(): base=head(g.to(device))
        residual=make_residual(torch).to(device)
        logits=base+residual(x.to(device))
        torch.testing.assert_close(base,logits,rtol=0,atol=0)
        ce=torch.nn.functional.cross_entropy(logits,y.to(device))
        rank=ranking_loss(logits,[(0,1,1)] if len(y)>1 else [],torch)
        (ce+.5*rank).backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in residual.parameters()):
            raise RuntimeError("Nonfinite or missing head gradients")
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen MobileNetV3 received gradients")
        print("[PASS] E8 checkpoint, feature shapes, zero-residual parity, finite gradients")
        print("Status: preflight passed; no files written")
        return
    out=Path("checkpoints/severity_phase2/e9_local_ordinal")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    cfg={"experiment":"E9","manifest_sha256":MANIFEST_SHA,"e8_checkpoint":str(a.e8_checkpoint.resolve()),
        "e8_checkpoint_sha256":file_hash(a.e8_checkpoint),"parent_e3_sha256":EXPECTED_SOURCE_HASH,
        "device":a.device,"torch_version":str(torch.__version__),"global_crop":320,"patch_size":PATCH_SIZE,
        "patch_centers":[[.25,.25],[.75,.25],[.25,.75],[.75,.75]],
        "feature_dim":3*FEATURE_DIM,"complete_training_groups":len(groups),"ranking_margin_per_level":.25,
        "candidates":CANDIDATES,"head_lr":.0003,"weight_decay":.001,"head_batch":a.head_batch,
        "epochs":a.epochs,"patience":a.patience,"extract_batch":a.extract_batch,"seed":42,
        "backbone_frozen":True,"e8_head_frozen":True}
    write_json(out/"config.json",cfg); print("Output:",out,flush=True)
    V,vbase,vy=cache(model,head,vl,device,a.extract_batch,"validation")
    baseline=evaluate(vbase,vy,val)
    write_json(out/"baseline.json",baseline)
    if baseline["confusion_matrix"]!=E8_MATRIX:
        raise RuntimeError("E8 detail validation parity failed; send baseline.json and config.json")
    print("E8 control:",baseline["accuracy"],flush=True)
    T,tbase,ty=cache(model,head,tl,device,a.extract_batch,"train")
    if ty.tolist()!=[r["label"] for r in train] or vy.tolist()!=[r["label"] for r in val]:
        raise RuntimeError("Feature/manifest order mismatch")
    mean,std=train_normalization(T)
    T=normalized(T,mean,std);V=normalized(V,mean,std)
    del model,head,tl,vl
    if device.type=="cuda":torch.cuda.empty_cache()
    results=[]
    for name,weight in CANDIDATES.items():
        set_seed(42)
        residual=make_residual(torch).to(device)
        opt=torch.optim.AdamW(residual.parameters(),lr=.0003,weight_decay=.001)
        folder=out/name;folder.mkdir()
        best=baseline;best_epoch=0;history=[];stale=0
        def save(epoch,metrics):
            atomic_save_checkpoint(folder/"best.pt",{"experiment_type":"phase2_e9_local_ordinal_candidate",
                "epoch":epoch,"classes":list(CLASSES),"e8_checkpoint_sha256":cfg["e8_checkpoint_sha256"],
                "residual_state_dict":{k:v.detach().cpu().clone() for k,v in residual.state_dict().items()},
                "feature_mean":mean,"feature_std":std,"config":cfg,"validation_metrics":metrics})
        save(0,best)
        for epoch in range(1,a.epochs+1):
            residual.train()
            ce_sum=rank_sum=0.;seen=0;pair_count=0
            for ids in scene_batches(train,a.head_batch,42+epoch):
                opt.zero_grad(set_to_none=True)
                l=tbase[ids].to(device)+residual(T[ids].to(device))
                ce=torch.nn.functional.cross_entropy(l,ty[ids].to(device))
                pairs=ranking_pairs(train,ids,groups)
                rank=ranking_loss(l,pairs,torch)
                loss=ce+weight*rank
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(residual.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                seen+=len(ids);pair_count+=len(pairs);ce_sum+=float(ce.detach())*len(ids)
                rank_sum+=float(rank.detach())*len(pairs)
            if seen!=len(train) or pair_count!=755*6:
                raise RuntimeError("Training sample or ordinal-pair coverage changed")
            residual.eval()
            with torch.no_grad():
                logits=vbase+torch.cat([residual(x[None].to(device)).cpu() for x in V])
            m=evaluate(logits,vy,val)
            if metric_key(m)>metric_key(best):
                best=m;best_epoch=epoch;stale=0;save(epoch,m)
            else:stale+=1
            history.append({"epoch":epoch,"train_ce":ce_sum/seen,"train_pairwise_rank_loss":rank_sum/pair_count,
                "training_pairs":pair_count,"validation":m})
            write_json(folder/"history.json",history)
            print(f"{name} epoch {epoch:02} | accuracy {m['accuracy']:.2%} | "
                  f"macro F1 {m['macro_f1']:.4f} | Heavy recall {m['confusion_matrix'][3][3]/110:.2%} | best {best['accuracy']:.2%}",flush=True)
            if stale>=a.patience:break
        result={"name":name,"rank_weight":weight,"best_epoch":best_epoch,
                "best_validation_metrics":best,"checkpoint":str(folder/"best.pt")}
        write_json(folder/"summary.json",result);results.append(result)
        del residual,opt
    winner=max(results,key=lambda r:metric_key(r["best_validation_metrics"]))
    metrics=winner["best_validation_metrics"]
    report={"status":"completed","experiment":"E9","baseline_e8_detail":baseline,"candidates":results,
        "best_candidate":winner["name"],"beats_e8":metric_key(metrics)>metric_key(baseline),
        "target_75_percent_met_on_validation":metrics["accuracy"]>=.75,
        "heavy_recall_not_below_e3":metrics["confusion_matrix"][3][3]>=65,
        "rainy_bypass_not_above_e3":metrics["rainy_predicted_no_rain"]<=14,
        "independent_test_validated":False,"deployment_changed":False,
        "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else None}
    write_json(out/"comparison_summary.json",report)
    print("Status: completed | best:",winner["name"],"| accuracy:",metrics["accuracy"],"| output:",out,flush=True)


if __name__=="__main__":
    main()

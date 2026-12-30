"""E13: same-scene spatial-view augmentation with the frozen E9 MobileNetV3 backbone."""
import argparse
import copy
import hashlib
import random
from datetime import datetime
from pathlib import Path

from vision.severity_phase2 import local_ordinal_e9 as e9
from vision.severity_phase2 import texture_proxy_e10 as e10

SEED = 42
EPOCHS = 12
RANK_WEIGHT = .5
CONSISTENCY_WEIGHT = .2
LEARNING_RATE = 5e-5


def view_plan(group, variant):
    """Deterministic geometry for a complete scene (not for a severity label)."""
    if variant not in (1, 2):
        raise ValueError("Only training augmentation variants 1 and 2 are defined")
    key = f"E13:{SEED}:{group}:{variant}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    rng = random.Random(seed)
    centers = tuple((cx+rng.uniform(-.12,.12), cy+rng.uniform(-.12,.12))
                    for cy in (.25,.75) for cx in (.25,.75))
    # One horizontally flipped view and one unflipped view, both using shifted crops.
    return variant == 1, centers


def shifted_boxes(width, height, centers, size=224):
    if min(width,height,size)<1 or len(centers)!=4:
        raise ValueError("Invalid crop geometry")
    side=min(width,height,size)
    boxes=[]
    for cx,cy in centers:
        if not (0<=cx<=1 and 0<=cy<=1):raise ValueError("Crop center outside image")
        x=max(0,min(width-side,round(cx*width-side/2)))
        y=max(0,min(height-side,round(cy*height-side/2)))
        boxes.append((x,y,x+side,y+side))
    return boxes


def augmentation_dataset(rows, variant):
    import torch
    from PIL import Image, ImageOps
    from torchvision.models import MobileNet_V3_Small_Weights
    from torchvision.transforms import functional as TF
    transform=MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms(crop_size=320,resize_size=366)
    class Views(torch.utils.data.Dataset):
        def __len__(self):return len(rows)
        def __getitem__(self,i):
            r=rows[i]
            flip,centers=view_plan(r["group"],variant)
            with Image.open(r["path"]) as source:
                im=source.convert("RGB")
                if im.size!=(r["width"],r["height"]):
                    raise RuntimeError(f"Source dimensions changed: {r['path']}")
                if flip:im=ImageOps.mirror(im)
                global_view=transform(im)
                patches=[]
                for box in shifted_boxes(*im.size,centers):
                    patch=im.crop(box)
                    if patch.size!=(224,224):
                        patch=patch.resize((224,224),Image.Resampling.BILINEAR)
                    patches.append(TF.normalize(TF.to_tensor(patch),mean=transform.mean,std=transform.std))
            return global_view,torch.stack(patches),r["label"]
    return Views()


def paired_loss(original, augmented, labels, pairs, torch):
    import torch.nn.functional as F
    # Supervise both single-image predictions and encourage comparable predictions.
    ce=.5*(F.cross_entropy(original,labels)+F.cross_entropy(augmented,labels))
    rank=.5*(e9.ranking_loss(original,pairs,torch)+e9.ranking_loss(augmented,pairs,torch))
    p,q=original.softmax(1),augmented.softmax(1)
    midpoint=(p+q)*.5
    # Jensen-Shannon divergence; clamp logs for numerical safety.
    js=.5*((p*(p.clamp_min(1e-8).log()-midpoint.clamp_min(1e-8).log())).sum(1).mean()+
           (q*(q.clamp_min(1e-8).log()-midpoint.clamp_min(1e-8).log())).sum(1).mean())
    return ce+RANK_WEIGHT*rank+CONSISTENCY_WEIGHT*js,ce,rank,js


def reproduce_control(head, features, base, mean, std, device, torch):
    head.eval()
    x=e9.normalized(features,mean,std)
    with torch.no_grad():
        correction=torch.cat([head(row[None].to(device)).cpu() for row in x])
    return base+correction


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--execute",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--e8-checkpoint",type=Path,default=e9.E8_PATH)
    p.add_argument("--e9-checkpoint",type=Path,default=e10.E9_PATH)
    p.add_argument("--extract-batch",type=int,default=4)
    p.add_argument("--head-batch",type=int,default=32)
    a=p.parse_args()
    if not 1<=a.extract_batch<=8 or a.head_batch<8:p.error("Use extract batch 1..8 and head batch >=8")
    import torch
    from torch.utils.data import DataLoader
    from vision.severity_phase2.cache_finetuned_features import load_finetuned_model,EXPECTED_SOURCE_HASH
    from vision.severity_phase2.dataset import CLASS_NAMES,DEFAULT_MANIFEST
    from vision.severity_phase2.train import set_seed,write_json,atomic_save_checkpoint
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if tuple(CLASS_NAMES)!=e9.CLASSES:raise RuntimeError("Class order mismatch")
    set_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    train,val=e9.read_manifest(DEFAULT_MANIFEST)
    groups=e9.complete_groups(train)
    if len(groups)!=755 or len(e9.complete_groups(val))!=110:raise RuntimeError("Unexpected group counts")
    model,source=load_finetuned_model(device)
    model.eval().requires_grad_(False)
    if e9.file_hash(a.e8_checkpoint)!=e10.E8_SHA:raise RuntimeError("Expected E9's exact E8 parent checkpoint")
    artifact=torch.load(a.e8_checkpoint,map_location="cpu",weights_only=True)
    e9.validate_parent(artifact,model,source["source_checkpoint_sha256"],CLASS_NAMES,torch)
    base=copy.deepcopy(model.model.classifier).to(device)
    base.load_state_dict(artifact["classifier_state_dict"],strict=True)
    base.eval().requires_grad_(False)
    del artifact
    control,mean,std=e10.load_control(a.e9_checkpoint,device,torch)
    head=copy.deepcopy(control).requires_grad_(True)
    def loader(data,batch):
        return DataLoader(data,batch_size=batch,shuffle=False,num_workers=0)
    tl=loader(e9.dataset(train),a.extract_batch)
    al=[loader(augmentation_dataset(train,i),a.extract_batch) for i in (1,2)]
    vl=loader(e9.dataset(val),1)
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    if a.preflight:
        x0,p0,y0=next(iter(tl));x1,p1,y1=next(iter(al[0]))
        if not torch.equal(y0,y1):raise RuntimeError("Augmented row order mismatch")
        g0,f0=e9.encode(model,x0,p0,device,a.extract_batch)
        g1,f1=e9.encode(model,x1,p1,device,a.extract_batch)
        with torch.no_grad():
            b0=base(g0.to(device));b1=base(g1.to(device))
        head.eval()
        n0=e9.normalized(f0,mean,std).to(device)
        n1=e9.normalized(f1,mean,std).to(device)
        with torch.no_grad():torch.testing.assert_close(head(n0),control(n0),rtol=0,atol=0)
        head.train()
        loss,*_=paired_loss(b0+head(n0),b1+head(n1),y0.to(device),[],torch)
        loss.backward()
        if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters()):
            raise RuntimeError("Nonfinite or missing head gradient")
        if any(v.grad is not None for v in model.parameters()):raise RuntimeError("Backbone not frozen")
        print("[PASS] Exact E8/E9 source checkpoints, augmentation geometry, matching row labels, finite gradients")
        print("Status: preflight passed; no files written")
        return
    out=Path("checkpoints/severity_phase2/e13_scene_augmentation")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    cfg={"experiment":"E13","manifest_sha256":e9.MANIFEST_SHA,"parent_e3_sha256":EXPECTED_SOURCE_HASH,
         "e8_sha256":e10.E8_SHA,"e9_sha256":e10.E9_SHA,
         "e8_checkpoint":str(a.e8_checkpoint.resolve()),"e9_checkpoint":str(a.e9_checkpoint.resolve()),
         "epochs_fixed":EPOCHS,"device":a.device,"torch_version":str(torch.__version__),
         "extract_batch":a.extract_batch,"head_batch":a.head_batch,"seed":SEED,
         "learning_rate":LEARNING_RATE,"rank_weight":RANK_WEIGHT,"consistency_weight":CONSISTENCY_WEIGHT,
         "weight_decay":.01,"patch_center_jitter_max":.12,"augmentation_variants":2,
         "backbone_frozen":True,"e8_head_frozen":True,"e9_normalization_frozen":True,
         "validation_augmentation":False,"validation_used_for_epoch_selection":False,
         "dataset_labels_changed":False,"independent_test_validated":False}
    write_json(out/"config.json",cfg)
    print("Output:",out,flush=True)
    vx,vbase,vy=e9.cache(model,base,vl,device,a.extract_batch,"validation")
    control_logits=reproduce_control(control,vx,vbase,mean,std,device,torch)
    baseline=e9.evaluate(control_logits,vy,val)
    write_json(out/"baseline.json",baseline)
    if baseline["confusion_matrix"]!=e10.E9_MATRIX:raise RuntimeError("E9 parity failed; send baseline and config")
    print("Verified E9 baseline:",baseline["accuracy"],flush=True)
    tx,tbase,ty=e9.cache(model,base,tl,device,a.extract_batch,"train original")
    train_views=[]
    for i,dl in enumerate(al,1):
        ax,ab,ay=e9.cache(model,base,dl,device,a.extract_batch,f"train variant {i}")
        if not torch.equal(ay,ty):raise RuntimeError("Augmented feature row order mismatch")
        train_views.append((e9.normalized(ax,mean,std),ab))
    if ty.tolist()!=[r["label"] for r in train] or vy.tolist()!=[r["label"] for r in val]:
        raise RuntimeError("Manifest order mismatch")
    T=e9.normalized(tx,mean,std)
    V=e9.normalized(vx,mean,std)
    del model,base,control,tl,al,vl,ax,ab,ay,tx,vx
    if device.type=="cuda":torch.cuda.empty_cache()
    set_seed(SEED)
    opt=torch.optim.AdamW(head.parameters(),lr=LEARNING_RATE,weight_decay=.01)
    history=[]
    for epoch in range(1,EPOCHS+1):
        head.train()
        A,abase=train_views[(epoch-1)%2]
        totals=[0.]*4;seen=0;pair_count=0
        for ids in e9.scene_batches(train,a.head_batch,SEED+epoch):
            opt.zero_grad(set_to_none=True)
            orig=tbase[ids].to(device)+head(T[ids].to(device))
            aug=abase[ids].to(device)+head(A[ids].to(device))
            pairs=e9.ranking_pairs(train,ids,groups)
            losses=paired_loss(orig,aug,ty[ids].to(device),pairs,torch)
            loss=losses[0]
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            seen+=len(ids);pair_count+=len(pairs)
            for i,x in enumerate(losses):totals[i]+=float(x.detach())*len(ids)
        if seen!=3100 or pair_count!=4530:raise RuntimeError("Training coverage mismatch")
        entry={"epoch":epoch,"augmentation_variant":(epoch-1)%2+1,"original_rows":seen,
               "augmented_rows":seen,"scene_pairs_per_view":pair_count,
               **dict(zip(("train_loss","train_ce","train_rank","train_consistency_js"),[x/seen for x in totals]))}
        history.append(entry);write_json(out/"history.json",history)
        print(f"Epoch {epoch:02}/{EPOCHS} | loss={entry['train_loss']:.5f} | CE={entry['train_ce']:.5f} | JS={entry['train_consistency_js']:.5f}",flush=True)
    # Fixed, predeclared final epoch only; validation is not used for early stopping.
    head.eval()
    with torch.no_grad():logits=vbase+torch.cat([head(row[None].to(device)).cpu() for row in V])
    m=e9.evaluate(logits,vy,val)
    atomic_save_checkpoint(out/"candidate.pt",{"experiment_type":"phase2_e13_scene_augmentation_candidate",
        "epoch":EPOCHS,"classes":list(e9.CLASSES),"residual_state_dict":{k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
        "feature_mean":mean,"feature_std":std,"e8_checkpoint_sha256":e10.E8_SHA,"config":cfg,"validation_metrics":m})
    e10.prediction_csv(out/"validation_predictions.csv",val,logits)
    improved=e9.metric_key(m)>e9.metric_key(baseline)
    report={"status":"completed","experiment":"E13","baseline_e9":baseline,"candidate_epoch":EPOCHS,
            "candidate_validation_metrics":m,"beats_e9":improved,"target_75_percent_met_on_validation":m["accuracy"]>=.75,
            "heavy_recall_not_below_e3":m["confusion_matrix"][3][3]>=65,
            "rainy_bypass_not_above_e3":m["rainy_predicted_no_rain"]<=14,
            "recommended_for_further_evaluation":improved and m["confusion_matrix"][3][3]>=65 and m["rainy_predicted_no_rain"]<=14,
            "independent_test_validated":False,"deployment_changed":False,
            "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else None}
    write_json(out/"summary.json",report)
    print(f"Status: completed | E9: {baseline['accuracy']:.2%} | E13: {m['accuracy']:.2%} | output: {out}",flush=True)


if __name__=="__main__":
    main()

"""E10: native rain texture features and training-only clean-pair auxiliary supervision."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from vision.severity_phase2 import local_ordinal_e9 as e9

E8_SHA = "4a9fc7f02c339117ab7a93e5d1efdb384ce62bf5a057501e899db79da8bcee86"
E9_SHA = "db6848c8cba1f55f39942ec31be725ae4db5c1a0ef6a7d71321e7ffcbf3f9f36"
E9_PATH = Path("checkpoints/severity_phase2/e9_local_ordinal/20261225_150712_918512/local_ordinal/best.pt")
E9_MATRIX = [[106,2,1,1],[4,89,9,8],[2,33,49,26],[2,25,20,63]]
TEXTURE_DIM = 120
INPUT_DIM = 1728 + TEXTURE_DIM
CANDIDATES = {"texture_ce": 0.0, "texture_proxy": 0.35}
MEAN = (.485,.456,.406)
STD = (.229,.224,.225)


def reference_plan(raw_rows):
    """Match only verified complete training groups to their No Rain source."""
    groups=defaultdict(list)
    for i,r in enumerate(raw_rows):
        if r["split"]!="train":
            raise ValueError("Reference planning accepts training rows only")
        groups[r["scene_group_id"]].append((i,r))
    plan={}
    for entries in groups.values():
        if sorted(int(r["label_index"]) for _,r in entries)!=[0,1,2,3]:
            continue
        by_rank={int(r["label_index"]):(i,r) for i,r in entries}
        clean=by_rank[0][1]; light=by_rank[1][1]
        med=by_rank[2][1]; heavy=by_rank[3][1]
        path=clean["image_path"]
        if (not path or clean["clean_path"]!=path or med["clean_path"]!=path or heavy["clean_path"]!=path
            or light["image_id"]!=heavy["image_id"]
            or len({(r["width"],r["height"]) for _,r in entries})!=1):
            raise RuntimeError(f"Ambiguous clean reference for {clean['scene_group_id']}")
        p=Path(path)
        if p.is_absolute() or ".." in p.parts:
            raise RuntimeError("Unsafe reference path")
        for i,_ in entries:plan[i]=Path("datasets")/p
    return plan


def train_references(manifest, train):
    with Path(manifest).open(encoding="utf-8-sig",newline="") as f:
        # Validation clean paths are not used.
        raw=[r for r in csv.DictReader(f) if r["split"]=="train"]
    if len(raw)!=len(train) or any(Path("datasets")/Path(r["image_path"])!=t["path"] or
        int(r["label_index"])!=t["label"] or r["scene_group_id"]!=t["group"]
        for r,t in zip(raw,train)):
        raise RuntimeError("Reference/feature row order mismatch")
    refs=reference_plan(raw)
    if len(refs)!=3020 or len(set(refs.values()))!=755:
        raise RuntimeError("Expected 755 unambiguous training reference groups")
    if any(not p.is_file() for p in refs.values()):
        raise RuntimeError("Missing training clean reference")
    return refs


def patch_residual_proxy(normalized_patches, reference, size):
    """Training target only: log(1 + mean absolute RGB residual in 8-bit units)."""
    import numpy as np
    from PIL import Image
    mean=np.asarray(MEAN,dtype=np.float32).reshape(1,3,1,1)
    std=np.asarray(STD,dtype=np.float32).reshape(1,3,1,1)
    rainy=np.clip(normalized_patches.numpy()*std+mean,0,1)
    with Image.open(reference) as source:
        im=source.convert("RGB")
        if im.size!=size:raise RuntimeError(f"Reference geometry changed: {reference}")
        values=[]
        for box in e9.patch_boxes(*size):
            patch=im.crop(box)
            if patch.size!=(224,224):patch=patch.resize((224,224),Image.Resampling.BILINEAR)
            values.append(np.asarray(patch,dtype=np.float32).transpose(2,0,1)/255)
    clean=np.stack(values)
    residual=float(np.abs(rainy-clean).mean())
    return math.log1p(255*residual)


def views_dataset(rows, refs=None):
    import torch
    base=e9.dataset(rows)
    class Dataset(torch.utils.data.Dataset):
        def __len__(self):return len(rows)
        def __getitem__(self,i):
            g,p,y=base[i]
            present=refs is not None and i in refs
            t=patch_residual_proxy(p,refs[i],(rows[i]["width"],rows[i]["height"])) if present else 0.
            return g,p,y,t,present
    return Dataset()


def texture_stats(patches):
    """Single-image native-patch directional texture; never takes a clean reference."""
    import torch
    import torch.nn.functional as F
    b=patches.shape[0]
    if patches.ndim!=5 or patches.shape[1:]!=(4,3,224,224):
        raise ValueError("Unexpected patch shape")
    x=patches.flatten(0,1)
    mean=x.new_tensor(MEAN).view(1,3,1,1)
    std=x.new_tensor(STD).view(1,3,1,1)
    rgb=(x*std+mean).clamp(0,1)
    lum=.299*rgb[:,0]+.587*rgb[:,1]+.114*rgb[:,2]
    def stats(d):
        a=d.abs()
        return [a.mean((1,2)),(d.square().mean((1,2))).sqrt(),(a>.04).to(a.dtype).mean((1,2))]
    features=[]
    for k in (1,2,4,8):
        features.extend(stats(lum[:,:,k:]-lum[:,:,:-k]))
        features.extend(stats(lum[:,k:,:]-lum[:,:-k,:]))
        features.extend(stats(lum[:,k:,k:]-lum[:,:-k,:-k]))
        features.extend(stats(lum[:,k:,:-k]-lum[:,:-k,k:]))
    for k in (3,7,15):
        smooth=F.avg_pool2d(lum[:,None],k,stride=1,padding=k//2,count_include_pad=False)[:,0]
        features.extend(stats(lum-smooth))
    features.extend([lum.mean((1,2)),lum.std((1,2),unbiased=False),
                     (rgb.max(1).values-rgb.min(1).values).mean((1,2))])
    f=torch.stack(features,dim=1).reshape(b,4,60)
    pooled=torch.cat([f.mean(1),f.std(1,unbiased=False)],dim=1)
    if pooled.shape!=(b,TEXTURE_DIM) or not torch.isfinite(pooled).all():
        raise RuntimeError("Invalid texture features")
    return pooled


def cache(model,head,loader,device,chunk,split):
    import torch
    features=[];textures=[];bases=[];ys=[];proxy=[];masks=[]
    model.eval();head.eval()
    with torch.no_grad():
        for i,(g,p,y,z,mask) in enumerate(loader,1):
            glob,x=e9.encode(model,g,p,device,chunk)
            feat=texture_stats(p.to(device)).cpu()
            l=head(glob.to(device)).cpu()
            features.append(x);textures.append(feat);bases.append(l)
            ys.append(y.cpu());proxy.append(z.float().cpu());masks.append(mask.cpu())
            if i%100==0 or i==len(loader):
                print(f"E10 {split} cache: {i}/{len(loader)} batches",flush=True)
    return tuple(torch.cat(t) for t in (features,textures,bases,ys,proxy,masks))


def make_head(torch):
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared=torch.nn.Sequential(torch.nn.Linear(INPUT_DIM,128),torch.nn.ReLU(),
                                            torch.nn.Dropout(.40))
            self.correction=torch.nn.Linear(128,4)
            self.proxy=torch.nn.Linear(128,1)
            torch.nn.init.zeros_(self.correction.weight)
            torch.nn.init.zeros_(self.correction.bias)
        def forward(self,x):
            h=self.shared(x)
            return self.correction(h),self.proxy(h).squeeze(1)
    return Head()


def load_control(path,device,torch):
    if e9.file_hash(path)!=E9_SHA:
        raise RuntimeError("Expected exact uploaded E9 ordinal epoch 19 checkpoint")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if (ck.get("experiment_type")!="phase2_e9_local_ordinal_candidate" or ck.get("epoch")!=19 or
        ck.get("classes")!=list(e9.CLASSES) or ck.get("e8_checkpoint_sha256")!=E8_SHA or
        ck["validation_metrics"]["confusion_matrix"]!=E9_MATRIX):
        raise RuntimeError("E9 control metadata mismatch")
    head=e9.make_residual(torch)
    head.load_state_dict(ck["residual_state_dict"],strict=True)
    head.to(device).eval().requires_grad_(False)
    mean,std=ck["feature_mean"],ck["feature_std"]
    if (mean.shape!=(1728,) or std.shape!=(1728,) or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or (std<=0).any()):
        raise RuntimeError("Invalid E9 feature normalization")
    return head,mean,std


def prediction_csv(path,rows,logits):
    probs=logits.softmax(1)
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["image_path","scene_group_id","actual","predicted","prob_no_rain","prob_light","prob_medium","prob_heavy"])
        for row,prob in zip(rows,probs.tolist()):
            pred=max(range(4),key=lambda i:prob[i])
            w.writerow([str(row["path"]),row["group"],e9.CLASSES[row["label"]],e9.CLASSES[pred],*prob])


def predict(head,X,base,device):
    import torch
    head.eval()
    with torch.no_grad():
        return base+torch.cat([head(x[None].to(device))[0].cpu() for x in X])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true");mode.add_argument("--execute",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--e8-checkpoint",type=Path,default=e9.E8_PATH)
    p.add_argument("--e9-checkpoint",type=Path,default=E9_PATH)
    p.add_argument("--extract-batch",type=int,default=4)
    p.add_argument("--head-batch",type=int,default=32)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--patience",type=int,default=7)
    a=p.parse_args()
    if not 1<=a.extract_batch<=8 or a.head_batch<8 or min(a.epochs,a.patience)<1:
        p.error("Use extract batch 1..8, head batch >=8 and positive epoch/patience")
    import copy
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from vision.severity_phase2.dataset import CLASS_NAMES,DEFAULT_MANIFEST
    from vision.severity_phase2.cache_finetuned_features import load_finetuned_model,EXPECTED_SOURCE_HASH
    from vision.severity_phase2.train import set_seed,write_json,atomic_save_checkpoint
    d=torch.device(a.device)
    if d.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if tuple(CLASS_NAMES)!=e9.CLASSES:raise RuntimeError("Class order mismatch")
    set_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    train,val=e9.read_manifest(DEFAULT_MANIFEST)
    refs=train_references(DEFAULT_MANIFEST,train)
    model,source=load_finetuned_model(d)
    model.eval().requires_grad_(False)
    if e9.file_hash(a.e8_checkpoint)!=E8_SHA:
        raise RuntimeError("Expected exact E8 detail checkpoint used by E9")
    artifact=torch.load(a.e8_checkpoint,map_location="cpu",weights_only=True)
    e9.validate_parent(artifact,model,source["source_checkpoint_sha256"],CLASS_NAMES,torch)
    base=copy.deepcopy(model.model.classifier).to(d)
    base.load_state_dict(artifact["classifier_state_dict"],strict=True)
    base.eval().requires_grad_(False)
    del artifact
    control,control_mean,control_std=load_control(a.e9_checkpoint,d,torch)
    train_data=views_dataset(train,refs)
    val_data=views_dataset(val) # no validation reference is opened
    tl=DataLoader(train_data,batch_size=a.extract_batch,shuffle=False,num_workers=0)
    vl=DataLoader(val_data,batch_size=1,shuffle=False,num_workers=0)
    print("E10 | train:",len(train),"| val:",len(val),"| train proxy labels:",len(refs),flush=True)
    if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
    if a.preflight:
        g,p,y,z,mask=next(iter(tl))
        glob,x=e9.encode(model,g,p,d,a.extract_batch)
        tex=texture_stats(p.to(d)).cpu()
        h=make_head(torch).to(d)
        with torch.no_grad():b=base(glob.to(d))
        correction,proxy=h(torch.cat((x,tex),1).to(d))
        torch.testing.assert_close(b,b+correction,rtol=0,atol=0)
        if not mask.any():
            # Exercise one verified reference even if the initial rows are incomplete.
            _,_,_,target,present=train_data[next(iter(refs))]
            if not present or not math.isfinite(target):raise RuntimeError("Proxy preflight failed")
        mask=mask.to(d)
        aux=F.smooth_l1_loss(proxy[mask],z.float().to(d)[mask]) if mask.any() else proxy.sum()*0
        loss=F.cross_entropy(b+correction,y.to(d),label_smoothing=.05)+.35*aux
        loss.backward()
        if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in h.parameters()):
            raise RuntimeError("Missing or invalid head gradients")
        print("[PASS] Exact E8/E9 checkpoints, training pair plan, texture shape, finite gradients")
        print("Status: preflight passed; no files written")
        return
    out=Path("checkpoints/severity_phase2/e10_texture_proxy")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    config={"experiment":"E10","manifest_sha256":e9.MANIFEST_SHA,"parent_e3_sha256":EXPECTED_SOURCE_HASH,
        "e8_checkpoint":str(a.e8_checkpoint.resolve()),"e8_sha256":E8_SHA,
        "e9_checkpoint":str(a.e9_checkpoint.resolve()),"e9_sha256":E9_SHA,
        "device":a.device,"torch_version":str(torch.__version__),"extract_batch":a.extract_batch,
        "head_batch":a.head_batch,"epochs":a.epochs,"patience":a.patience,"seed":42,
        "texture_dim":TEXTURE_DIM,"feature_dim":INPUT_DIM,"train_reference_rows":len(refs),
        "train_reference_groups":755,"candidates":CANDIDATES,"lr":.0004,"weight_decay":.01,
        "label_smoothing":.05,"dropout":.4,"proxy_target":"log(1+255*MAE of aligned native RGB crops)",
        "validation_reference_access":False,"backbone_frozen":True,"e8_head_frozen":True}
    write_json(out/"config.json",config);print("Output:",out,flush=True)
    vx,vt,vbase,vy,vz,vm=cache(model,base,vl,d,a.extract_batch,"validation")
    if vm.any():raise RuntimeError("Validation received reference targets")
    e8_metrics=e9.evaluate(vbase,vy,val)
    with torch.no_grad():
        cn=e9.normalized(vx,control_mean,control_std)
        c_logits=vbase+torch.cat([control(x[None].to(d)).cpu() for x in cn])
    e9_metrics=e9.evaluate(c_logits,vy,val)
    write_json(out/"baseline.json",{"e8":e8_metrics,"e9":e9_metrics})
    if e8_metrics["confusion_matrix"]!=e9.E8_MATRIX or e9_metrics["confusion_matrix"]!=E9_MATRIX:
        raise RuntimeError("E8/E9 validation parity failed; send baseline.json and config.json")
    prediction_csv(out/"e9_control_predictions.csv",val,c_logits)
    print("Verified E9 control accuracy:",e9_metrics["accuracy"],flush=True)
    tx,tt,tbase,ty,tz,tm=cache(model,base,tl,d,a.extract_batch,"train")
    if ty.tolist()!=[r["label"] for r in train] or vy.tolist()!=[r["label"] for r in val]:
        raise RuntimeError("Feature/manifest order mismatch")
    if tm.dtype!=torch.bool or tm.sum().item()!=3020 or not torch.isfinite(tz).all():
        raise RuntimeError("Invalid proxy targets")
    X=torch.cat([tx,tt],1);V=torch.cat([vx,vt],1)
    mean,std=e9.train_normalization(X)
    X=e9.normalized(X,mean,std);V=e9.normalized(V,mean,std)
    zmean=tz[tm].mean();zstd=tz[tm].std(unbiased=False).clamp_min(.001)
    proxy=(tz-zmean)/zstd
    target_report={"count":int(tm.sum()),"mean":float(zmean),"std":float(zstd),
                   "by_class":{c:{"count":int((tm&(ty==i)).sum()),
                    "mean_log_patch_residual":float(tz[tm&(ty==i)].mean())} for i,c in enumerate(e9.CLASSES)}}
    write_json(out/"proxy_targets.json",target_report)
    del model,base,control,tl,vl,train_data,val_data,tx,tt,vx,vt
    if d.type=="cuda":torch.cuda.empty_cache()
    results=[]
    for name,weight in CANDIDATES.items():
        set_seed(42)
        h=make_head(torch).to(d);opt=torch.optim.AdamW(h.parameters(),lr=.0004,weight_decay=.01)
        folder=out/name;folder.mkdir()
        best=e8_metrics;best_epoch=0;stale=0;history=[]
        def save(epoch,metrics,logits):
            atomic_save_checkpoint(folder/"best.pt",{"experiment_type":"phase2_e10_texture_proxy_candidate",
                "epoch":epoch,"classes":list(e9.CLASSES),"e8_sha256":E8_SHA,"config":config,
                "head_state_dict":{k:v.detach().cpu().clone() for k,v in h.state_dict().items()},
                "feature_mean":mean,"feature_std":std,"proxy_mean":zmean,"proxy_std":zstd,"validation_metrics":metrics})
            prediction_csv(folder/"validation_predictions.csv",val,logits)
        save(0,best,vbase)
        for epoch in range(1,a.epochs+1):
            h.train()
            seen=0;used=0;ce_total=aux_total=0.
            for ids in e9.scene_batches(train,a.head_batch,42+epoch):
                opt.zero_grad(set_to_none=True)
                c,z=h(X[ids].to(d));logits=tbase[ids].to(d)+c
                ce=F.cross_entropy(logits,ty[ids].to(d),label_smoothing=.05)
                mask=tm[ids].to(d)
                n=int(mask.sum())
                aux=F.smooth_l1_loss(z[mask],proxy[ids].to(d)[mask]) if n else z.sum()*0
                loss=ce+weight*aux
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(h.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                seen+=len(ids);used+=n;ce_total+=float(ce.detach())*len(ids);aux_total+=float(aux.detach())*n
            if seen!=3100 or used!=3020:raise RuntimeError("Training coverage mismatch")
            logits=predict(h,V,vbase,d);m=e9.evaluate(logits,vy,val)
            if e9.metric_key(m)>e9.metric_key(best):
                best,best_epoch,stale=m,epoch,0;save(epoch,m,logits)
            else:stale+=1
            entry={"epoch":epoch,"training_ce":ce_total/seen,"training_proxy_huber":aux_total/used,
                   "training_proxy_count":used,"validation":m}
            history.append(entry);write_json(folder/"history.json",history)
            print(f"{name} epoch {epoch:02} | acc {m['accuracy']:.2%} | F1 {m['macro_f1']:.4f} | "
                  f"Medium {m['confusion_matrix'][2][2]/110:.2%} | Heavy {m['confusion_matrix'][3][3]/110:.2%}",flush=True)
            if stale>=a.patience:break
        result={"name":name,"proxy_weight":weight,"best_epoch":best_epoch,"best_validation_metrics":best,
                "checkpoint":str(folder/"best.pt")}
        write_json(folder/"summary.json",result);results.append(result)
        del h,opt
    winner=max(results,key=lambda x:e9.metric_key(x["best_validation_metrics"]))
    m=winner["best_validation_metrics"]
    beats=e9.metric_key(m)>e9.metric_key(e9_metrics)
    overall=m if beats else e9_metrics
    report={"status":"completed","experiment":"E10","baseline_e8":e8_metrics,"baseline_e9":e9_metrics,
            "candidates":results,"best_new_candidate":winner["name"],"beats_e9":beats,
            "best_overall":"e10_"+winner["name"] if beats else "e9_control",
            "target_75_percent_met_on_validation":overall["accuracy"]>=.75,
            "heavy_recall_not_below_e3":overall["confusion_matrix"][3][3]>=65,
            "rainy_bypass_not_above_e3":overall["rainy_predicted_no_rain"]<=14,
            "independent_test_validated":False,"deployment_changed":False,
            "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated(d)/1024**2 if d.type=="cuda" else None}
    write_json(out/"comparison_summary.json",report)
    print("Status: completed | best overall:",report["best_overall"],"| accuracy:",overall["accuracy"],"| output:",out,flush=True)


if __name__=="__main__":
    main()

"""E16: fixed-epoch class-weighted mixed-domain training from the verified E9 checkpoint."""
import argparse
import copy
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from vision.severity_phase2 import local_ordinal_e9 as e9
from vision.severity_phase2 import texture_proxy_e10 as e10
from phase2_checks.audit_external_severity_e14 import CLASSES as SOURCE_FOLDERS, fingerprint
from phase2_checks.prepare_nmrd_e15 import checked_path

SEED=42
EPOCHS=15
LR=1e-4
WEIGHT_DECAY=.01
RANK_WEIGHT=.5
EXTERNAL_SMOOTHING=.05
TRAIN_SHA="ee58df863666eca830a4574ebce48ea4a43e9c01feecc1b20793ff13453cb79d"
HOLDOUT_SHA="380570a0c537f546d82f0c9ece6a428a04c75888a7d8a38436d19286ed5ab778"
PLAN_SHA="23df45f3886947ee97029488f38baebaa443c1374d0952e74c671db77130ec97"
NMRD_COUNTS={"No Rain":482,"Light":162,"Medium":130,"Heavy":132}
HOLDOUT_COUNTS={"No Rain":96,"Light":16,"Medium":32,"Heavy":15}
SOURCE_REVISION="3d95ea8d3af09bcb48cea07b84dcea398ecc7f3d"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def class_weights(labels):
    count=Counter(labels)
    if set(count)!=set(range(4)):raise ValueError("Expected all four classes")
    return [len(labels)/(4*count[k]) for k in range(4)]


def validate_partition_metadata(train, held, plan):
    if Counter(r["severity"] for r in train)!=NMRD_COUNTS or Counter(r["severity"] for r in held)!=HOLDOUT_COUNTS:
        raise RuntimeError("Unexpected approved E15 class counts")
    if len(plan)!=1310 or len({r["relative_path"] for r in plan})!=len(plan):
        raise RuntimeError("E15 plan identity mismatch")
    index={r["relative_path"]:r for r in plan}
    for subset,role in ((train,"candidate_train"),(held,"reserved_holdout")):
        if len({r["relative_path"] for r in subset})!=len(subset) or len({r["candidate_group_id"] for r in subset})!=len(subset):
            raise RuntimeError("Duplicate selected image or similarity component")
        if {r["relative_path"] for r in subset}!={r["relative_path"] for r in plan if r["partition"]==role}:
            raise RuntimeError("Selected image membership differs from E15 partition")
        for r in subset:
            if r["partition"]!=role or index[r["relative_path"]]!=r:
                raise RuntimeError("Partition metadata mismatch")
            p=Path(r["relative_path"])
            if len(p.parts)<2 or SOURCE_FOLDERS.get(p.parts[0])!=r["severity"]:
                raise RuntimeError("NMRD source label/path mismatch")
    for field in ("relative_path","candidate_group_id","pixel_sha256"):
        if {r[field] for r in train}&{r[field] for r in held}:
            raise RuntimeError(f"Training/holdout overlap: {field}")


def load_nmrd(root,run):
    report=json.loads((run/"summary.json").read_text(encoding="utf-8-sig"))
    if (report.get("status")!="provisional_plan_created" or report.get("finalized_manifest_sha256")!=e9.MANIFEST_SHA
        or report.get("source_revision")!=SOURCE_REVISION or report.get("cross_dataset_match_pairs")!=0
        or report.get("candidate_train_sha256")!=TRAIN_SHA or report.get("reserved_holdout_sha256")!=HOLDOUT_SHA):
        raise RuntimeError("Expected your exact E15 result")
    files=[run/"nmrd_candidate_train.csv",run/"nmrd_reserved_holdout.csv",run/"nmrd_partition_plan.csv"]
    if [e9.file_hash(p) for p in files]!=[TRAIN_SHA,HOLDOUT_SHA,PLAN_SHA]:
        raise RuntimeError("E15 partition fingerprint mismatch; do not regenerate the split")
    train,held,plan=map(read_csv,files)
    # Only holdout metadata is read; its image paths are never opened.
    validate_partition_metadata(train,held,plan)
    rows=[]
    for i,r in enumerate(train,1):
        path=checked_path(root,r["relative_path"])
        fp=fingerprint(path)
        if any(str(fp[k])!=r[k] for k in fp):
            raise RuntimeError(f"NMRD training image changed: {r['relative_path']}")
        rows.append({"path":path,"label":e9.CLASSES.index(r["severity"]),
                     "group":r["candidate_group_id"],"pixel_hash":r["pixel_sha256"],
                     "width":int(r["width"]),"height":int(r["height"])})
        if i%100==0 or i==len(train):print(f"NMRD train fingerprint verification {i}/{len(train)}",flush=True)
    return rows


def external_dataset(rows):
    """Canonical EXIF orientation, but otherwise identical E9 view extraction."""
    import torch
    from PIL import Image,ImageOps
    from torchvision.models import MobileNet_V3_Small_Weights
    from torchvision.transforms import functional as TF
    transform=MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms(crop_size=320,resize_size=366)
    class Views(torch.utils.data.Dataset):
        def __len__(self):return len(rows)
        def __getitem__(self,i):
            r=rows[i]
            with Image.open(r["path"]) as source:
                im=ImageOps.exif_transpose(source).convert("RGB")
                if im.size!=(r["width"],r["height"]):
                    raise RuntimeError(f"NMRD source geometry changed: {r['path']}")
                global_view=transform(im)
                patches=[]
                for box in e9.patch_boxes(*im.size):
                    patch=im.crop(box)
                    if patch.size!=(224,224):
                        patch=patch.resize((224,224),Image.Resampling.BILINEAR)
                    patches.append(TF.normalize(TF.to_tensor(patch),mean=transform.mean,std=transform.std))
            return global_view,torch.stack(patches),r["label"]
    return Views()


def external_batches(n,batch,seed):
    if n<1 or batch<1:raise ValueError("Invalid batch dimensions")
    ids=list(range(n))
    random.Random(seed).shuffle(ids)
    return [ids[i:i+batch] for i in range(0,n,batch)]


def schedule(real_batches,nmrd_batches,seed):
    jobs=[("realrain",x) for x in real_batches]+[("nmrd",x) for x in nmrd_batches]
    random.Random(seed).shuffle(jobs)
    return jobs


def weighted_ce(logits,y,weights):
    import torch.nn.functional as F
    per=F.cross_entropy(logits,y,reduction="none",label_smoothing=EXTERNAL_SMOOTHING)
    return (per*weights[y]).mean()


def logits_for(head,features,base,device,torch):
    head.eval()
    with torch.no_grad():
        return base+torch.cat([head(v[None].to(device)).cpu() for v in features])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--execute",action="store_true")
    p.add_argument("--confirm-nmrd-use",action="store_true",help="Use only after you have confirmed academic-use permission/terms")
    p.add_argument("--nmrd-root",required=True,type=Path)
    p.add_argument("--e15-run",required=True,type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--e8-checkpoint",type=Path,default=e9.E8_PATH)
    p.add_argument("--e9-checkpoint",type=Path,default=e10.E9_PATH)
    p.add_argument("--extract-batch",type=int,default=4)
    p.add_argument("--head-batch",type=int,default=32)
    a=p.parse_args()
    if not a.confirm_nmrd_use:p.error("Confirm NMRD academic-use authorization before model use; then pass --confirm-nmrd-use")
    if not 1<=a.extract_batch<=8 or a.head_batch<8:p.error("Use extract batch 1..8, head batch >=8")
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from vision.severity_phase2.cache_finetuned_features import load_finetuned_model,EXPECTED_SOURCE_HASH
    from vision.severity_phase2.dataset import CLASS_NAMES,DEFAULT_MANIFEST
    from vision.severity_phase2.train import set_seed,write_json,atomic_save_checkpoint
    d=torch.device(a.device)
    if d.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if tuple(CLASS_NAMES)!=e9.CLASSES:raise RuntimeError("Class order mismatch")
    set_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    train,val=e9.read_manifest(DEFAULT_MANIFEST)
    groups=e9.complete_groups(train)
    if len(groups)!=755 or len(e9.complete_groups(val))!=110:raise RuntimeError("Unexpected RealRain groups")
    new=load_nmrd(a.nmrd_root,a.e15_run)
    if {r["pixel_hash"] for r in new}&{r["pixel_hash"] for r in train+val}:
        raise RuntimeError("NMRD exact match in finalized RealRain manifest")
    weights=class_weights([r["label"] for r in new])
    w=torch.tensor(weights,dtype=torch.float32,device=d)
    model,source=load_finetuned_model(d)
    model.eval().requires_grad_(False)
    if e9.file_hash(a.e8_checkpoint)!=e10.E8_SHA:raise RuntimeError("Expected exact E8 parent")
    artifact=torch.load(a.e8_checkpoint,map_location="cpu",weights_only=True)
    e9.validate_parent(artifact,model,source["source_checkpoint_sha256"],CLASS_NAMES,torch)
    base=copy.deepcopy(model.model.classifier).to(d)
    base.load_state_dict(artifact["classifier_state_dict"],strict=True)
    base.eval().requires_grad_(False)
    del artifact
    control,mean,std=e10.load_control(a.e9_checkpoint,d,torch)
    head=copy.deepcopy(control).requires_grad_(True)
    def loader(data,batch):
        return DataLoader(data,batch_size=batch,shuffle=False,num_workers=0)
    tl=loader(e9.dataset(train),a.extract_batch)
    nl=loader(external_dataset(new),a.extract_batch)
    vl=loader(e9.dataset(val),1)
    print("E16 | RealRain train",len(train),"NMRD train",len(new),"RealRain val",len(val),flush=True)
    if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
    if a.preflight:
        g,p,y=next(iter(nl));gg,x=e9.encode(model,g,p,d,a.extract_batch)
        xn=e9.normalized(x,mean,std).to(d)
        with torch.no_grad():b=base(gg.to(d))
        head.eval()
        with torch.no_grad():torch.testing.assert_close(head(xn),control(xn),rtol=0,atol=0)
        head.train()
        loss=weighted_ce(b+head(xn),y.to(d),w)
        loss.backward()
        if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters()):
            raise RuntimeError("Nonfinite/missing trainable gradients")
        if any(v.grad is not None for v in model.parameters()):raise RuntimeError("Backbone not frozen")
        print("[PASS] Exact E15/E8/E9 inputs, NMRD feature shapes, weighted CE, finite gradients")
        print("Status: preflight passed; no files written")
        return
    out=Path("checkpoints/severity_phase2/e16_mixed_domain")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    cfg={"experiment":"E16","manifest_sha256":e9.MANIFEST_SHA,"parent_e3_checkpoint_sha256":EXPECTED_SOURCE_HASH,
         "e8_sha256":e10.E8_SHA,"e9_sha256":e10.E9_SHA,"nmrd_source_revision":SOURCE_REVISION,
         "nmrd_candidate_train_sha256":TRAIN_SHA,"nmrd_reserved_holdout_sha256":HOLDOUT_SHA,
         "nmrd_partition_plan_sha256":PLAN_SHA,"nmrd_root":str(a.nmrd_root.resolve()),
         "nmrd_use_authorization_user_attested":True,"dataset_license_independently_verified":False,
         "device":a.device,"torch_version":str(torch.__version__),"seed":SEED,"epochs_fixed":EPOCHS,
         "extract_batch":a.extract_batch,"head_batch":a.head_batch,"lr":LR,"weight_decay":WEIGHT_DECAY,
         "nmrd_label_smoothing":EXTERNAL_SMOOTHING,"nmrd_class_weights":dict(zip(e9.CLASSES,weights)),
         "realrain_rank_weight":RANK_WEIGHT,"combined_train_count":len(train)+len(new),
         "backbone_frozen":True,"global_head_frozen":True,"normalization_frozen":True,
         "nmrd_holdout_images_opened":False,"nmrd_holdout_used_for_selection":False,
         "validation_used_for_epoch_selection":False,"capture_session_ids_verified":False,
         "independent_test_validated":False}
    write_json(out/"config.json",cfg);print("Output:",out,flush=True)
    vx,vbase,vy=e9.cache(model,base,vl,d,a.extract_batch,"validation")
    V=e9.normalized(vx,mean,std)
    control_logits=logits_for(control,V,vbase,d,torch)
    baseline=e9.evaluate(control_logits,vy,val)
    write_json(out/"baseline.json",baseline)
    if baseline["confusion_matrix"]!=e10.E9_MATRIX:
        raise RuntimeError("E9 validation parity failed; send baseline.json and config.json")
    print("Verified E9 baseline:",baseline["accuracy"],flush=True)
    tx,tbase,ty=e9.cache(model,base,tl,d,a.extract_batch,"RealRain train")
    nx,nbase,ny=e9.cache(model,base,nl,d,a.extract_batch,"NMRD train")
    for ys,rows in ((ty,train),(ny,new),(vy,val)):
        if ys.tolist()!=[r["label"] for r in rows]:raise RuntimeError("Feature/manifest row order mismatch")
    T=e9.normalized(tx,mean,std);N=e9.normalized(nx,mean,std)
    del model,base,control,tl,nl,vl,tx,nx,vx
    if d.type=="cuda":torch.cuda.empty_cache()
    set_seed(SEED)
    opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    history=[]
    for epoch in range(1,EPOCHS+1):
        head.train()
        real_batches=list(e9.scene_batches(train,a.head_batch,SEED+epoch))
        ext_batches=external_batches(len(new),a.head_batch,SEED+1000+epoch)
        seen=Counter();real_ids=[];ext_ids=[];pair_count=0;real_ce=real_rank=ext_ce=0.
        for domain,ids in schedule(real_batches,ext_batches,SEED+2000+epoch):
            opt.zero_grad(set_to_none=True)
            if domain=="realrain":
                real_ids.extend(ids)
                l=tbase[ids].to(d)+head(T[ids].to(d));y=ty[ids].to(d)
                ce=F.cross_entropy(l,y)
                pairs=e9.ranking_pairs(train,ids,groups)
                rank=e9.ranking_loss(l,pairs,torch)
                loss=ce+RANK_WEIGHT*rank
                real_ce+=float(ce.detach())*len(ids);real_rank+=float(rank.detach())*len(ids)
                pair_count+=len(pairs)
            else:
                ext_ids.extend(ids)
                l=nbase[ids].to(d)+head(N[ids].to(d));y=ny[ids].to(d)
                loss=weighted_ce(l,y,w)
                ext_ce+=float(loss.detach())*len(ids)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step();seen[domain]+=len(ids)
        if sorted(real_ids)!=list(range(len(train))) or sorted(ext_ids)!=list(range(len(new))) or pair_count!=4530:
            raise RuntimeError("Training source coverage or rank pair mismatch")
        entry={"epoch":epoch,"realrain_seen":seen["realrain"],"nmrd_seen":seen["nmrd"],
               "realrain_pairs":pair_count,"train_realrain_ce":real_ce/seen["realrain"],
               "train_realrain_rank":real_rank/seen["realrain"],
               "train_nmrd_weighted_ce":ext_ce/seen["nmrd"]}
        history.append(entry);write_json(out/"history.json",history)
        print(f"Epoch {epoch:02}/{EPOCHS} | RealRain CE={entry['train_realrain_ce']:.5f} | NMRD weighted CE={entry['train_nmrd_weighted_ce']:.5f}",flush=True)
    logits=logits_for(head,V,vbase,d,torch)
    m=e9.evaluate(logits,vy,val)
    atomic_save_checkpoint(out/"candidate.pt",{"experiment_type":"phase2_e16_mixed_domain_candidate",
        "epoch":EPOCHS,"classes":list(e9.CLASSES),"e8_checkpoint_sha256":e10.E8_SHA,
        "residual_state_dict":{k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
        "feature_mean":mean,"feature_std":std,"config":cfg,"validation_metrics":m})
    e10.prediction_csv(out/"validation_predictions.csv",val,logits)
    improved=e9.metric_key(m)>e9.metric_key(baseline)
    report={"status":"completed","experiment":"E16","baseline_e9":baseline,"candidate_epoch":EPOCHS,
            "candidate_validation_metrics":m,"beats_e9":improved,
            "target_75_percent_met_on_validation":m["accuracy"]>=.75,
            "heavy_recall_not_below_e3":m["confusion_matrix"][3][3]>=65,
            "rainy_bypass_not_above_e3":m["rainy_predicted_no_rain"]<=14,
            "recommended_for_further_evaluation":improved and m["confusion_matrix"][3][3]>=65 and m["rainy_predicted_no_rain"]<=14,
            "nmrd_holdout_images_opened":False,"independent_test_validated":False,"deployment_changed":False,
            "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated(d)/1024**2 if d.type=="cuda" else None}
    write_json(out/"summary.json",report)
    print(f"Status: completed | E9: {baseline['accuracy']:.2%} | E16: {m['accuracy']:.2%} | output: {out}",flush=True)


if __name__=="__main__":main()

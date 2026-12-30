"""E18: fixed equal-probability ensemble of E17 ImageNet-only backbones."""
import argparse
import csv
import json
import math
from pathlib import Path
from datetime import datetime

from vision.severity_phase2 import local_ordinal_e9 as e9
from vision.severity_phase2 import backbone_screen_e17 as e17

E17_FILES = {
    "summary.json": "53078bb9bdf5f8b96aedb604201aad2efe26c67ad4c77f01e625c49f61934430",
    "config.json": "5bbcdb9013b98b593398b39bf1ad3d74ab6cc4aea6948eeb5ebeb3f0750f9b22",
    "oof_predictions.csv": "70bfe62e92b343ed6cb8e74d465d9306b50522e26cace84243df8107a7f1820f",
}
WEIGHTS = {
    "small": "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f",
    "large": "8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04",
}
BASELINE_E9 = {
    "correct_predictions": 307,
    "total_images": 440,
    "accuracy": 307/440,
    "macro_f1": 0.6894937519937521,
    "confusion_matrix": [[106,2,1,1],[4,89,9,8],[2,33,49,26],[2,25,20,63]],
    "rainy_predicted_no_rain": 8,
    "heavy_underestimation": 47,
}
EOOF_MATRIX = [[760,8,4,2],[11,576,86,109],[12,151,395,204],[8,131,169,474]]
# Predeclared before E18 opens any of the original validation pixels.
MIN_CORRECT = 316  # >= 2 percentage points above E9
MIN_HEAVY = 65     # E3 historical Heavy correct out of 110


def average_probabilities(a, b):
    """Pure helper used for the exact E17 CSV reanalysis."""
    if len(a) != 4 or len(b) != 4:
        raise ValueError("Expected four class probabilities")
    for p in (a,b):
        if any(not math.isfinite(v) or v < 0 or v > 1 for v in p) or abs(sum(p)-1) > 1e-5:
            raise ValueError("Invalid probabilities")
    return [(x+y)/2 for x,y in zip(a,b)]


def verify_e17(run):
    for name, expected in E17_FILES.items():
        if e9.file_hash(run/name) != expected:
            raise RuntimeError(f"Unexpected E17 artifact hash: {name}; use the original completed E17 run")
    with (run/"oof_predictions.csv").open(newline="",encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 3100 or len({r["image_path"] for r in rows}) != 3100:
        raise RuntimeError("Invalid E17 OOF rows")
    matrix = [[0]*4 for _ in range(4)]
    for row in rows:
        y = e9.CLASSES.index(row["actual"])
        probs = [[float(row[name+"_prob_"+c.lower().replace(" ","_")]) for c in e9.CLASSES]
                 for name in e17.MODELS]
        p = average_probabilities(*probs)
        matrix[y][max(range(4), key=p.__getitem__)] += 1
    if matrix != EOOF_MATRIX:
        raise RuntimeError("E17 equal ensemble reanalysis mismatch")
    return {"correct_predictions":sum(matrix[i][i] for i in range(4)),
            "accuracy":sum(matrix[i][i] for i in range(4))/3100,
            "confusion_matrix":matrix,
            "exploratory_only":True}


def decision(metrics):
    checks = {
        "accuracy_gain_at_least_2_percentage_points_vs_e9":metrics["correct_predictions"]>=MIN_CORRECT,
        "macro_f1_gain_at_least_1_percentage_point_vs_e9":metrics["macro_f1"]>=BASELINE_E9["macro_f1"]+.01-1e-12,
        "heavy_correct_at_least_e3":metrics["confusion_matrix"][3][3]>=MIN_HEAVY,
        "rainy_bypass_not_above_e9":metrics["rainy_predicted_no_rain"]<=BASELINE_E9["rainy_predicted_no_rain"],
    }
    return {"checks":checks, "recommend_separate_further_evaluation":all(checks.values()),
            "target_75_percent_on_development_validation":metrics["correct_predictions"]>=330}


def checked_backbone(name, device, torch):
    model, w = e17.make_backbone(name, device)
    path = Path(torch.hub.get_dir())/"checkpoints"/w.url.rsplit("/",1)[-1]
    if not path.is_file() or e9.file_hash(path)!=WEIGHTS[name]:
        raise RuntimeError(f"Official pretrained weight mismatch: {name}")
    return model


def cache_features(model, loader, device, batch, dim, label, torch):
    features, labels = [], []
    for i,(g,p,y) in enumerate(loader,1):
        features.append(e17.encode(model,g,p,device,batch,dim,torch))
        labels.append(y.cpu())
        if i%100==0 or i==len(loader):
            print(f"{label}: {i}/{len(loader)} batches",flush=True)
    return torch.cat(features),torch.cat(labels)


def fit_head(X, y, rows, name, device, torch, set_seed):
    import torch.nn.functional as F
    mean,std = e9.train_normalization(X)
    T = e9.normalized(X,mean,std)
    groups = e9.complete_groups(rows)
    if len(groups)!=755:
        raise RuntimeError("Unexpected complete training scenes")
    set_seed(e17.SEED)
    head = e17.make_head(X.shape[1],torch).to(device)
    opt = torch.optim.AdamW(head.parameters(),lr=e17.LR,weight_decay=e17.WEIGHT_DECAY)
    history=[]
    for epoch in range(1,e17.EPOCHS+1):
        head.train()
        used=[]; pairs_seen=0; ce_total=rank_total=0.
        for ids in e9.scene_batches(rows,e17.HEAD_BATCH,e17.SEED+epoch):
            opt.zero_grad(set_to_none=True)
            logits=head(T[ids].to(device))
            ce=F.cross_entropy(logits,y[ids].to(device))
            pairs=e9.ranking_pairs(rows,ids,groups)
            rank=e9.ranking_loss(logits,pairs,torch)
            loss=ce+e17.RANK_WEIGHT*rank
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            used.extend(ids);pairs_seen+=len(pairs)
            ce_total+=float(ce.detach())*len(ids);rank_total+=float(rank.detach())*len(ids)
        if sorted(used)!=list(range(len(rows))) or pairs_seen!=len(groups)*6:
            raise RuntimeError("Training coverage or ranking pairs mismatch")
        history.append({"epoch":epoch,"fit_rows_seen":len(used),"ranking_pairs":pairs_seen,
                        "train_ce":ce_total/len(rows),"train_rank":rank_total/len(rows)})
        if epoch==1 or epoch%5==0:
            print(f"{name} epoch {epoch}/{e17.EPOCHS} | train CE {ce_total/len(rows):.5f}",flush=True)
    head.eval().requires_grad_(False)
    return {"head_state_dict":{k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
            "feature_mean":mean.cpu(),"feature_std":std.cpu(),
            "feature_dim":X.shape[1],"weight_sha256":WEIGHTS[name]}, history


def predict(X, entry, device, torch):
    head=e17.make_head(entry["feature_dim"],torch).to(device)
    head.load_state_dict(entry["head_state_dict"],strict=True)
    head.eval().requires_grad_(False)
    T=e9.normalized(X,entry["feature_mean"],entry["feature_std"])
    with torch.no_grad():
        logits=torch.cat([head(x[None].to(device)).cpu() for x in T])
    if not torch.isfinite(logits).all():raise RuntimeError("Nonfinite predictions")
    return logits


def write_predictions(path, rows, all_probs):
    names=("small","large","ensemble")
    fields=["image_path","scene_group_id","actual"]
    for name in names:
        fields.extend([name+"_predicted"]+[name+"_prob_"+c.lower().replace(" ","_") for c in e9.CLASSES])
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for i,r in enumerate(rows):
            rec={"image_path":str(r["path"]),"scene_group_id":r["group"],"actual":e9.CLASSES[r["label"]]}
            for name in names:
                p=all_probs[name][i]
                rec[name+"_predicted"]=e9.CLASSES[int(p.argmax())]
                rec.update({name+"_prob_"+c.lower().replace(" ","_"):v for c,v in zip(e9.CLASSES,p.tolist())})
            writer.writerow(rec)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--execute",action="store_true")
    p.add_argument("--e17-run",required=True,type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--extract-batch",type=int,default=2)
    a=p.parse_args()
    if not 1<=a.extract_batch<=4:p.error("Use extraction batch 1..4")
    evidence=verify_e17(a.e17_run)
    import torch
    import torchvision
    from torch.utils.data import DataLoader
    from vision.severity_phase2.dataset import CLASS_NAMES,DEFAULT_MANIFEST
    from vision.severity_phase2.train import set_seed,write_json,atomic_save_checkpoint
    d=torch.device(a.device)
    if d.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if tuple(CLASS_NAMES)!=e9.CLASSES:raise RuntimeError("Class order mismatch")
    set_seed(e17.SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    train,val=e9.read_manifest(DEFAULT_MANIFEST)
    if (len(train),len(val))!=(3100,440) or len(e9.complete_groups(val))!=110:
        raise RuntimeError("Unexpected finalized manifest")
    tl=DataLoader(e17.make_dataset(train),batch_size=a.extract_batch,shuffle=False,num_workers=0)
    print("E18 | exact E17 OOF ensemble:",evidence["accuracy"],"| full train:",len(train),flush=True)
    if a.preflight:
        g,p,y=next(iter(tl))
        for name,dim in e17.MODELS.items():
            model=checked_backbone(name,d,torch)
            x=e17.encode(model,g,p,d,a.extract_batch,dim,torch)
            head=e17.make_head(dim*3,torch).to(d)
            loss=torch.nn.functional.cross_entropy(head(x.to(d)),y.to(d))
            loss.backward()
            if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters()):
                raise RuntimeError("Nonfinite or missing gradients")
            if any(v.grad is not None for v in model.parameters()):raise RuntimeError("Backbone must be frozen")
            print(f"[PASS] {name} verified weights | {tuple(x.shape)} | finite gradients",flush=True)
            del model,head,x,loss
            if d.type=="cuda":torch.cuda.empty_cache()
        print("Status: preflight passed; no validation images opened and no files written",flush=True)
        return
    # Verify training data integrity before fitting. Original validation pixels are untouched.
    e17.verify_training_pixels(train)
    out=Path("checkpoints/severity_phase2/e18_ensemble")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("Output:",out,flush=True)
    config={"experiment":"E18","manifest_sha256":e9.MANIFEST_SHA,
            "e17_file_hashes":E17_FILES,"e17_exploratory_evidence":evidence,
            "backbone_weights_sha256":WEIGHTS,"classes":list(e9.CLASSES),
            "train_count":len(train),"development_validation_count":len(val),
            "frozen_imagenet_backbones":True,"model_weights": {"small":.5,"large":.5},
            "fusion":"arithmetic_mean_of_softmax_probabilities",
            "epochs_fixed":e17.EPOCHS,"seed":e17.SEED,"head_batch":e17.HEAD_BATCH,
            "extract_batch":a.extract_batch,"lr":e17.LR,"weight_decay":e17.WEIGHT_DECAY,
            "ranking_weight":e17.RANK_WEIGHT,"global_crop":320,"global_resize":366,
            "native_patch_size":224,"native_patches":4,"normalized_features_clamp":10,
            "device":a.device,"torch_version":str(torch.__version__),
            "torchvision_version":str(torchvision.__version__),
            "checkpoint_epoch_selected_on_validation":False,"advancement_decision_on_development_validation":True,"nmrd_pixels_opened":False}
    write_json(out/"config.json",config)
    trained={}; train_peaks={}
    for name,dim in e17.MODELS.items():
        if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
        model=checked_backbone(name,d,torch)
        X,Y=cache_features(model,tl,d,a.extract_batch,dim,name+" train features",torch)
        del model
        if d.type=="cuda":torch.cuda.empty_cache()
        if Y.tolist()!=[r["label"] for r in train]:raise RuntimeError("Training row order mismatch")
        entry,history=fit_head(X,Y,train,name,d,torch,set_seed)
        trained[name]=entry
        write_json(out/(name+"_history.json"),history)
        del X,Y
        train_peaks[name]=torch.cuda.max_memory_allocated(d)/1024**2 if d.type=="cuda" else None
        if d.type=="cuda":torch.cuda.empty_cache()
    # Both heads are now fixed. Save exactly one candidate before evaluating on validation.
    candidate=out/"candidate.pt"
    atomic_save_checkpoint(candidate,{"experiment_type":"phase2_e18_fixed_ensemble",
                                      "config":config,"models":trained,"classes":list(e9.CLASSES)})
    candidate_sha=e9.file_hash(candidate)
    print("Both frozen heads saved before validation:",candidate_sha,flush=True)
    # Verify the development validation pixels now, after the candidate is fixed.
    print("Verifying the development validation pixels; both heads are already frozen",flush=True)
    e17.verify_training_pixels(val)
    vl=DataLoader(e17.make_dataset(val),batch_size=1,shuffle=False,num_workers=0)
    probabilities={}; val_metrics={}; val_peaks={}
    for name,dim in e17.MODELS.items():
        if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
        model=checked_backbone(name,d,torch)
        X,Y=cache_features(model,vl,d,1,dim,name+" validation features",torch)
        del model
        if Y.tolist()!=[r["label"] for r in val]:raise RuntimeError("Validation row order mismatch")
        logits=predict(X,trained[name],d,torch)
        probabilities[name]=logits.softmax(1)
        val_metrics[name]=e9.evaluate(logits,Y,val)
        del X
        val_peaks[name]=torch.cuda.max_memory_allocated(d)/1024**2 if d.type=="cuda" else None
        if d.type=="cuda":torch.cuda.empty_cache()
    # Equal weighting is fixed: no threshold search, calibration, or model selection.
    probabilities["ensemble"]=(probabilities["small"]+probabilities["large"])/2
    p=probabilities["ensemble"]
    if not torch.isfinite(p).all() or not torch.allclose(p.sum(1),torch.ones(len(val)),atol=1e-6):
        raise RuntimeError("Invalid ensemble probabilities")
    val_metrics["ensemble"]=e9.evaluate(p.clamp_min(1e-30).log(),Y,val)
    write_predictions(out/"validation_predictions.csv",val,probabilities)
    report={"status":"completed","experiment":"E18","e9_baseline":BASELINE_E9,
            "e17_exploratory_oof":evidence,"validation_metrics":val_metrics,
            "decision":decision(val_metrics["ensemble"]),"candidate_sha256":candidate_sha,
            "candidate_frozen_before_validation":True,"validation_used_for_training_or_epoch_selection":False,
            "independent_test_validated":False,"nmrd_reserved_pixels_opened":False,
            "deployment_changed":False,"peak_train_allocated_mib":train_peaks,
            "peak_validation_allocated_mib":val_peaks}
    write_json(out/"summary.json",report)
    print(f"Status: completed | E18 ensemble {val_metrics['ensemble']['accuracy']:.2%} | output: {out}",flush=True)


if __name__=="__main__":
    main()

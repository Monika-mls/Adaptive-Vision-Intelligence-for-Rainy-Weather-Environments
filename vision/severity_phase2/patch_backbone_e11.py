"""E11: constrained patch-aware MobileNetV3 late-block fine-tuning with cached frozen activations."""
import argparse
import copy
from datetime import datetime
from pathlib import Path

from vision.severity_phase2 import local_ordinal_e9 as e9
from vision.severity_phase2 import texture_proxy_e10 as e10

CUT=9
SEED=42


def block_indices(n):
    if n!=13:raise RuntimeError("Expected 13 MobileNetV3 feature blocks")
    return list(range(CUT)),list(range(CUT,n))


def cache_bytes(rows,gshape,pshape,itemsize=4):
    from math import prod
    return rows*(prod(gshape)+prod(pshape))*itemsize


def load_components(a,device,torch):
    from vision.severity_phase2.cache_finetuned_features import load_finetuned_model
    from vision.severity_phase2.dataset import CLASS_NAMES
    model,source=load_finetuned_model(device)
    model.eval().requires_grad_(False)
    block_indices(len(model.model.features))
    if e9.file_hash(a.e8_checkpoint)!=e10.E8_SHA:
        raise RuntimeError("Expected exact E8 detail checkpoint")
    ck=torch.load(a.e8_checkpoint,map_location="cpu",weights_only=True)
    e9.validate_parent(ck,model,source["source_checkpoint_sha256"],CLASS_NAMES,torch)
    prefix=model.model.features[:CUT].eval().requires_grad_(False)
    tail=copy.deepcopy(model.model.features[CUT:]).to(device).eval()
    pool=model.model.avgpool.eval()
    base=copy.deepcopy(model.model.classifier).to(device)
    base.load_state_dict(ck["classifier_state_dict"],strict=True)
    base.eval().requires_grad_(False)
    head,mean,std=e10.load_control(a.e9_checkpoint,device,torch)
    head.requires_grad_(True)
    tail.requires_grad_(True)
    # Keep pretrained batch-normalization statistics AND affine weights fixed.
    for layer in tail.modules():
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
            layer.eval().requires_grad_(False)
    return prefix,tail,pool,base,head,mean,std,source


def prefix_batch(prefix,views,patches,device,chunk):
    import torch
    with torch.no_grad():
        g=prefix(views.to(device)).cpu()
        p=patches.flatten(0,1)
        f=torch.cat([prefix(x.to(device)).cpu() for x in p.split(chunk)],dim=0)
        f=f.reshape(len(views),4,*f.shape[1:])
    if len(g)!=len(f) or g.ndim!=4 or f.ndim!=5:
        raise RuntimeError("Unexpected frozen activation shapes")
    return g,f


def cache_prefix(prefix,loader,device,chunk,split):
    import torch
    N=len(loader.dataset)
    gs=ps=labels=None; offset=0
    prefix.eval()
    for i,(views,patches,y) in enumerate(loader,1):
        g,p=prefix_batch(prefix,views,patches,device,chunk)
        if gs is None:
            # Preserve FP32 values for exact E9 parity. Preallocate rather than doubling
            # memory by accumulating a list then concatenating large activations.
            gs=torch.empty((N,*g.shape[1:]),dtype=g.dtype)
            ps=torch.empty((N,*p.shape[1:]),dtype=p.dtype)
            labels=torch.empty(N,dtype=torch.long)
            print(f"{split} cache size: {cache_bytes(N,g.shape[1:],p.shape[1:],g.element_size())/2**20:.1f} MiB",flush=True)
        end=offset+len(y)
        gs[offset:end]=g;ps[offset:end]=p;labels[offset:end]=y
        offset=end
        if i%100==0 or i==len(loader):
            print(f"E11 {split} frozen-prefix cache: {i}/{len(loader)}",flush=True)
    if offset!=N or gs is None:raise RuntimeError("Incomplete activation cache")
    return gs,ps,labels


def tail_views(tail,pool,g,p,device,chunk):
    import torch
    def process(x):
        return torch.cat([torch.flatten(pool(tail(v.to(device))),1) for v in x.split(chunk)],dim=0)
    glob=process(g)
    patches=process(p.flatten(0,1)).reshape(len(g),4,e9.FEATURE_DIM)
    if glob.shape!=(len(g),e9.FEATURE_DIM):raise RuntimeError("Unexpected tail feature dimension")
    return glob,patches


def combine(glob,patches):
    import torch
    return torch.cat((glob,patches.mean(1),patches.std(1,unbiased=False)),1)


def infer(tail,pool,base,head,cache,mean,std,device,chunk,torch):
    """Per-image validation reproduces E9's CPU pooling/normalization."""
    glob,patches,_=cache
    tail.eval();base.eval();head.eval()
    logits=[]
    with torch.no_grad():
        for i in range(len(glob)):
            g,p=tail_views(tail,pool,glob[i:i+1],patches[i:i+1],device,chunk)
            f=combine(g.cpu(),p.cpu())
            logits.append((base(g)+head(e9.normalized(f,mean,std).to(device))).cpu())
    return torch.cat(logits)


def training_anchor(tail,pool,cache,mean,std,device,chunk,torch):
    """Frozen initial E9 feature targets computed on train only."""
    glob,patches,_=cache
    tail.eval()
    blocks=[]
    with torch.no_grad():
        for start in range(0,len(glob),chunk):
            end=start+chunk
            g,p=tail_views(tail,pool,glob[start:end],patches[start:end],device,chunk)
            blocks.append(e9.normalized(combine(g.cpu(),p.cpu()),mean,std))
    return torch.cat(blocks)


def bn_state(tail,torch):
    values={}
    for name,layer in tail.named_modules():
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
            if layer.training or any(p.requires_grad for p in layer.parameters()):
                raise RuntimeError("BatchNorm must be frozen")
            for k,v in layer.state_dict().items():values[f"{name}.{k}"]=v.detach().cpu().clone()
    return values


def train_step(tail,pool,base,head,cache,ids,rows,groups,anchor,mean,std,device,chunk,torch):
    import torch.nn.functional as F
    g,p,y=cache
    gv,pv=tail_views(tail,pool,g[ids],p[ids],device,chunk)
    x=e9.normalized(combine(gv,pv),mean.to(device),std.to(device))
    logits=base(gv)+head(x)
    ce=F.cross_entropy(logits,y[ids].to(device),label_smoothing=.02)
    pairs=e9.ranking_pairs(rows,ids,groups)
    rank=e9.ranking_loss(logits,pairs,torch)
    drift=F.mse_loss(x,anchor[ids].to(device))
    loss=ce+.5*rank+.1*drift
    if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
    return loss,(ce,rank,drift),len(pairs)


def state_cpu(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true");mode.add_argument("--execute",action="store_true")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--e8-checkpoint",type=Path,default=e9.E8_PATH)
    p.add_argument("--e9-checkpoint",type=Path,default=e10.E9_PATH)
    p.add_argument("--extract-batch",type=int,default=4)
    p.add_argument("--head-batch",type=int,default=8)
    p.add_argument("--train-chunk",type=int,default=8)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--patience",type=int,default=3)
    a=p.parse_args()
    if not (1<=a.extract_batch<=8 and 8<=a.head_batch<=16 and
            1<=a.train_chunk<=16 and 1<=a.epochs<=10 and a.patience>=1):
        p.error("extract batch 1..8; training batch 8..16; chunk 1..16; epochs 1..10")
    import torch
    from torch.utils.data import DataLoader
    from vision.severity_phase2.dataset import DEFAULT_MANIFEST,CLASS_NAMES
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
    if len(groups)!=755:raise RuntimeError("Training groups changed")
    prefix,tail,pool,base,head,mean,std,source=load_components(a,device,torch)
    initial_bn=bn_state(tail,torch)
    tail_params=[v for v in tail.parameters() if v.requires_grad]
    head_params=[v for v in head.parameters() if v.requires_grad]
    optimizer=torch.optim.AdamW([{"params":tail_params,"lr":3e-6},{"params":head_params,"lr":3e-5}],weight_decay=.001)
    print("E11 | frozen blocks 0..8 | trainable blocks 9..12 except BN | E9 residual head",flush=True)
    print("Trainable tail parameters:",sum(v.numel() for v in tail_params),
          "| residual parameters:",sum(v.numel() for v in head_params),flush=True)
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    if a.preflight:
        ids=next(iter(e9.scene_batches(train,a.head_batch,SEED+1)))
        sample=[train[i] for i in ids]
        loader=DataLoader(e9.dataset(sample),batch_size=a.extract_batch,shuffle=False,num_workers=0)
        data=cache_prefix(prefix,loader,device,a.extract_batch,"preflight")
        anchor=training_anchor(tail,pool,data,mean,std,device,a.extract_batch,torch)
        head.train();optimizer.zero_grad(set_to_none=True)
        loss,parts,n=train_step(tail,pool,base,head,data,list(range(len(sample))),sample,e9.complete_groups(sample),
                                anchor,mean,std,device,a.train_chunk,torch)
        loss.backward()
        if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in tail_params+head_params):
            raise RuntimeError("Missing/nonfinite trainable gradients")
        if not any(v.grad.abs().sum()>0 for v in tail_params):
            raise RuntimeError("Tail received no nonzero gradients")
        if any(v.grad is not None for v in prefix.parameters()) or any(v.grad is not None for v in base.parameters()):
            raise RuntimeError("Frozen module received gradients")
        old=state_cpu(tail)
        torch.nn.utils.clip_grad_norm_(tail_params+head_params,5.,error_if_nonfinite=True)
        optimizer.step()
        if not any(not torch.equal(old[k],v.cpu()) for k,v in tail.state_dict().items()):
            raise RuntimeError("Tail did not update")
        if any(not torch.equal(initial_bn[k],v) for k,v in bn_state(tail,torch).items()):
            raise RuntimeError("BatchNorm state changed")
        print("[PASS] Activation shapes, patch-aware backward, tail update, frozen BN/head controls")
        print("Status: preflight passed; no files written")
        return
    out=Path("checkpoints/severity_phase2/e11_patch_backbone")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    cfg={"experiment":"E11","manifest_sha256":e9.MANIFEST_SHA,
        "parent_e3_sha256":source["source_checkpoint_sha256"],"e8_sha256":e10.E8_SHA,"e9_sha256":e10.E9_SHA,
        "e8_checkpoint":str(a.e8_checkpoint.resolve()),"e9_checkpoint":str(a.e9_checkpoint.resolve()),
        "torch_version":str(torch.__version__),"device":a.device,"prefix_indices":list(range(9)),
        "trainable_tail_indices":[9,10,11,12],"batchnorm_frozen":True,"e8_head_frozen":True,
        "extract_batch":a.extract_batch,"training_batch":a.head_batch,"train_chunk":a.train_chunk,
        "epochs":a.epochs,"patience":a.patience,"seed":SEED,
        "tail_lr":3e-6,"head_lr":3e-5,"rank_weight":.5,"feature_anchor_weight":.1,"label_smoothing":.02,
        "trainable_tail_parameters":sum(v.numel() for v in tail_params),
        "trainable_head_parameters":sum(v.numel() for v in head_params),
        "independent_test_validated":False}
    write_json(out/"config.json",cfg);print("Output:",out,flush=True)
    vl=DataLoader(e9.dataset(val),batch_size=1,shuffle=False,num_workers=0)
    tl=DataLoader(e9.dataset(train),batch_size=a.extract_batch,shuffle=False,num_workers=0)
    V=cache_prefix(prefix,vl,device,a.extract_batch,"validation")
    if V[2].tolist()!=[r["label"] for r in val]:raise RuntimeError("Validation cache order mismatch")
    old_logits=infer(tail,pool,base,head,V,mean,std,device,a.extract_batch,torch)
    baseline=e9.evaluate(old_logits,V[2],val)
    write_json(out/"baseline.json",baseline)
    if baseline["confusion_matrix"]!=e10.E9_MATRIX:
        raise RuntimeError("E9 control parity failed; send baseline.json/config.json")
    print("Locked E9 control:",baseline["accuracy"],flush=True)
    T=cache_prefix(prefix,tl,device,a.extract_batch,"train")
    if T[2].tolist()!=[r["label"] for r in train]:raise RuntimeError("Training cache order mismatch")
    anchor=training_anchor(tail,pool,T,mean,std,device,a.extract_batch,torch)
    del prefix,tl,vl
    if device.type=="cuda":torch.cuda.empty_cache()
    best=baseline;best_epoch=0;stale=0;history=[]
    def save(epoch,metrics,logits):
        atomic_save_checkpoint(out/"best.pt",{"experiment_type":"phase2_e11_patch_backbone_candidate",
            "epoch":epoch,"classes":list(e9.CLASSES),"tail_state_dict":state_cpu(tail),
            "residual_state_dict":state_cpu(head),"feature_mean":mean,"feature_std":std,
            "config":cfg,"validation_metrics":metrics})
        e10.prediction_csv(out/"validation_predictions.csv",val,logits)
    save(0,baseline,old_logits)
    for epoch in range(1,a.epochs+1):
        # Tail eval mode intentionally leaves gradients enabled while fixing BN.
        tail.eval();head.train()
        n=pair_count=0;totals=[0.,0.,0.];steps=0
        for ids in e9.scene_batches(train,a.head_batch,SEED+epoch):
            optimizer.zero_grad(set_to_none=True)
            loss,terms,pairs=train_step(tail,pool,base,head,T,ids,train,groups,anchor,mean,std,device,a.train_chunk,torch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tail_params+head_params,5.,error_if_nonfinite=True)
            optimizer.step()
            n+=len(ids);pair_count+=pairs;steps+=1
            for j,v in enumerate(terms):totals[j]+=float(v.detach())*(pairs if j==1 else len(ids))
            if steps%100==0:print(f"Epoch {epoch} | step {steps} | loss {float(loss.detach()):.4f}",flush=True)
        if n!=3100 or pair_count!=4530:raise RuntimeError("Training coverage changed")
        current_bn=bn_state(tail,torch)
        if set(current_bn)!=set(initial_bn) or any(not torch.equal(v,current_bn[k]) for k,v in initial_bn.items()):
            raise RuntimeError("BatchNorm state changed")
        logits=infer(tail,pool,base,head,V,mean,std,device,a.extract_batch,torch)
        m=e9.evaluate(logits,V[2],val)
        if e9.metric_key(m)>e9.metric_key(best):
            best,best_epoch,stale=m,epoch,0;save(epoch,m,logits)
        else:stale+=1
        history.append({"epoch":epoch,"train_ce":totals[0]/n,"train_rank_loss":totals[1]/pair_count,
                        "train_feature_anchor":totals[2]/n,"training_pairs":pair_count,"validation":m})
        write_json(out/"history.json",history)
        print(f"E11 epoch {epoch} | acc {m['accuracy']:.2%} | macro F1 {m['macro_f1']:.4f} | Heavy {m['confusion_matrix'][3][3]/110:.2%}",flush=True)
        if stale>=a.patience:break
    summary={"status":"completed","experiment":"E11","baseline_e9":baseline,"best_epoch":best_epoch,
        "best_validation_metrics":best,"beats_e9":e9.metric_key(best)>e9.metric_key(baseline),
        "target_75_percent_met_on_validation":best["accuracy"]>=.75,
        "heavy_recall_not_below_e3":best["confusion_matrix"][3][3]>=65,
        "rainy_bypass_not_above_e3":best["rainy_predicted_no_rain"]<=14,
        "independent_test_validated":False,"deployment_changed":False,
        "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None}
    write_json(out/"summary.json",summary)
    print("Status: completed | best epoch:",best_epoch,"| accuracy:",best["accuracy"],"| Output:",out,flush=True)


if __name__=="__main__":
    main()

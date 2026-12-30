"""E8: compare cached MobileNetV3 features at 224 and 320; production untouched."""
import argparse
from datetime import datetime
from pathlib import Path


def resize_side(crop):
    """Match the relative crop field of view of 224-from-256."""
    if not isinstance(crop, int) or crop < 32:
        raise ValueError("Invalid crop size")
    return round(crop * 256 / 224)


def candidate_sizes(size):
    if size <= 224:
        raise ValueError("Detail crop must exceed 224")
    return {"control_224": (224,), "detail": (size,), "fusion": (224, size)}


def make_views_dataset(split, detail_size):
    import torch
    from PIL import Image
    from torchvision.models import MobileNet_V3_Small_Weights
    from vision.severity.predict import preprocess_image
    from vision.severity_phase2.dataset import FourClassSeverityDataset
    # Reuse the exact existing 224 path; only the detail view changes.
    base = FourClassSeverityDataset(split=split)
    detail_transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms(
        crop_size=detail_size, resize_size=resize_side(detail_size))

    class Views(torch.utils.data.Dataset):
        def __len__(self):
            return len(base)

        def __getitem__(self, i):
            row = base.samples[i]
            x, _ = preprocess_image(row["path"])
            with Image.open(row["path"]) as im:
                high = detail_transform(im.convert("RGB"))
            x = x.squeeze(0)
            if x.shape != (3, 224, 224) or high.shape != (3, detail_size, detail_size):
                raise RuntimeError("Unexpected input shape")
            return x, high, row["label"]

    return Views()


def encode(model, x):
    import torch
    # This is precisely the path before torchvision's classifier.
    return torch.flatten(model.model.avgpool(model.model.features(x)), 1)


def cache(model, loader, device, size, split):
    import torch
    xs, ys, labels = [], [], []
    model.eval()
    # no_grad, not inference_mode: these cached tensors are later used by autograd.
    with torch.no_grad():
        for i, (lo, hi, y) in enumerate(loader, 1):
            xs.append(encode(model, lo.to(device)).cpu())
            ys.append(encode(model, hi.to(device)).cpu())
            labels.append(y.cpu())
            if i % 100 == 0 or i == len(loader):
                print(f"Cache {split}: {i}/{len(loader)} batches", flush=True)
    features = {224: torch.cat(xs), size: torch.cat(ys)}
    labels = torch.cat(labels)
    if any(t.shape != (len(labels), 576) or not torch.isfinite(t).all() for t in features.values()):
        raise RuntimeError("Unexpected/nonfinite feature vectors")
    return features, labels


def make_head(model, n_views):
    import copy
    import torch
    head = copy.deepcopy(model.model.classifier)
    if n_views == 1:
        return head
    first = head[0]
    if not isinstance(first, torch.nn.Linear) or first.in_features != 576:
        raise RuntimeError("Unexpected MobileNetV3 classifier")
    expanded = torch.nn.Linear(first.in_features*n_views, first.out_features,
                               bias=first.bias is not None).to(first.weight.device)
    with torch.no_grad():
        expanded.weight.copy_(first.weight.repeat(1, n_views)/n_views)
        if first.bias is not None:
            expanded.bias.copy_(first.bias)
    head[0] = expanded
    return head


def evaluate(head, X, y, device):
    import torch
    from vision.severity_phase2.metrics import calculate_metrics, confusion_matrix
    head.eval()
    with torch.no_grad():
        # Match the single-image evaluation used by the deployed classifier.
        logits = torch.cat([head(x.unsqueeze(0).to(device)).cpu() for x in X])
        loss = torch.nn.functional.cross_entropy(logits, y).item()
    result = calculate_metrics(confusion_matrix(logits, y))
    result["loss"] = loss
    return result


def key(m):
    return m["accuracy"], m["macro_f1"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--detail-size", type=int, default=320, choices=[320, 384, 448])
    p.add_argument("--extract-batch", type=int, default=4)
    p.add_argument("--head-batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if min(a.extract_batch, a.head_batch, a.epochs, a.patience) < 1 or not 0 < a.head_lr < 1:
        p.error("Invalid training arguments")

    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from vision.severity_phase2.cache_finetuned_features import load_finetuned_model, EXPECTED_SOURCE_HASH
    from vision.severity_phase2.dataset import CLASS_NAMES, CLASS_TO_INDEX, DEFAULT_MANIFEST
    from vision.severity_phase2.model import sha256_file
    from vision.severity_phase2.train import set_seed, write_json, atomic_save_checkpoint
    device = torch.device(a.device)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    set_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    model, source = load_finetuned_model(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    train = make_views_dataset("train", a.detail_size)
    val = make_views_dataset("validation", a.detail_size)
    if (len(train),len(val)) != (3100,440):
        raise RuntimeError("Unexpected split counts")
    train_loader = DataLoader(train, batch_size=a.extract_batch, shuffle=False, num_workers=0)
    val_loader = DataLoader(val, batch_size=1, shuffle=False, num_workers=0)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print("E8 | detail crop:", a.detail_size, "| resize short side:", resize_side(a.detail_size))
    print("Frozen E3 backbone | train:", len(train), "| validation:", len(val))
    if a.preflight:
        lo, hi, y = next(iter(train_loader))
        with torch.no_grad():
            f1 = encode(model, lo.to(device))
            f2 = encode(model, hi.to(device))
            torch.testing.assert_close(model.model.classifier(f1), model(lo.to(device)), atol=1e-5, rtol=1e-4)
        for n in (1,2):
            head = make_head(model,n)
            head.train()
            head.requires_grad_(True)
            f = f2 if n == 1 else torch.cat((f1,f2), dim=1)
            loss = torch.nn.functional.cross_entropy(head(f),y.to(device))
            loss.backward()
            if not all(param.grad is not None and torch.isfinite(param.grad).all()
                       for param in head.parameters()):
                raise RuntimeError("Invalid head gradients")
            print(f"[PASS] {n}-view head gradients, feature shape {tuple(f.shape)}")
            del head
        print("[PASS] E3 224 decomposition parity")
        if a.device == "cuda":
            print("Peak allocated MiB:", torch.cuda.max_memory_allocated()/1024**2)
        print("Status: preflight passed; no files written")
        return

    out = Path("checkpoints/severity_phase2/e8_multiresolution") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    config = {**vars(a), "experiment": "E8", "sizes": [224,a.detail_size],
              "detail_resize_short_side": resize_side(a.detail_size),
              "preprocessing": "existing_224_and_scaled_imagenet_center_crop",
              "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
              "parent_checkpoint_sha256": EXPECTED_SOURCE_HASH,
              "torch_version": str(torch.__version__), "backbone_frozen": True,
              "validation_batch_size": 1}
    write_json(out/"config.json", config)
    print("Output:", out, flush=True)
    # First evaluate E3 (epoch zero) with exact, single-image 224 feature extraction.
    V, vy = cache(model,val_loader,device,a.detail_size,"validation")
    baseline = evaluate(model.model.classifier,V[224],vy,device)
    write_json(out/"baseline.json",baseline)
    print(f"E3 baseline: {baseline['accuracy']:.2%}; macro F1 {baseline['macro_f1']:.4f}", flush=True)
    if abs(baseline["accuracy"]-268/440) > .02:
        raise RuntimeError("Unexpected E3 baseline; verify preprocessing/settings")
    T, ty = cache(model,train_loader,device,a.detail_size,"train")
    candidates = []
    for name,sizes in candidate_sizes(a.detail_size).items():
        set_seed(a.seed)
        x = torch.cat([T[s] for s in sizes],dim=1)
        v = torch.cat([V[s] for s in sizes],dim=1)
        head = make_head(model,len(sizes))
        head.requires_grad_(True)
        op = torch.optim.AdamW(head.parameters(),lr=a.head_lr,weight_decay=1e-3)
        gen = torch.Generator().manual_seed(a.seed)
        dl = DataLoader(TensorDataset(x,ty),batch_size=a.head_batch,shuffle=True,
                        generator=gen,num_workers=0)
        folder = out/name
        folder.mkdir()
        best = evaluate(head,v,vy,device)
        start = best
        best_epoch = 0
        stale = 0
        history = []

        def save(epoch,metrics):
            atomic_save_checkpoint(folder/"best.pt", {
                "experiment_type": "phase2_e8_multiresolution_candidate",
                "architecture": "mobilenet_v3_small", "classes": list(CLASS_NAMES),
                "class_to_index": CLASS_TO_INDEX, "sizes": list(sizes),
                "feature_state_dict": {k:v.detach().cpu().clone() for k,v in model.model.features.state_dict().items()},
                "classifier_state_dict": {k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
                "epoch": epoch, "validation_metrics": metrics,
                "source_checkpoint_sha256": source["source_checkpoint_sha256"], "config": config})
        save(0,best)
        print(f"{name} epoch 0 | accuracy {best['accuracy']:.2%}", flush=True)
        for epoch in range(1,a.epochs+1):
            head.train()
            loss_sum = 0.
            for fx,y in dl:
                fx,y = fx.to(device),y.to(device)
                op.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(head(fx),y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                op.step()
                loss_sum += loss.item()*len(y)
            m = evaluate(head,v,vy,device)
            if key(m)>key(best):
                best,best_epoch,stale=m,epoch,0
                save(epoch,m)
            else:
                stale += 1
            history.append({"epoch":epoch,"train_loss":loss_sum/len(ty),"validation":m})
            write_json(folder/"history.json",history)
            print(f"{name} epoch {epoch:02} | accuracy {m['accuracy']:.2%} | macro F1 {m['macro_f1']:.4f} | best {best['accuracy']:.2%}",flush=True)
            if stale>=a.patience:
                break
        result = {"name":name,"sizes":list(sizes),"starting_metrics":start,
                  "best_epoch":best_epoch,"best_validation_metrics":best,
                  "checkpoint":str(folder/"best.pt")}
        write_json(folder/"summary.json",result)
        candidates.append(result)
        del head, op, dl, x, v
    selected = max(candidates,key=lambda c:key(c["best_validation_metrics"]))
    improved = key(selected["best_validation_metrics"])>key(baseline)
    report = {"status":"completed","baseline":baseline,"candidates":candidates,
              "best_candidate":selected["name"],"beats_E3":improved,
              "target_75_percent_met_on_validation": selected["best_validation_metrics"]["accuracy"]>=.75,
              "independent_test_validated":False,"deployment_changed":False,
              "peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2 if a.device=="cuda" else None}
    write_json(out/"comparison_summary.json",report)
    print("Best candidate:",selected["name"],"| accuracy:",f"{selected['best_validation_metrics']['accuracy']:.2%}")
    print("Output:",out)
    print("Status: completed; candidate only, production unchanged")


if __name__ == "__main__":
    main()

"""E17: compare ImageNet-only MobileNetV3-Small and Large with scene-grouped training CV."""
import argparse
import csv
import hashlib
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from vision.severity_phase2 import local_ordinal_e9 as e9

SEED = 42
FOLDS = 3
EPOCHS = 25
LR = 3e-4
WEIGHT_DECAY = 0.01
RANK_WEIGHT = 0.5
HEAD_BATCH = 32
MODELS = {"small": 576, "large": 960}


def grouped_folds(rows, n_folds=FOLDS, seed=SEED):
    """Keep all scene variants and any exact duplicate pixels in the same fold."""
    if n_folds < 2 or not rows:
        raise ValueError("Expected at least two nonempty folds")
    parent = {r["group"]: r["group"] for r in rows}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    seen = {}
    for r in rows:
        pixel, group = r["pixel_hash"], r["group"]
        if not pixel or not group:
            raise ValueError("Missing grouping identity")
        if pixel in seen:
            parent[find(group)] = find(seen[pixel])
        else:
            seen[pixel] = group
    components = {}
    for i, r in enumerate(rows):
        components.setdefault(find(r["group"]), []).append(i)
    chunks = list(components.values())
    if len(chunks) < n_folds:
        raise ValueError("Too few independent groups")
    random.Random(seed).shuffle(chunks)
    chunks.sort(key=len, reverse=True)
    folds = [[] for _ in range(n_folds)]
    for ids in chunks:
        target = min(range(n_folds), key=lambda j: (len(folds[j]), j))
        folds[target].extend(ids)
    folds = [sorted(ids) for ids in folds]
    if sorted(i for ids in folds for i in ids) != list(range(len(rows))):
        raise RuntimeError("Fold cover is not a partition")
    all_ids = set(range(len(rows)))
    for held in folds:
        other = all_ids - set(held)
        if set(rows[i]["label"] for i in held) != set(range(4)):
            raise RuntimeError("Missing held-fold class")
        if set(rows[i]["label"] for i in other) != set(range(4)):
            raise RuntimeError("Missing fit-fold class")
        for key in ("group", "pixel_hash"):
            if {rows[i][key] for i in held} & {rows[i][key] for i in other}:
                raise RuntimeError("Cross-fold overlap: " + key)
    return folds


def advancement(small, large):
    """Predeclared heuristic for whether Large merits a separate full-fit experiment."""
    def heavy_recall(m):
        return m["per_class"]["Heavy"]["recall"]
    checks = {
        "accuracy_gain_at_least_2_percentage_points":
            large["accuracy"] - small["accuracy"] >= 0.02 - 1e-12,
        "macro_f1_gain_at_least_1_percentage_point":
            large["macro_f1"] - small["macro_f1"] >= 0.01 - 1e-12,
        "heavy_recall_not_worse": heavy_recall(large) >= heavy_recall(small),
        "rainy_bypass_not_worse": large["rainy_predicted_no_rain"] <= small["rainy_predicted_no_rain"],
    }
    return {"checks": checks, "advance_large_to_full_fit": all(checks.values())}


def make_backbone(name, device):
    from torchvision.models import (
        mobilenet_v3_small, mobilenet_v3_large,
        MobileNet_V3_Small_Weights, MobileNet_V3_Large_Weights,
    )
    constructor, weights = {
        "small": (mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1),
        "large": (mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V1),
    }[name]
    # No project-trained checkpoints: E3 has seen the entire training pool already.
    model = constructor(weights=weights).to(device)
    model.eval().requires_grad_(False)
    if model.classifier[0].in_features != MODELS[name]:
        raise RuntimeError("Unexpected embedding dimension")
    return model, weights


def embeddings(model, x, torch):
    return torch.flatten(model.avgpool(model.features(x)), 1)


def encode(model, g, patches, device, chunk, dim, torch):
    with torch.no_grad():
        global_e = embeddings(model, g.to(device), torch).cpu()
        local = torch.cat([embeddings(model, p.to(device), torch).cpu()
                           for p in patches.flatten(0, 1).split(chunk)])
        local = local.reshape(len(g), 4, dim)
        x = torch.cat((global_e, local.mean(1), local.std(1, unbiased=False)), dim=1)
    if tuple(x.shape) != (len(g), dim * 3) or not torch.isfinite(x).all():
        raise RuntimeError("Unexpected or nonfinite feature vector")
    return x


def cache(model, loader, device, chunk, dim, name, torch):
    xs, ys = [], []
    for i, (g, p, y) in enumerate(loader, 1):
        xs.append(encode(model, g, p, device, chunk, dim, torch))
        ys.append(y.cpu())
        if i % 100 == 0 or i == len(loader):
            print(f"{name} training-only feature cache: {i}/{len(loader)} batches", flush=True)
    return torch.cat(xs), torch.cat(ys)


def make_head(dim, torch):
    return torch.nn.Sequential(
        torch.nn.Linear(dim, 128), torch.nn.ReLU(), torch.nn.Dropout(0.30),
        torch.nn.Linear(128, 4),
    )



def make_dataset(rows):
    """Same E9 global/native-patch geometry, on canonical RGB pixels."""
    import torch
    from PIL import Image, ImageOps
    from torchvision.models import MobileNet_V3_Small_Weights
    from torchvision.transforms import functional as TF
    transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms(
        crop_size=320, resize_size=366)
    class Views(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)
        def __getitem__(self, i):
            row = rows[i]
            with Image.open(row["path"]) as source:
                im = ImageOps.exif_transpose(source).convert("RGB")
                if im.size != (row["width"], row["height"]):
                    raise RuntimeError("Training image geometry changed")
                view = transform(im)
                patches = []
                for box in e9.patch_boxes(*im.size):
                    patch = im.crop(box)
                    if patch.size != (224, 224):
                        patch = patch.resize((224, 224), Image.Resampling.BILINEAR)
                    patches.append(TF.normalize(TF.to_tensor(patch), mean=transform.mean, std=transform.std))
            return view, torch.stack(patches), row["label"]
    return Views()


def verify_training_pixels(rows):
    from PIL import Image, ImageOps
    for i, r in enumerate(rows, 1):
        with Image.open(r["path"]) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
            w, h = im.size
            sha = hashlib.sha256(f"RGB:{w}:{h}:".encode())
            sha.update(im.tobytes())
        if (w, h) != (r["width"], r["height"]) or sha.hexdigest() != r["pixel_hash"]:
            raise RuntimeError(f"Training pixel fingerprint mismatch: {r['path']}")
        if i % 250 == 0 or i == len(rows):
            print(f"Verified training pixels: {i}/{len(rows)}", flush=True)


def fold_train(X, y, rows, held, fold, name, device, torch, set_seed):
    import torch.nn.functional as F
    fit = sorted(set(range(len(rows))) - set(held))
    fit_rows = [rows[i] for i in fit]
    # Fit normalization only on that fold's training subset.
    T_raw, Y = X[fit], y[fit]
    mean, std = e9.train_normalization(T_raw)
    T, V = e9.normalized(T_raw, mean, std), e9.normalized(X[held], mean, std)
    groups = e9.complete_groups(fit_rows)
    set_seed(SEED + fold)
    head = make_head(X.shape[1], torch).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history = []
    for epoch in range(1, EPOCHS + 1):
        head.train()
        used, pair_count = [], 0
        ce_total = rank_total = 0.0
        for ids in e9.scene_batches(fit_rows, HEAD_BATCH, SEED + fold * 100 + epoch):
            opt.zero_grad(set_to_none=True)
            logits = head(T[ids].to(device))
            ce = F.cross_entropy(logits, Y[ids].to(device))
            pairs = e9.ranking_pairs(fit_rows, ids, groups)
            rank = e9.ranking_loss(logits, pairs, torch)
            loss = ce + RANK_WEIGHT * rank
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            used.extend(ids)
            pair_count += len(pairs)
            ce_total += float(ce.detach()) * len(ids)
            rank_total += float(rank.detach()) * len(ids)
        if sorted(used) != list(range(len(fit))) or pair_count != len(groups) * 6:
            raise RuntimeError("Fit coverage or ranking pair mismatch")
        history.append({"epoch": epoch, "train_ce": ce_total / len(fit),
                        "train_rank": rank_total / len(fit), "fit_rows_seen": len(used)})
        if epoch == 1 or epoch % 5 == 0:
            print(f"{name} fold {fold+1}/{FOLDS} | epoch {epoch}/{EPOCHS} | train CE {ce_total/len(fit):.5f}", flush=True)
    head.eval()
    with torch.no_grad():
        logits = torch.cat([head(x[None].to(device)).cpu() for x in V])
    if not torch.isfinite(logits).all():
        raise RuntimeError("Nonfinite out-of-fold predictions")
    # Exactly one final held-fold evaluation; no early stopping/checkpoint choice.
    metrics = e9.evaluate(logits, y[held], [rows[i] for i in held])
    print(f"{name} fold {fold+1}: accuracy={metrics['accuracy']:.2%} macro F1={metrics['macro_f1']:.2%}", flush=True)
    return logits, {"fold": fold+1, "fit_count": len(fit), "held_count": len(held),
                    "fit_complete_scene_groups": len(groups), "metrics": metrics, "history": history}


def predictions(path, rows, folds, logits_by_model):
    map_fold = {i: fold+1 for fold, ids in enumerate(folds) for i in ids}
    probs = {k: v.softmax(1) for k, v in logits_by_model.items()}
    fields = ["image_path", "scene_group_id", "fold", "actual"]
    for name in MODELS:
        fields.extend([name+"_predicted"] + [name+"_prob_"+c.lower().replace(" ", "_") for c in e9.CLASSES])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            row = {"image_path": str(r["path"]), "scene_group_id": r["group"],
                   "fold": map_fold[i], "actual": e9.CLASSES[r["label"]]}
            for name in MODELS:
                p = probs[name][i]
                row[name+"_predicted"] = e9.CLASSES[int(p.argmax())]
                for c, value in zip(e9.CLASSES, p.tolist()):
                    row[name+"_prob_"+c.lower().replace(" ", "_")] = value
            writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--extract-batch", type=int, default=2)
    a = p.parse_args()
    if not 1 <= a.extract_batch <= 4:
        p.error("Use extraction batch 1..4")
    import torch
    import torchvision
    from torch.utils.data import DataLoader
    from vision.severity_phase2.dataset import CLASS_NAMES, DEFAULT_MANIFEST
    from vision.severity_phase2.train import set_seed, write_json
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if tuple(CLASS_NAMES) != e9.CLASSES:
        raise RuntimeError("Class order mismatch")
    set_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    # read_manifest checks both split metadata and file presence, but no validation pixels are opened.
    rows, _ = e9.read_manifest(DEFAULT_MANIFEST)
    folds = grouped_folds(rows)
    if len(e9.complete_groups(rows)) != 755:
        raise RuntimeError("Unexpected finalized train groups")
    print("E17 | training only:", len(rows), "| held-fold counts:", [len(f) for f in folds], flush=True)
    for k, held in enumerate(folds, 1):
        print("Fold", k, dict(Counter(e9.CLASSES[rows[i]["label"]] for i in held)), flush=True)
    data = make_dataset(rows)
    loader = DataLoader(data, batch_size=a.extract_batch, shuffle=False, num_workers=0)
    if a.preflight:
        g, patches, y = next(iter(loader))
        for name, dim in MODELS.items():
            model, weights = make_backbone(name, device)
            x = encode(model, g, patches, device, a.extract_batch, dim, torch)
            head = make_head(dim*3, torch).to(device)
            loss = torch.nn.functional.cross_entropy(head(x.to(device)), y.to(device))
            loss.backward()
            if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters()):
                raise RuntimeError("Invalid head gradients")
            if any(v.grad is not None for v in model.parameters()):
                raise RuntimeError("Backbone not frozen")
            print(f"[PASS] {name} | {weights.name} | features {tuple(x.shape)} | finite gradients", flush=True)
            del model, head, x, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print("Status: preflight passed; no evaluation files written", flush=True)
        return

    verify_training_pixels(rows)
    out = Path("outputs/severity_phase2/e17_backbone_screen") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("Output:", out, flush=True)
    cfg = {"experiment": "E17", "manifest_sha256": e9.MANIFEST_SHA,
           "models": list(MODELS), "initial_weights": "IMAGENET1K_V1 (both)",
           "backbone_frozen": True, "project_checkpoint_used": False,
           "feature_sizes": {k:v*3 for k,v in MODELS.items()},
           "global_crop": 320, "native_patch_size": 224, "native_patches": 4,
           "train_rows": len(rows), "folds": FOLDS, "seed": SEED, "epochs_fixed": EPOCHS,
           "head_batch": HEAD_BATCH, "extract_batch": a.extract_batch, "lr": LR,
           "weight_decay": WEIGHT_DECAY, "ranking_weight": RANK_WEIGHT, "device": a.device,
           "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
           "validation_pixels_opened": False, "nmrd_pixels_opened": False,
           "holdout_used_for_epoch_selection": False, "independent_test_validated": False}
    write_json(out/"config.json", cfg)
    all_results, oof_all = {}, {}
    for name, dim in MODELS.items():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model, weights = make_backbone(name, device)
        # Record the official weight file name and hash for reproducibility.
        checkpoint = Path(torch.hub.get_dir())/"checkpoints"/weights.url.rsplit("/",1)[-1]
        weight_sha = e9.file_hash(checkpoint) if checkpoint.is_file() else None
        X, Y = cache(model, loader, device, a.extract_batch, dim, name, torch)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if Y.tolist() != [r["label"] for r in rows]:
            raise RuntimeError("Feature order differs from manifest")
        oof = torch.full((len(rows), 4), float("nan"))
        reports = []
        for fold, held in enumerate(folds):
            logits, details = fold_train(X, Y, rows, held, fold, name, device, torch, set_seed)
            oof[held] = logits
            reports.append(details)
            write_json(out/(name+"_folds.json"), reports)
        if not torch.isfinite(oof).all():
            raise RuntimeError("Incomplete out-of-fold predictions")
        metrics = e9.evaluate(oof, Y, rows)
        all_results[name] = {"metrics": metrics, "weight_sha256": weight_sha,
            "weight_file": weights.url.rsplit("/", 1)[-1],
            "fold_counts": [len(f) for f in folds],
            "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else None}
        oof_all[name] = oof
        write_json(out/(name+"_summary.json"), all_results[name])
        del X, Y
        if device.type == "cuda":
            torch.cuda.empty_cache()
    predictions(out/"oof_predictions.csv", rows, folds, oof_all)
    decision = advancement(all_results["small"]["metrics"], all_results["large"]["metrics"])
    write_json(out/"summary.json", {"status": "completed", "experiment": "E17",
        "evaluation": "three-fold grouped cross-validation within the original training pool only",
        "models": all_results, "decision": decision,
        "original_440_validation_pixels_opened": False, "nmrd_reserved_pixels_opened": False,
        "deployment_changed": False, "independent_test_validated": False,
        "candidate_checkpoint_written": False})
    print("Status: completed | Small:", all_results["small"]["metrics"]["accuracy"],
          "| Large:", all_results["large"]["metrics"]["accuracy"],
          "| advance Large:", decision["advance_large_to_full_fit"], "| output:", out, flush=True)


if __name__ == "__main__":
    main()
